"""Client Lifecycle & Suitability Agent: IPS eligibility and dynamic risk budgeting."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from yubi_pms.models import (
    AssetClass,
    AssetSpec,
    ClientAccount,
    LiquidityTier,
    MarketRegime,
    RegimeEstimate,
    SuitabilityEnvelope,
)

# Asset classes that carry credit ratings subject to min_credit_rating floor
_RATED_ASSET_CLASSES = frozenset(
    {
        AssetClass.LIQUID_FUND,
        AssetClass.SOVEREIGN_BOND,
        AssetClass.AAA_CORP_BOND,
        AssetClass.AA_CORP_BOND,
        AssetClass.HIGH_YIELD_BOND,
        AssetClass.INVIT_REIT,
    }
)


def is_asset_suitable(asset: AssetSpec, account: ClientAccount) -> Tuple[bool, str]:
    """Check whether `asset` strictly satisfies every suitability gate of `account.mandate`."""
    m = account.mandate
    if asset.asset_class not in m.allowed_asset_classes:
        return False, f"asset_class {asset.asset_class.value} not allowed"
    if asset.issuer in m.restricted_issuers:
        return False, f"issuer {asset.issuer} restricted"
    if m.esg_only and not asset.esg_compliant:
        return False, "fails ESG-only screen"
    if asset.accredited_only and not m.accredited:
        return False, "requires accredited investor status"
    if m.risk_profile < asset.min_risk_profile:
        return False, f"asset min risk {asset.min_risk_profile.name} > client {m.risk_profile.name}"
    if asset.asset_class in _RATED_ASSET_CLASSES and asset.credit_rating < m.min_credit_rating:
        return (
            False,
            f"rating {asset.credit_rating.name} below floor {m.min_credit_rating.name}",
        )
    return True, ""


class SuitabilityAgent:
    """Computes dynamic per-account SuitabilityEnvelope and detects forced liquidations."""

    def evaluate(
        self,
        day: int,
        account: ClientAccount,
        universe: List[AssetSpec],
        prices: Dict[str, float],
        regime_est: RegimeEstimate,
    ) -> SuitabilityEnvelope:
        n = len(universe)
        eligible = np.zeros(n, dtype=bool)
        upper_bounds = np.zeros(n, dtype=float)
        reasons: List[str] = []
        forced_liq: List[str] = []

        m = account.mandate
        for i, asset in enumerate(universe):
            ok, why = is_asset_suitable(asset, account)
            eligible[i] = ok
            if ok:
                # Per-asset cap respects single-issuer limit (sovereigns capped safely at 0.55)
                if asset.issuer == "GOI":
                    upper_bounds[i] = 0.55
                else:
                    upper_bounds[i] = min(m.max_single_issuer_pct, 0.35)
                if asset.liquidity_tier == LiquidityTier.T3_ILLIQUID:
                    upper_bounds[i] = min(upper_bounds[i], m.max_illiquid_pct)
            else:
                held_qty = account.holdings.get(asset.asset_id, 0)
                if held_qty > 0:
                    forced_liq.append(asset.asset_id)
                    reasons.append(f"Force-unwind {asset.asset_id}: {why}")

        # Dynamic CPPI-style drawdown risk budget throttling
        dd = account.current_drawdown(prices)
        dd_ratio = dd / max(m.max_drawdown_limit, 1e-4)

        if dd_ratio >= 0.80:
            dd_throttle = 0.35
            reasons.append(f"CPPI drawdown defense active ({dd:.2%} vs {m.max_drawdown_limit:.2%})")
        elif dd_ratio >= 0.55:
            dd_throttle = 0.65
        elif regime_est.detected_regime in (
            MarketRegime.RISK_OFF_CRISIS,
            MarketRegime.LIQUIDITY_CRUNCH,
        ):
            dd_throttle = 0.80
        else:
            dd_throttle = 1.0

        # Effective volatility budget always <= 95% of IPS hard cap for safety headroom
        effective_vol_budget = m.max_volatility_annual * 0.95 * dd_throttle

        # Raise liquid buffer slightly under stress or drawdown defense
        stress_cash_bump = 0.03 * regime_est.stress_score + (0.04 if dd_ratio >= 0.70 else 0.0)
        effective_cash_floor = min(0.45, m.min_cash_buffer_pct + 0.005 + stress_cash_bump)

        return SuitabilityEnvelope(
            day=day,
            account_id=account.account_id,
            eligible_mask=eligible,
            upper_bounds=upper_bounds,
            effective_vol_budget=effective_vol_budget,
            effective_cash_floor=effective_cash_floor,
            drawdown_throttle=dd_throttle,
            forced_liquidation_assets=tuple(forced_liq),
            reasons=tuple(reasons),
        )
