"""Deterministic fail-closed ComplianceGuardAgent and cryptographic certificate gate."""

from __future__ import annotations

import hashlib
import hmac
import os
from collections import defaultdict
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

import numpy as np

from yubi_pms.agents.suitability import is_asset_suitable
from yubi_pms.models import (
    AssetClass,
    AssetSpec,
    ClientAccount,
    ComplianceCertificate,
    ComplianceDecision,
    LiquidityTier,
    OrderSide,
    ProposedOrder,
    ZERO,
    compute_orders_digest,
    q_money_down,
)


class ComplianceViolationError(RuntimeError):
    """Raised if ExecutionAgent is invoked without a valid ComplianceCertificate."""


_INVARIANTS_LIST: Tuple[str, ...] = (
    "INV-01_CASH_NON_NEGATIVE",
    "INV-02_NO_SHORT_OR_OVERSELL",
    "INV-03_NO_SAME_TICK_WASH_CHURN",
    "INV-04_SUITABILITY_AND_RATING_GATE",
    "INV-05_ISSUER_CONCENTRATION_CAP",
    "INV-06_SECTOR_CONCENTRATION_CAP",
    "INV-07_ILLIQUIDITY_CEILING",
    "INV-08_PORTFOLIO_DURATION_CAP",
    "INV-09_EX_ANTE_VOLATILITY_CAP",
    "INV-10_LIQUIDITY_BUFFER_FLOOR",
)


class ComplianceGuardAgent:
    """Non-bypassable, zero-ML deterministic pre-trade & post-trade invariant verifier."""

    def __init__(self, fee_bps: float = 5.0) -> None:
        self._secret_key = os.urandom(32)
        self._fee_bps = fee_bps
        self._cert_seq = 0

    def verify_certificate(
        self,
        cert: Optional[ComplianceCertificate],
        account_id: str,
        day: int,
        orders: Tuple[ProposedOrder, ...],
    ) -> bool:
        """Verify HMAC signature and exact payload binding for an order batch."""
        if cert is None:
            return False
        if cert.account_id != account_id or cert.day != day:
            return False
        expected_digest = compute_orders_digest(account_id, day, orders)
        if not hmac.compare_digest(cert.orders_digest, expected_digest):
            return False
        msg = f"{cert.certificate_id}|{cert.account_id}|{cert.day}|{cert.orders_digest}".encode(
            "utf-8"
        )
        expected_sig = hmac.new(self._secret_key, msg, hashlib.sha256).hexdigest()
        return hmac.compare_digest(cert.signature, expected_sig)

    def _issue_certificate(
        self, account_id: str, day: int, orders: Tuple[ProposedOrder, ...]
    ) -> ComplianceCertificate:
        self._cert_seq += 1
        cert_id = f"CERT-D{day}-{account_id}-{self._cert_seq:06d}"
        digest = compute_orders_digest(account_id, day, orders)
        msg = f"{cert_id}|{account_id}|{day}|{digest}".encode("utf-8")
        sig = hmac.new(self._secret_key, msg, hashlib.sha256).hexdigest()
        return ComplianceCertificate(
            certificate_id=cert_id,
            account_id=account_id,
            day=day,
            orders_digest=digest,
            signature=sig,
            invariants_checked=_INVARIANTS_LIST,
        )

    def verify_and_filter(
        self,
        day: int,
        account: ClientAccount,
        proposed_orders: Tuple[ProposedOrder, ...],
        universe: List[AssetSpec],
        prices: Dict[str, float],
        cov_matrix_annual: np.ndarray,
        liquidity_multiplier: float = 1.0,
    ) -> ComplianceDecision:
        """Verify proposed orders against all 10 invariants, rejecting any violating orders."""
        asset_map = {a.asset_id: a for a in universe}
        idx_map = {a.asset_id: i for i, a in enumerate(universe)}
        m = account.mandate

        approved: List[ProposedOrder] = []
        rejected: List[ProposedOrder] = []
        violations: List[str] = []

        # Track seen assets to prevent simultaneous BUY + SELL (INV-03)
        sell_assets = {o.asset_id for o in proposed_orders if o.side == OrderSide.SELL}

        # Step 1: Validate SELL orders (INV-02 no oversell / no negative units)
        sim_holdings: Dict[str, Decimal] = dict(account.holdings)
        sim_cash = account.cash

        for o in proposed_orders:
            if o.side != OrderSide.SELL:
                continue
            if o.account_id != account.account_id or o.asset_id not in asset_map:
                rejected.append(o)
                violations.append(f"INV-02 invalid sell target {o.asset_id}")
                continue
            held = sim_holdings.get(o.asset_id, ZERO)
            if o.units <= ZERO or o.units > held:
                rejected.append(o)
                violations.append(
                    f"INV-02 oversell blocked on {o.asset_id}: req={o.units} held={held}"
                )
                continue
            asset = asset_map[o.asset_id]
            slip_bps = 0.5 * asset.bid_ask_bps * liquidity_multiplier + self._fee_bps + 4.0
            proceeds = q_money_down(float(o.units) * prices[o.asset_id] * (1.0 - slip_bps * 0.0001))
            sim_holdings[o.asset_id] = held - o.units
            sim_cash += proceeds
            approved.append(o)

        # Compute pre-buy baseline metrics (after risk-reducing sells)
        pre_buy_metrics = self._compute_metrics(
            sim_cash, sim_holdings, universe, prices, cov_matrix_annual
        )

        # Step 2: Validate each BUY order incrementally & atomically
        for o in proposed_orders:
            if o.side != OrderSide.BUY:
                continue
            if o.account_id != account.account_id or o.asset_id not in asset_map:
                rejected.append(o)
                violations.append(f"INV-04 unknown asset {o.asset_id}")
                continue
            if o.asset_id in sell_assets:
                rejected.append(o)
                violations.append(f"INV-03 same-tick wash churn blocked on {o.asset_id}")
                continue
            if o.units <= ZERO:
                rejected.append(o)
                violations.append(f"INV-02 non-positive buy units on {o.asset_id}")
                continue

            asset = asset_map[o.asset_id]
            suitable, why = is_asset_suitable(asset, account)
            if not suitable:
                rejected.append(o)
                violations.append(f"INV-04 unsuitable BUY blocked ({o.asset_id}): {why}")
                continue

            # Worst-case cash outflow check (INV-01)
            slip_bps = 0.5 * asset.bid_ask_bps * liquidity_multiplier + self._fee_bps + 8.0
            cost = Decimal(
                str(round(float(o.units) * prices[o.asset_id] * (1.0 + slip_bps * 0.0001) + 0.01, 2))
            )
            if sim_cash - cost < ZERO:
                rejected.append(o)
                violations.append(
                    f"INV-01 insufficient cash for {o.asset_id}: need={cost}, avail={sim_cash}"
                )
                continue

            # Trial state with this BUY applied
            trial_holdings = dict(sim_holdings)
            trial_holdings[o.asset_id] = trial_holdings.get(o.asset_id, ZERO) + o.units
            trial_cash = sim_cash - cost

            breach_msg = self._check_post_buy_invariants(
                account=account,
                asset=asset,
                trial_cash=trial_cash,
                trial_holdings=trial_holdings,
                pre_buy_metrics=pre_buy_metrics,
                universe=universe,
                idx_map=idx_map,
                prices=prices,
                cov_matrix_annual=cov_matrix_annual,
            )
            if breach_msg is not None:
                rejected.append(o)
                violations.append(breach_msg)
                continue

            # Commit trial state
            sim_cash = trial_cash
            sim_holdings = trial_holdings
            pre_buy_metrics = self._compute_metrics(
                sim_cash, sim_holdings, universe, prices, cov_matrix_annual
            )
            approved.append(o)

        approved_tuple = tuple(approved)
        cert = self._issue_certificate(account.account_id, day, approved_tuple)
        return ComplianceDecision(
            approved=len(rejected) == 0,
            account_id=account.account_id,
            day=day,
            approved_orders=approved_tuple,
            rejected_orders=tuple(rejected),
            violations_prevented=tuple(violations),
            certificate=cert,
        )

    def _compute_metrics(
        self,
        cash: Decimal,
        holdings: Dict[str, Decimal],
        universe: List[AssetSpec],
        prices: Dict[str, float],
        cov_matrix_annual: np.ndarray,
    ) -> dict:
        w = np.zeros(len(universe), dtype=float)
        holdings_val = 0.0
        for i, a in enumerate(universe):
            qty = float(holdings.get(a.asset_id, ZERO))
            val = qty * prices[a.asset_id]
            w[i] = val
            holdings_val += val

        nav = float(cash) + holdings_val
        if nav <= 0.0:
            return {
                "nav": 0.0,
                "weights": w,
                "issuer_w": {},
                "sector_w": {},
                "illiquid_w": 0.0,
                "liquid_w": 1.0,
                "duration": 0.0,
                "vol": 0.0,
            }

        w = w / nav
        issuer_w: Dict[str, float] = defaultdict(float)
        sector_w: Dict[str, float] = defaultdict(float)
        illiquid_w = 0.0
        liquid_fund_w = 0.0
        duration = 0.0

        for i, a in enumerate(universe):
            wi = float(w[i])
            if a.issuer != "GOI":
                issuer_w[a.issuer] += wi
            if a.sector not in ("SOVEREIGN", "CASH_EQUIV"):
                sector_w[a.sector] += wi
            if a.liquidity_tier == LiquidityTier.T3_ILLIQUID:
                illiquid_w += wi
            if a.asset_class == AssetClass.LIQUID_FUND:
                liquid_fund_w += wi
            duration += wi * a.duration_years

        vol = float(np.sqrt(max(0.0, float(w @ cov_matrix_annual @ w))))
        liquid_w = float(cash) / nav + liquid_fund_w
        return {
            "nav": nav,
            "weights": w,
            "issuer_w": dict(issuer_w),
            "sector_w": dict(sector_w),
            "illiquid_w": illiquid_w,
            "liquid_w": liquid_w,
            "duration": duration,
            "vol": vol,
        }

    def _check_post_buy_invariants(
        self,
        account: ClientAccount,
        asset: AssetSpec,
        trial_cash: Decimal,
        trial_holdings: Dict[str, Decimal],
        pre_buy_metrics: dict,
        universe: List[AssetSpec],
        idx_map: Dict[str, int],
        prices: Dict[str, float],
        cov_matrix_annual: np.ndarray,
    ) -> Optional[str]:
        m = account.mandate
        pm = self._compute_metrics(trial_cash, trial_holdings, universe, prices, cov_matrix_annual)
        eps = 1e-4

        if asset.issuer != "GOI":
            iw = pm["issuer_w"].get(asset.issuer, 0.0)
            if iw > m.max_single_issuer_pct + eps:
                return f"INV-05 issuer {asset.issuer} cap exceeded: {iw:.3f} > {m.max_single_issuer_pct:.3f}"

        if asset.sector not in ("SOVEREIGN", "CASH_EQUIV"):
            sw = pm["sector_w"].get(asset.sector, 0.0)
            if sw > m.max_sector_pct + eps:
                return f"INV-06 sector {asset.sector} cap exceeded: {sw:.3f} > {m.max_sector_pct:.3f}"

        if asset.liquidity_tier == LiquidityTier.T3_ILLIQUID:
            if pm["illiquid_w"] > m.max_illiquid_pct + eps:
                return f"INV-07 illiquid cap exceeded: {pm['illiquid_w']:.3f} > {m.max_illiquid_pct:.3f}"

        if pm["duration"] > m.max_portfolio_duration + 1e-3 and pm["duration"] > pre_buy_metrics["duration"]:
            return f"INV-08 duration cap exceeded: {pm['duration']:.2f} > {m.max_portfolio_duration:.2f}"

        if pm["vol"] > m.max_volatility_annual + eps and pm["vol"] > pre_buy_metrics["vol"]:
            return f"INV-09 ex-ante vol cap exceeded: {pm['vol']:.4f} > {m.max_volatility_annual:.4f}"

        # INV-10: Cash + T1 liquid funds must stay above min_cash_buffer_pct (unless buying a liquid fund itself)
        if asset.asset_class != AssetClass.LIQUID_FUND:
            if pm["liquid_w"] < m.min_cash_buffer_pct - eps:
                return f"INV-10 liquidity buffer breached: {pm['liquid_w']:.3f} < {m.min_cash_buffer_pct:.3f}"

        return None

    def audit_post_trade_invariants(
        self,
        account: ClientAccount,
        universe: List[AssetSpec],
        prices: Dict[str, float],
        cov_matrix_annual: np.ndarray,
    ) -> List[str]:
        """Audit current account ledger for any active invariant breaches."""
        breaches: List[str] = []
        m = account.mandate

        if account.cash < ZERO:
            breaches.append(f"INV-01 negative cash {account.cash}")

        for aid, qty in account.holdings.items():
            if qty < ZERO:
                breaches.append(f"INV-02 negative units on {aid}: {qty}")

        pm = self._compute_metrics(account.cash, account.holdings, universe, prices, cov_matrix_annual)
        if pm["nav"] <= 0.0:
            return breaches

        for asset in universe:
            qty = account.holdings.get(asset.asset_id, ZERO)
            if qty > ZERO:
                ok, why = is_asset_suitable(asset, account)
                if not ok:
                    breaches.append(f"INV-04 unsuitable holding {asset.asset_id}: {why}")

        for issuer, iw in pm["issuer_w"].items():
            if iw > m.max_single_issuer_pct + 0.015:
                breaches.append(f"INV-05 issuer {issuer}={iw:.3f} > {m.max_single_issuer_pct:.3f}")

        for sector, sw in pm["sector_w"].items():
            if sw > m.max_sector_pct + 0.015:
                breaches.append(f"INV-06 sector {sector}={sw:.3f} > {m.max_sector_pct:.3f}")

        if pm["illiquid_w"] > m.max_illiquid_pct + 0.015:
            breaches.append(f"INV-07 illiquid={pm['illiquid_w']:.3f} > {m.max_illiquid_pct:.3f}")

        if pm["duration"] > m.max_portfolio_duration + 0.25:
            breaches.append(f"INV-08 duration={pm['duration']:.2f} > {m.max_portfolio_duration:.2f}")

        if pm["vol"] > m.max_volatility_annual + 0.015:
            breaches.append(f"INV-09 vol={pm['vol']:.4f} > {m.max_volatility_annual:.4f}")

        return breaches
