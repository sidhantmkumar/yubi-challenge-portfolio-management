"""Stochastic multi-regime 504-day (2-year) market and client lifecycle simulator."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Literal, Tuple

import numpy as np

from yubi_pms.models import (
    AssetSpec,
    CreditRating,
    MarketRegime,
    MarketSnapshot,
    RiskProfile,
    q_money,
)
from yubi_pms.universe import INITIAL_PRICES

ScenarioName = Literal["baseline", "credit_crash", "rate_shock", "liquidity_crunch"]


@dataclass(frozen=True)
class LifecycleEvent:
    """Mid-horizon client cash flow or IPS change event."""

    day: int
    account_id: str
    event_kind: Literal["CONTRIBUTION", "WITHDRAWAL", "RISK_DOWNGRADE", "ISSUER_BAN"]
    amount: Decimal = Decimal("0")
    new_issuer_ban: str = ""


_REGIME_PARAMS: Dict[MarketRegime, dict] = {
    MarketRegime.NORMAL: {
        "eq_drift": 0.11,
        "eq_vol_mult": 1.0,
        "rate_drift_bps": 0.0,
        "rate_vol_bps": 4.5,
        "spread_drift_bps": 0.0,
        "spread_vol_bps": 3.0,
        "liq_mult": 1.0,
        "df_t": 8.0,
    },
    MarketRegime.BULL_EXPANSION: {
        "eq_drift": 0.18,
        "eq_vol_mult": 0.85,
        "rate_drift_bps": 1.2,
        "rate_vol_bps": 4.0,
        "spread_drift_bps": -1.5,
        "spread_vol_bps": 2.5,
        "liq_mult": 0.9,
        "df_t": 10.0,
    },
    MarketRegime.INFLATION_RATE_HIKE: {
        "eq_drift": 0.02,
        "eq_vol_mult": 1.25,
        "rate_drift_bps": 8.5,
        "rate_vol_bps": 9.0,
        "spread_drift_bps": 3.5,
        "spread_vol_bps": 5.5,
        "liq_mult": 1.4,
        "df_t": 6.0,
    },
    MarketRegime.RISK_OFF_CRISIS: {
        "eq_drift": -0.32,
        "eq_vol_mult": 2.15,
        "rate_drift_bps": -4.0,
        "rate_vol_bps": 10.5,
        "spread_drift_bps": 16.0,
        "spread_vol_bps": 14.0,
        "liq_mult": 2.8,
        "df_t": 4.5,
    },
    MarketRegime.LIQUIDITY_CRUNCH: {
        "eq_drift": -0.22,
        "eq_vol_mult": 1.85,
        "rate_drift_bps": 5.0,
        "rate_vol_bps": 11.0,
        "spread_drift_bps": 20.0,
        "spread_vol_bps": 15.0,
        "liq_mult": 4.0,
        "df_t": 4.0,
    },
}

_TRANSITION_MATRIX: Dict[MarketRegime, Tuple[Tuple[MarketRegime, float], ...]] = {
    MarketRegime.NORMAL: (
        (MarketRegime.NORMAL, 0.965),
        (MarketRegime.BULL_EXPANSION, 0.018),
        (MarketRegime.INFLATION_RATE_HIKE, 0.011),
        (MarketRegime.RISK_OFF_CRISIS, 0.004),
        (MarketRegime.LIQUIDITY_CRUNCH, 0.002),
    ),
    MarketRegime.BULL_EXPANSION: (
        (MarketRegime.BULL_EXPANSION, 0.965),
        (MarketRegime.NORMAL, 0.025),
        (MarketRegime.INFLATION_RATE_HIKE, 0.008),
        (MarketRegime.RISK_OFF_CRISIS, 0.002),
    ),
    MarketRegime.INFLATION_RATE_HIKE: (
        (MarketRegime.INFLATION_RATE_HIKE, 0.945),
        (MarketRegime.NORMAL, 0.030),
        (MarketRegime.RISK_OFF_CRISIS, 0.015),
        (MarketRegime.LIQUIDITY_CRUNCH, 0.010),
    ),
    MarketRegime.RISK_OFF_CRISIS: (
        (MarketRegime.RISK_OFF_CRISIS, 0.915),
        (MarketRegime.LIQUIDITY_CRUNCH, 0.030),
        (MarketRegime.NORMAL, 0.055),
    ),
    MarketRegime.LIQUIDITY_CRUNCH: (
        (MarketRegime.LIQUIDITY_CRUNCH, 0.900),
        (MarketRegime.RISK_OFF_CRISIS, 0.045),
        (MarketRegime.NORMAL, 0.055),
    ),
}


def generate_market_path(
    universe: List[AssetSpec],
    num_days: int = 504,
    seed: int = 2026,
    scenario: ScenarioName = "baseline",
) -> List[MarketSnapshot]:
    """Generate a 504-day (2-year) fat-tailed multi-asset market path with bond duration & spread shocks."""
    rng = np.random.default_rng(seed)
    prices: Dict[str, float] = {a.asset_id: INITIAL_PRICES.get(a.asset_id, 100.0) for a in universe}

    regime = MarketRegime.NORMAL
    policy_rate = 0.065
    credit_spread_bps = 110.0

    snapshots: List[MarketSnapshot] = []
    dt = 1.0 / 252.0
    sqrt_dt = float(np.sqrt(dt))

    for day in range(num_days):
        # Deterministic scenario injections overlaid on stochastic Markov regimes
        if scenario == "credit_crash" and 120 <= day <= 195:
            regime = MarketRegime.RISK_OFF_CRISIS
        elif scenario == "rate_shock" and 90 <= day <= 170:
            regime = MarketRegime.INFLATION_RATE_HIKE
        elif scenario == "liquidity_crunch" and 140 <= day <= 210:
            regime = MarketRegime.LIQUIDITY_CRUNCH
        elif day > 0:
            transitions = _TRANSITION_MATRIX[regime]
            states = [s for s, _ in transitions]
            probs = [p for _, p in transitions]
            regime = states[int(rng.choice(len(states), p=probs))]

        rp = _REGIME_PARAMS[regime]
        df = rp["df_t"]
        t_scale = np.sqrt((df - 2.0) / df)

        # Common systematic factors (Student-t fat tails)
        eq_shock = float(rng.standard_t(df) * t_scale)
        rate_shock_bps = (
            rp["rate_drift_bps"] * (1.0 if scenario != "rate_shock" else 2.1) * dt * 252.0 / 40.0
            + float(rng.standard_t(df) * t_scale) * rp["rate_vol_bps"]
        )
        spread_shock_bps = (
            rp["spread_drift_bps"] * dt * 252.0 / 40.0
            + float(rng.standard_t(df) * t_scale) * rp["spread_vol_bps"]
        )

        # Anchor policy rate and spreads softly so they remain realistic
        policy_rate = float(np.clip(policy_rate + rate_shock_bps * 0.0001, 0.025, 0.135))
        credit_spread_bps = float(np.clip(credit_spread_bps + spread_shock_bps * 0.35, 60.0, 550.0))

        d_rate = rate_shock_bps * 0.0001
        d_spread = spread_shock_bps * 0.0001

        daily_returns: Dict[str, float] = {}
        new_prices: Dict[str, float] = {}

        for asset in universe:
            idio_shock = float(rng.standard_t(df) * t_scale)
            carry = asset.base_yield_annual * dt

            # Bond duration + convexity + credit spread impact + equity factor + idiosyncratic vol
            rate_pnl = asset.rate_sensitivity * d_rate + 0.5 * asset.convexity * (d_rate ** 2)
            spread_pnl = asset.credit_spread_sensitivity * d_spread
            eq_factor = asset.equity_beta * (
                rp["eq_drift"] * dt + 0.14 * rp["eq_vol_mult"] * sqrt_dt * eq_shock
            )
            idio_vol = max(0.004, asset.base_vol_annual * 0.55) * rp["eq_vol_mult"]
            idio_pnl = idio_vol * sqrt_dt * idio_shock

            raw_ret = carry + rate_pnl + spread_pnl + eq_factor + idio_pnl
            # Realistic single-day price move bounds
            clamped_ret = float(np.clip(raw_ret, -0.18, 0.18))
            daily_returns[asset.asset_id] = clamped_ret
            px = max(1.0, prices[asset.asset_id] * (1.0 + clamped_ret))
            new_prices[asset.asset_id] = round(px, 6)

        downgrades: Dict[str, CreditRating] = {}
        if day == 155 and scenario in ("baseline", "credit_crash", "liquidity_crunch"):
            # Mid-horizon corporate credit downgrade event tests reactive suitability compliance
            downgrades["AA_ICICI_5Y"] = CreditRating.A
        if day == 280 and scenario in ("credit_crash", "liquidity_crunch"):
            downgrades["AAA_REC_7Y"] = CreditRating.AA

        prices = new_prices
        snapshots.append(
            MarketSnapshot(
                day=day,
                regime=regime,
                prices=dict(prices),
                returns=daily_returns,
                policy_rate=policy_rate,
                credit_spread_bps=credit_spread_bps,
                liquidity_multiplier=rp["liq_mult"],
                downgraded_assets=downgrades,
            )
        )

    return snapshots


def generate_lifecycle_events(
    account_ids: List[str],
    initial_aums: Dict[str, Decimal],
    num_days: int = 504,
    seed: int = 99,
    scenario: ScenarioName = "baseline",
) -> Dict[int, List[LifecycleEvent]]:
    """Generate mid-horizon deposits, withdrawals, IPS risk downgrades, and issuer bans."""
    rng = np.random.default_rng(seed)
    schedule: Dict[int, List[LifecycleEvent]] = {}

    def _add(ev: LifecycleEvent) -> None:
        schedule.setdefault(ev.day, []).append(ev)

    for idx, aid in enumerate(account_ids):
        aum = float(initial_aums[aid])

        # Periodic or unexpected cash flows across accounts
        contrib_day = int(rng.integers(45, max(46, num_days - 60)))
        if idx % 3 == 0:
            _add(
                LifecycleEvent(
                    day=contrib_day,
                    account_id=aid,
                    event_kind="CONTRIBUTION",
                    amount=q_money(aum * float(rng.uniform(0.04, 0.12))),
                )
            )

        withdraw_day = int(rng.integers(90, max(91, num_days - 30)))
        if idx % 2 == 0 or scenario == "liquidity_crunch":
            pct = float(rng.uniform(0.05, 0.14)) if scenario != "liquidity_crunch" else float(rng.uniform(0.08, 0.18))
            _add(
                LifecycleEvent(
                    day=withdraw_day,
                    account_id=aid,
                    event_kind="WITHDRAWAL",
                    amount=q_money(aum * pct),
                )
            )

        # Mid-horizon IPS tightening for select clients
        if idx in (4, 17, 33) and num_days > 220:
            _add(
                LifecycleEvent(
                    day=180 + (idx % 5) * 10,
                    account_id=aid,
                    event_kind="RISK_DOWNGRADE",
                )
            )
        if idx in (8, 25, 41) and num_days > 260:
            _add(
                LifecycleEvent(
                    day=220 + (idx % 4) * 8,
                    account_id=aid,
                    event_kind="ISSUER_BAN",
                    new_issuer_ban="TATA" if idx % 2 == 0 else "HDFC",
                )
            )

    return schedule


def apply_risk_downgrade_to_mandate(current: RiskProfile) -> RiskProfile:
    """Step down a client's risk tier by one notch without going below CONSERVATIVE."""
    val = int(current)
    return RiskProfile(max(1, val - 1))
