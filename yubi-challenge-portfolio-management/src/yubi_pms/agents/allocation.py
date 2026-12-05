"""Quantitative Allocation & Optimization Agent: vectorized SLSQP convex QP with analytical Jacobians."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from yubi_pms.models import (
    AssetClass,
    AssetSpec,
    ClientAccount,
    LiquidityTier,
    OrderSide,
    ProposedOrder,
    RegimeEstimate,
    RiskProfile,
    SuitabilityEnvelope,
    ZERO,
    q_money_down,
    q_units_down,
)


class AllocationAgent:
    """Solves per-client constrained mean-variance-turnover optimization and sizes orders."""

    _RISK_AVERSION: Dict[RiskProfile, float] = {
        RiskProfile.CONSERVATIVE: 10.0,
        RiskProfile.MODERATELY_CONSERVATIVE: 7.0,
        RiskProfile.BALANCED: 4.5,
        RiskProfile.GROWTH: 2.8,
        RiskProfile.AGGRESSIVE: 1.8,
    }

    def compute_target_weights(
        self,
        account: ClientAccount,
        universe: List[AssetSpec],
        prices: Dict[str, float],
        regime_est: RegimeEstimate,
        envelope: SuitabilityEnvelope,
    ) -> np.ndarray:
        """Compute optimal target asset weights strictly inside the SuitabilityEnvelope."""
        n = len(universe)
        m = account.mandate
        cur_w_dict = account.weights(prices)
        w_cur = np.array([cur_w_dict.get(a.asset_id, 0.0) for a in universe], dtype=float)

        mu = regime_est.expected_returns_annual
        sigma = regime_est.cov_matrix_annual
        risk_aversion = self._RISK_AVERSION[m.risk_profile] / max(envelope.drawdown_throttle, 0.30)

        tc_vec = np.array([max(1.0, a.bid_ask_bps) * 0.0001 for a in universe], dtype=float)
        turnover_scale = 2.0

        rows: List[np.ndarray] = []
        rhs: List[float] = []

        # 1. Total invested weight <= 1.0 (no leverage)
        rows.append(np.ones(n, dtype=float))
        rhs.append(1.0)

        # 2. Liquidity buffer: sum(w_non_liquid) <= 1 - effective_cash_floor
        non_liquid = np.array(
            [
                0.0
                if (a.asset_class == AssetClass.LIQUID_FUND and envelope.eligible_mask[i])
                else 1.0
                for i, a in enumerate(universe)
            ],
            dtype=float,
        )
        rows.append(non_liquid)
        rhs.append(max(0.0, 1.0 - envelope.effective_cash_floor))

        margin = 0.005
        issuer_groups: Dict[str, List[int]] = defaultdict(list)
        sector_groups: Dict[str, List[int]] = defaultdict(list)
        for i, a in enumerate(universe):
            if a.issuer != "GOI":
                issuer_groups[a.issuer].append(i)
            if a.sector not in ("SOVEREIGN", "CASH_EQUIV"):
                sector_groups[a.sector].append(i)

        for grp in issuer_groups.values():
            if len(grp) > 1:
                row = np.zeros(n, dtype=float)
                row[grp] = 1.0
                rows.append(row)
                rhs.append(max(0.0, m.max_single_issuer_pct - margin))

        for grp in sector_groups.values():
            row = np.zeros(n, dtype=float)
            row[grp] = 1.0
            rows.append(row)
            rhs.append(max(0.0, m.max_sector_pct - margin))

        illiquid_row = np.array(
            [1.0 if a.liquidity_tier == LiquidityTier.T3_ILLIQUID else 0.0 for a in universe],
            dtype=float,
        )
        if np.any(illiquid_row > 0):
            rows.append(illiquid_row)
            rhs.append(max(0.0, m.max_illiquid_pct - (0.002 if m.max_illiquid_pct > 0 else 0.0)))

        durations = np.array([a.duration_years for a in universe], dtype=float)
        rows.append(durations)
        rhs.append(max(0.2, m.max_portfolio_duration - 0.15))

        A_ineq = np.vstack(rows)
        b_ineq = np.array(rhs, dtype=float)
        vol_cap_sq = (envelope.effective_vol_budget) ** 2

        constraints = [
            {
                "type": "ineq",
                "fun": lambda w: b_ineq - A_ineq @ w,
                "jac": lambda w: -A_ineq,
            },
            {
                "type": "ineq",
                "fun": lambda w: vol_cap_sq - float(w @ sigma @ w),
                "jac": lambda w: -2.0 * (sigma @ w),
            },
        ]

        bounds = [(0.0, float(envelope.upper_bounds[i])) for i in range(n)]
        eps = 1e-6

        def objective_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            diff = w - w_cur
            smooth_abs = np.sqrt(diff * diff + eps)
            tc_cost = float(np.sum(tc_vec * smooth_abs)) * turnover_scale
            quad_risk = 0.5 * risk_aversion * float(w @ sigma @ w)
            ret_term = float(np.dot(w, mu))
            obj = quad_risk - ret_term + tc_cost

            grad_tc = (tc_vec * turnover_scale) * (diff / smooth_abs)
            grad = risk_aversion * (sigma @ w) - mu + grad_tc
            return obj, grad

        w0 = np.clip(w_cur.copy(), 0.0, envelope.upper_bounds)
        s0 = float(np.sum(w0))
        if s0 > 0.95:
            w0 *= 0.90 / s0
        elif s0 < 0.05:
            for i, a in enumerate(universe):
                if envelope.eligible_mask[i] and a.asset_class == AssetClass.LIQUID_FUND:
                    w0[i] = min(float(envelope.upper_bounds[i]), 0.25)

        res = minimize(
            objective_and_grad,
            w0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 50, "ftol": 1e-6, "disp": False},
        )

        if res.success and np.all(np.isfinite(res.x)):
            w_opt = np.clip(res.x, 0.0, envelope.upper_bounds)
            w_opt[w_opt < 0.005] = 0.0
            if self._is_weight_feasible(w_opt, universe, envelope, m, sigma):
                return w_opt

        return self._defensive_fallback(universe, envelope)

    @staticmethod
    def _is_weight_feasible(
        w: np.ndarray,
        universe: List[AssetSpec],
        envelope: SuitabilityEnvelope,
        m,
        sigma: np.ndarray,
    ) -> bool:
        if np.sum(w) > 1.0001 or np.any(w < -1e-6):
            return False
        if np.any(w > envelope.upper_bounds + 1e-4):
            return False
        vol = float(np.sqrt(max(0.0, w @ sigma @ w)))
        if vol > m.max_volatility_annual + 1e-4:
            return False
        dur = float(sum(w[i] * universe[i].duration_years for i in range(len(universe))))
        if dur > m.max_portfolio_duration + 1e-4:
            return False
        return True

    @staticmethod
    def _defensive_fallback(
        universe: List[AssetSpec], envelope: SuitabilityEnvelope
    ) -> np.ndarray:
        w = np.zeros(len(universe), dtype=float)
        remaining = max(0.0, 1.0 - envelope.effective_cash_floor)
        for i, a in enumerate(universe):
            if envelope.eligible_mask[i] and a.asset_class == AssetClass.LIQUID_FUND:
                alloc = min(remaining, float(envelope.upper_bounds[i]))
                w[i] = alloc
                remaining -= alloc
        return w

    def generate_orders(
        self,
        day: int,
        account: ClientAccount,
        universe: List[AssetSpec],
        prices: Dict[str, float],
        target_weights: np.ndarray,
        envelope: SuitabilityEnvelope,
        liquidity_multiplier: float = 1.0,
        tight_remediation: bool = False,
    ) -> Tuple[ProposedOrder, ...]:
        """Translate target weights into cash-safe, sell-first ProposedOrders."""
        nav_dec = account.nav(prices)
        nav = float(nav_dec)
        if nav <= 0.0:
            return ()

        sells: List[ProposedOrder] = []
        buys: List[ProposedOrder] = []
        min_trade_notional = 50.0 if tight_remediation else max(150.0, 0.0025 * nav)
        forced_set = set(envelope.forced_liquidation_assets)
        expected_sell_proceeds = ZERO

        for i, asset in enumerate(universe):
            aid = asset.asset_id
            held_qty = account.holdings.get(aid, ZERO)
            if held_qty <= ZERO:
                continue

            px = prices[aid]
            cur_val = float(held_qty) * px
            target_val = 0.0 if aid in forced_set else float(target_weights[i]) * nav

            if aid in forced_set:
                sell_units = held_qty
                reason = "forced_suitability_unwind"
            elif cur_val - target_val > min_trade_notional:
                raw_units = (cur_val - target_val) / px
                sell_units = min(held_qty, q_units_down(raw_units))
                reason = "rebalance_trim"
            else:
                continue

            if sell_units <= ZERO:
                continue

            slip_factor = 1.0 - (asset.bid_ask_bps * liquidity_multiplier * 0.0001 + 0.0008)
            est_notional = q_money_down(float(sell_units) * px * max(0.95, slip_factor))
            expected_sell_proceeds += est_notional
            sells.append(
                ProposedOrder(
                    order_id=f"ORD-D{day}-{account.account_id}-S-{aid}",
                    account_id=account.account_id,
                    asset_id=aid,
                    side=OrderSide.SELL,
                    units=sell_units,
                    limit_price=px,
                    estimated_notional=est_notional,
                    reason=reason,
                )
            )

        avail_cash = float(account.cash + expected_sell_proceeds) * 0.996
        raw_buys: List[Tuple[int, AssetSpec, float, str]] = []
        for i, asset in enumerate(universe):
            aid = asset.asset_id
            if not envelope.eligible_mask[i] or aid in forced_set:
                continue
            px = prices[aid]
            cur_val = float(account.holdings.get(aid, ZERO)) * px
            target_val = float(target_weights[i]) * nav
            delta = target_val - cur_val
            if delta > min_trade_notional:
                raw_buys.append((i, asset, delta, "rebalance_add"))

        total_buy_req = sum(b[2] for b in raw_buys)
        scale = 1.0
        if total_buy_req > avail_cash and total_buy_req > 0.0:
            scale = max(0.0, avail_cash / total_buy_req)

        for _, asset, delta, reason in raw_buys:
            aid = asset.asset_id
            px = prices[aid]
            buy_notional = delta * scale
            if buy_notional < min_trade_notional:
                continue
            slip_markup = 1.0 + asset.bid_ask_bps * liquidity_multiplier * 0.0001 + 0.0008
            units = q_units_down(buy_notional / (px * slip_markup))
            if units <= ZERO:
                continue
            est_notional = q_money_down(float(units) * px)
            buys.append(
                ProposedOrder(
                    order_id=f"ORD-D{day}-{account.account_id}-B-{aid}",
                    account_id=account.account_id,
                    asset_id=aid,
                    side=OrderSide.BUY,
                    units=units,
                    limit_price=px,
                    estimated_notional=est_notional,
                    reason=reason,
                )
            )

        return tuple(sells + buys)
