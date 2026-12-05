"""Multi-Agent Orchestrator: coordinates 5 agents across 50 accounts over a 504-day horizon."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any, Dict, List, Optional

import numpy as np

from yubi_pms.agents import (
    AllocationAgent,
    ComplianceGuardAgent,
    ExecutionAgent,
    MarketRegimeAgent,
    SuitabilityAgent,
)
from yubi_pms.agents.suitability import is_asset_suitable
from yubi_pms.models import (
    AssetSpec,
    AuditRecord,
    ClientAccount,
    MarketRegime,
    MarketSnapshot,
    OrderSide,
    ProposedOrder,
    RegimeEstimate,
    ZERO,
    q_money,
    q_money_down,
    q_units_down,
)
from yubi_pms.simulator import (
    LifecycleEvent,
    ScenarioName,
    apply_risk_downgrade_to_mandate,
    generate_lifecycle_events,
    generate_market_path,
)
from yubi_pms.universe import INITIAL_PRICES, build_default_universe, generate_client_accounts


@dataclass
class SimulationSummary:
    scenario: str
    seed: int
    num_accounts: int
    num_days: int
    elapsed_seconds: float
    avg_step_latency_ms: float
    p95_rebalance_latency_ms: float
    total_initial_aum: float
    total_final_aum: float
    total_net_flows: float
    aggregate_twr_pct: float
    mean_cagr_pct: float
    mean_sharpe: float
    worst_max_drawdown_pct: float
    total_orders_proposed: int
    total_orders_executed: int
    total_violations_prevented: int
    active_compliance_breaches: int
    unsuitable_trades_executed: int
    total_account_days_audited: int
    regime_counts: Dict[str, int]
    account_summaries: List[Dict[str, Any]]
    timeline: List[Dict[str, Any]]
    audit_log: List[Dict[str, Any]]


class PortfolioOrchestrator:
    """Runs the 5-agent closed-loop portfolio management pipeline."""

    def __init__(
        self,
        universe: Optional[List[AssetSpec]] = None,
        accounts: Optional[List[ClientAccount]] = None,
        rebalance_cadence_days: int = 21,
    ) -> None:
        self.universe = universe if universe is not None else build_default_universe()
        self.accounts = accounts if accounts is not None else generate_client_accounts(count=50, seed=42)
        self.rebalance_cadence_days = rebalance_cadence_days

        self.regime_agent = MarketRegimeAgent(self.universe)
        self.suitability_agent = SuitabilityAgent()
        self.allocation_agent = AllocationAgent()
        self.compliance_guard = ComplianceGuardAgent(fee_bps=5.0)
        self.execution_agent = ExecutionAgent(self.compliance_guard, fee_bps=5.0)

    def run_simulation(
        self,
        num_days: int = 504,
        seed: int = 2026,
        scenario: ScenarioName = "baseline",
    ) -> SimulationSummary:
        t_start = time.perf_counter()

        # Deep-copy mutable universe specs and accounts for clean isolated runs
        universe = [copy.deepcopy(a) for a in self.universe]
        accounts = [copy.deepcopy(acc) for acc in self.accounts]
        asset_idx = {a.asset_id: i for i, a in enumerate(universe)}

        self.regime_agent = MarketRegimeAgent(universe)
        self.compliance_guard = ComplianceGuardAgent(fee_bps=5.0)
        self.execution_agent = ExecutionAgent(self.compliance_guard, fee_bps=5.0)

        snapshots = generate_market_path(universe, num_days=num_days, seed=seed, scenario=scenario)
        initial_aums = {acc.account_id: acc.initial_aum for acc in accounts}
        lifecycle = generate_lifecycle_events(
            [acc.account_id for acc in accounts],
            initial_aums,
            num_days=num_days,
            seed=seed + 57,
            scenario=scenario,
        )

        # Tracking containers
        nav_histories: Dict[str, List[float]] = {acc.account_id: [] for acc in accounts}
        daily_twr_returns: Dict[str, List[float]] = {acc.account_id: [] for acc in accounts}
        prev_navs: Dict[str, float] = {acc.account_id: float(acc.initial_aum) for acc in accounts}

        audit_log: List[AuditRecord] = []
        timeline: List[Dict[str, Any]] = []
        regime_counts: Dict[str, int] = {r.value: 0 for r in MarketRegime}
        rebalance_latencies_ms: List[float] = []
        step_latencies_ms: List[float] = []

        total_orders_proposed = 0
        total_orders_executed = 0
        total_violations_prevented = 0
        active_compliance_breaches = 0
        unsuitable_trades_executed = 0
        total_account_days_audited = 0

        for snap in snapshots:
            day_t0 = time.perf_counter()
            day = snap.day
            prices = snap.prices

            # Apply market credit rating downgrades dynamically to universe specs
            downgraded_ids = set()
            if snap.downgraded_assets:
                for i, asset in enumerate(universe):
                    if asset.asset_id in snap.downgraded_assets:
                        new_rating = snap.downgraded_assets[asset.asset_id]
                        universe[i] = AssetSpec(
                            **{**asdict(asset), "credit_rating": new_rating}
                        )
                        downgraded_ids.add(asset.asset_id)
                        audit_log.append(
                            AuditRecord(
                                day=day,
                                account_id="MARKET",
                                agent="MarketRegimeAgent",
                                event_type="RATING_DOWNGRADE",
                                severity="WARNING",
                                detail=f"{asset.asset_id} downgraded to {new_rating.name}",
                            )
                        )

            # 1. MarketRegimeAgent observes market snapshot
            regime_est = self.regime_agent.observe(snap)
            regime_counts[regime_est.detected_regime.value] = (
                regime_counts.get(regime_est.detected_regime.value, 0) + 1
            )

            # Reset monthly turnover counter every 21 trading days
            if day > 0 and day % 21 == 0:
                for acc in accounts:
                    acc.monthly_turnover_notional = ZERO

            day_events = lifecycle.get(day, [])
            events_by_acc: Dict[str, List[LifecycleEvent]] = {}
            for ev in day_events:
                events_by_acc.setdefault(ev.account_id, []).append(ev)

            day_breaches = 0
            day_prevented = 0
            day_total_aum = 0.0

            for acc in accounts:
                acc_events = events_by_acc.get(acc.account_id, [])
                withdrawal_req = ZERO
                contribution_req = ZERO
                ips_changed = False

                for ev in acc_events:
                    if ev.event_kind == "CONTRIBUTION":
                        contribution_req += ev.amount
                        acc.cash += ev.amount
                        acc.total_contributions += ev.amount
                        acc.high_water_mark += ev.amount
                        audit_log.append(
                            AuditRecord(
                                day=day,
                                account_id=acc.account_id,
                                agent="SuitabilityAgent",
                                event_type="CONTRIBUTION",
                                severity="INFO",
                                detail=f"Cash contribution +{ev.amount}",
                            )
                        )
                    elif ev.event_kind == "WITHDRAWAL":
                        withdrawal_req += ev.amount
                    elif ev.event_kind == "RISK_DOWNGRADE":
                        acc.mandate.risk_profile = apply_risk_downgrade_to_mandate(
                            acc.mandate.risk_profile
                        )
                        acc.mandate.max_volatility_annual = round(
                            acc.mandate.max_volatility_annual * 0.85, 4
                        )
                        ips_changed = True
                        audit_log.append(
                            AuditRecord(
                                day=day,
                                account_id=acc.account_id,
                                agent="SuitabilityAgent",
                                event_type="IPS_RISK_DOWNGRADE",
                                severity="WARNING",
                                detail=f"Client downgraded to {acc.mandate.risk_profile.name}",
                            )
                        )
                    elif ev.event_kind == "ISSUER_BAN" and ev.new_issuer_ban:
                        acc.mandate.restricted_issuers = acc.mandate.restricted_issuers | {
                            ev.new_issuer_ban
                        }
                        ips_changed = True
                        audit_log.append(
                            AuditRecord(
                                day=day,
                                account_id=acc.account_id,
                                agent="SuitabilityAgent",
                                event_type="IPS_ISSUER_BAN",
                                severity="WARNING",
                                detail=f"Added restricted issuer {ev.new_issuer_ban}",
                            )
                        )

                # Compute pre-trade net flow for TWR calculation
                pre_flow_nav = float(acc.nav(prices)) - float(contribution_req)
                if prev_navs[acc.account_id] > 0:
                    daily_ret = (pre_flow_nav - prev_navs[acc.account_id]) / prev_navs[
                        acc.account_id
                    ]
                else:
                    daily_ret = 0.0

                # Determine if rebalance / remediation is required today
                held_downgraded = any(
                    acc.holdings.get(aid, ZERO) > ZERO for aid in downgraded_ids
                )
                pre_audit_issues = self.compliance_guard.audit_post_trade_invariants(
                    acc, universe, prices, regime_est.cov_matrix_annual
                )
                drift_triggered = self._has_drift_exceeded(acc, prices)

                needs_rebalance = (
                    day == 0
                    or ips_changed
                    or held_downgraded
                    or withdrawal_req > ZERO
                    or contribution_req > ZERO
                    or len(pre_audit_issues) > 0
                    or drift_triggered
                    or (day - acc.last_rebalance_day >= self.rebalance_cadence_days)
                )

                if needs_rebalance:
                    reb_t0 = time.perf_counter()
                    # 2. SuitabilityAgent
                    envelope = self.suitability_agent.evaluate(
                        day, acc, universe, prices, regime_est
                    )

                    # 3. AllocationAgent
                    target_w = self.allocation_agent.compute_target_weights(
                        acc, universe, prices, regime_est, envelope
                    )
                    acc.target_weights = {
                        universe[i].asset_id: float(target_w[i]) for i in range(len(universe))
                    }

                    # If withdrawal pending, target post-withdrawal NAV so sells raise exact cash
                    proposed = self._size_orders_with_withdrawal(
                        day=day,
                        account=acc,
                        universe=universe,
                        prices=prices,
                        target_weights=target_w,
                        envelope=envelope,
                        withdrawal_req=withdrawal_req,
                        liquidity_multiplier=snap.liquidity_multiplier,
                        tight_remediation=len(pre_audit_issues) > 0,
                    )
                    total_orders_proposed += len(proposed)

                    # 4. ComplianceGuardAgent (fail-closed pre-trade invariant check)
                    if proposed:
                        decision = self.compliance_guard.verify_and_filter(
                            day=day,
                            account=acc,
                            proposed_orders=proposed,
                            universe=universe,
                            prices=prices,
                            cov_matrix_annual=regime_est.cov_matrix_annual,
                            liquidity_multiplier=snap.liquidity_multiplier,
                        )
                        if decision.violations_prevented:
                            n_prev = len(decision.violations_prevented)
                            total_violations_prevented += n_prev
                            day_prevented += n_prev
                            audit_log.append(
                                AuditRecord(
                                    day=day,
                                    account_id=acc.account_id,
                                    agent="ComplianceGuardAgent",
                                    event_type="PRE_TRADE_BLOCK",
                                    severity="WARNING",
                                    detail="; ".join(decision.violations_prevented[:3]),
                                )
                            )

                        # 5. ExecutionAgent (requires valid ComplianceCertificate)
                        if decision.approved_orders:
                            batch_id = f"BATCH-D{day}-{acc.account_id}"
                            receipt = self.execution_agent.execute_orders(
                                batch_id=batch_id,
                                day=day,
                                account=acc,
                                orders=decision.approved_orders,
                                certificate=decision.certificate,
                                universe=universe,
                                prices=prices,
                                liquidity_multiplier=snap.liquidity_multiplier,
                            )
                            total_orders_executed += len(receipt.executed_orders)
                            for exec_ord in receipt.executed_orders:
                                if exec_ord.side == OrderSide.BUY:
                                    spec = universe[asset_idx[exec_ord.asset_id]]
                                    ok, _ = is_asset_suitable(spec, acc)
                                    if not ok:
                                        unsuitable_trades_executed += 1

                    acc.last_rebalance_day = day
                    rebalance_latencies_ms.append((time.perf_counter() - reb_t0) * 1000.0)

                # Settle cash withdrawal after rebalance sells have raised liquidity
                if withdrawal_req > ZERO:
                    disbursed = min(acc.cash, withdrawal_req)
                    if disbursed > ZERO:
                        acc.cash -= disbursed
                        acc.total_withdrawals += disbursed
                        acc.high_water_mark = max(Decimal("1"), acc.high_water_mark - disbursed)
                    audit_log.append(
                        AuditRecord(
                            day=day,
                            account_id=acc.account_id,
                            agent="ExecutionAgent",
                            event_type="WITHDRAWAL_SETTLED",
                            severity="INFO",
                            detail=f"Disbursed {disbursed} (requested {withdrawal_req})",
                        )
                    )

                # Post-trade end-of-day audit on all 25,200 account-days
                eod_breaches = self.compliance_guard.audit_post_trade_invariants(
                    acc, universe, prices, regime_est.cov_matrix_annual
                )
                total_account_days_audited += 1
                if eod_breaches:
                    active_compliance_breaches += len(eod_breaches)
                    day_breaches += len(eod_breaches)
                    audit_log.append(
                        AuditRecord(
                            day=day,
                            account_id=acc.account_id,
                            agent="ComplianceGuardAgent",
                            event_type="EOD_INVARIANT_BREACH",
                            severity="CRITICAL",
                            detail="; ".join(eod_breaches),
                        )
                    )

                end_nav = float(acc.nav(prices))
                if end_nav > float(acc.high_water_mark):
                    acc.high_water_mark = q_money(end_nav)

                nav_histories[acc.account_id].append(end_nav)
                daily_twr_returns[acc.account_id].append(daily_ret)
                prev_navs[acc.account_id] = end_nav
                day_total_aum += end_nav

            step_latencies_ms.append((time.perf_counter() - day_t0) * 1000.0)
            timeline.append(
                {
                    "day": day,
                    "true_regime": snap.regime.value,
                    "detected_regime": regime_est.detected_regime.value,
                    "stress_score": round(regime_est.stress_score, 3),
                    "total_aum": round(day_total_aum, 2),
                    "policy_rate": round(snap.policy_rate * 100.0, 2),
                    "credit_spread_bps": round(snap.credit_spread_bps, 1),
                    "breaches": day_breaches,
                    "prevented": day_prevented,
                }
            )

        # Build per-account performance & compliance metrics
        final_prices = snapshots[-1].prices
        account_summaries: List[Dict[str, Any]] = []
        cagrs: List[float] = []
        sharpes: List[float] = []
        max_dds: List[float] = []

        total_init = 0.0
        total_final = 0.0
        total_flows = 0.0

        for acc in accounts:
            rets = np.array(daily_twr_returns[acc.account_id], dtype=float)
            cum_twr = float(np.prod(1.0 + rets) - 1.0)
            years = max(1e-6, num_days / 252.0)
            cagr = (1.0 + cum_twr) ** (1.0 / years) - 1.0
            ann_vol = float(np.std(rets) * np.sqrt(252.0))
            ann_ret = float(np.mean(rets) * 252.0)
            rf = 0.062
            sharpe = (ann_ret - rf) / ann_vol if ann_vol > 1e-6 else 0.0

            # Time-weighted equity curve for clean max drawdown
            twr_curve = np.cumprod(1.0 + rets)
            peaks = np.maximum.accumulate(twr_curve)
            dd_series = (peaks - twr_curve) / np.maximum(peaks, 1e-9)
            max_dd = float(np.max(dd_series))

            fin_nav = float(acc.nav(final_prices))
            init_nav = float(acc.initial_aum)
            net_flow = float(acc.total_contributions - acc.total_withdrawals)
            total_init += init_nav
            total_final += fin_nav
            total_flows += net_flow
            cagrs.append(cagr)
            sharpes.append(sharpe)
            max_dds.append(max_dd)

            account_summaries.append(
                {
                    "account_id": acc.account_id,
                    "client_name": acc.client_name,
                    "segment": acc.mandate.investor_segment.value,
                    "risk_profile": acc.mandate.risk_profile.name,
                    "initial_aum": round(init_nav, 2),
                    "final_aum": round(fin_nav, 2),
                    "net_flows": round(net_flow, 2),
                    "twr_pct": round(cum_twr * 100.0, 2),
                    "cagr_pct": round(cagr * 100.0, 2),
                    "realized_vol_pct": round(ann_vol * 100.0, 2),
                    "max_vol_limit_pct": round(acc.mandate.max_volatility_annual * 100.0, 2),
                    "max_drawdown_pct": round(max_dd * 100.0, 2),
                    "max_dd_limit_pct": round(acc.mandate.max_drawdown_limit * 100.0, 2),
                    "sharpe": round(sharpe, 2),
                    "fees_paid": float(acc.cumulative_fees),
                    "cash_pct": round(acc.cash_weight(final_prices) * 100.0, 2),
                    "weights": {
                        k: round(v * 100.0, 2)
                        for k, v in acc.weights(final_prices).items()
                        if v > 0.001
                    },
                    "nav_series": [round(x, 2) for x in nav_histories[acc.account_id][::5]],
                }
            )

        elapsed = time.perf_counter() - t_start
        agg_twr = (total_final - total_flows - total_init) / max(1.0, total_init) * 100.0

        return SimulationSummary(
            scenario=scenario,
            seed=seed,
            num_accounts=len(accounts),
            num_days=num_days,
            elapsed_seconds=round(elapsed, 3),
            avg_step_latency_ms=round(float(np.mean(step_latencies_ms)), 3),
            p95_rebalance_latency_ms=round(
                float(np.percentile(rebalance_latencies_ms, 95)) if rebalance_latencies_ms else 0.0,
                3,
            ),
            total_initial_aum=round(total_init, 2),
            total_final_aum=round(total_final, 2),
            total_net_flows=round(total_flows, 2),
            aggregate_twr_pct=round(agg_twr, 2),
            mean_cagr_pct=round(float(np.mean(cagrs)) * 100.0, 2),
            mean_sharpe=round(float(np.mean(sharpes)), 2),
            worst_max_drawdown_pct=round(float(np.max(max_dds)) * 100.0, 2),
            total_orders_proposed=total_orders_proposed,
            total_orders_executed=total_orders_executed,
            total_violations_prevented=total_violations_prevented,
            active_compliance_breaches=active_compliance_breaches,
            unsuitable_trades_executed=unsuitable_trades_executed,
            total_account_days_audited=total_account_days_audited,
            regime_counts=regime_counts,
            account_summaries=account_summaries,
            timeline=timeline,
            audit_log=[asdict(r) for r in audit_log[-250:]],
        )

    def _has_drift_exceeded(self, account: ClientAccount, prices: Dict[str, float]) -> bool:
        if not account.target_weights:
            return False
        cur = account.weights(prices)
        tol = account.mandate.drift_tolerance_pct
        for aid, tw in account.target_weights.items():
            if abs(cur.get(aid, 0.0) - tw) > tol:
                return True
        return False

    def _size_orders_with_withdrawal(
        self,
        day: int,
        account: ClientAccount,
        universe: List[AssetSpec],
        prices: Dict[str, float],
        target_weights: np.ndarray,
        envelope,
        withdrawal_req: Decimal,
        liquidity_multiplier: float,
        tight_remediation: bool = False,
    ):
        if withdrawal_req <= ZERO:
            return self.allocation_agent.generate_orders(
                day=day,
                account=account,
                universe=universe,
                prices=prices,
                target_weights=target_weights,
                envelope=envelope,
                liquidity_multiplier=liquidity_multiplier,
                tight_remediation=tight_remediation,
            )

        # When servicing a withdrawal, target post-withdrawal NAV so sells free up cash cleanly
        nav_now = account.nav(prices)
        post_nav = max(1.0, float(nav_now - withdrawal_req))
        sells: List[ProposedOrder] = []
        forced_set = set(envelope.forced_liquidation_assets)

        for i, asset in enumerate(universe):
            aid = asset.asset_id
            held_qty = account.holdings.get(aid, ZERO)
            if held_qty <= ZERO:
                continue
            px = prices[aid]
            cur_val = float(held_qty) * px
            target_val = 0.0 if aid in forced_set else float(target_weights[i]) * post_nav
            if aid in forced_set or cur_val - target_val > 100.0:
                raw_units = held_qty if aid in forced_set else q_units_down((cur_val - target_val) / px)
                sell_units = min(held_qty, raw_units)
                if sell_units > ZERO:
                    est_notional = q_money_down(float(sell_units) * px * 0.995)
                    sells.append(
                        ProposedOrder(
                            order_id=f"ORD-D{day}-{account.account_id}-S-{aid}",
                            account_id=account.account_id,
                            asset_id=aid,
                            side=OrderSide.SELL,
                            units=sell_units,
                            limit_price=px,
                            estimated_notional=est_notional,
                            reason="withdrawal_liquidity_raise",
                        )
                    )
        return tuple(sells)
