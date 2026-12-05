"""Execution & Settlement Agent: idempotent, certificate-gated, cash-safe settlement."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Dict, List, Set, Tuple

from yubi_pms.agents.compliance import ComplianceGuardAgent, ComplianceViolationError
from yubi_pms.models import (
    AssetSpec,
    ClientAccount,
    ComplianceCertificate,
    ExecutionReceipt,
    OrderSide,
    ProposedOrder,
    ZERO,
    q_money,
    q_money_down,
    q_units_down,
)


class ExecutionAgent:
    """Executes only ComplianceGuard-certified orders with realistic slippage and idempotency."""

    def __init__(self, compliance_guard: ComplianceGuardAgent, fee_bps: float = 5.0) -> None:
        self._guard = compliance_guard
        self._fee_bps = fee_bps
        self._executed_batches: Set[str] = set()

    def execute_orders(
        self,
        batch_id: str,
        day: int,
        account: ClientAccount,
        orders: Tuple[ProposedOrder, ...],
        certificate: ComplianceCertificate | None,
        universe: List[AssetSpec],
        prices: Dict[str, float],
        liquidity_multiplier: float = 1.0,
    ) -> ExecutionReceipt:
        """Verify ComplianceCertificate, enforce idempotency, and settle orders atomically."""
        if batch_id in self._executed_batches:
            raise ComplianceViolationError(f"Duplicate execution batch blocked: {batch_id}")

        if not self._guard.verify_certificate(certificate, account.account_id, day, orders):
            raise ComplianceViolationError(
                f"Execution blocked: invalid or missing ComplianceCertificate for {account.account_id} day={day}"
            )

        self._executed_batches.add(batch_id)
        asset_map = {a.asset_id: a for a in universe}

        # Execute SELLs first so cash proceeds settle before BUYs
        ordered = sorted(orders, key=lambda o: 0 if o.side == OrderSide.SELL else 1)

        executed: List[ProposedOrder] = []
        total_fees = ZERO
        total_slippage = ZERO
        starting_cash = account.cash

        for order in ordered:
            asset = asset_map[order.asset_id]
            mid_px = prices[order.asset_id]
            notional_est = float(order.units) * mid_px

            # Square-root market impact model relative to ADV
            adv = max(1_000_000.0, asset.adv_notional / max(1.0, liquidity_multiplier))
            impact_bps = 12.0 * math.sqrt(min(1.0, notional_est / adv))
            half_spread_bps = 0.5 * asset.bid_ask_bps * liquidity_multiplier
            slip_bps = half_spread_bps + impact_bps

            if order.side == OrderSide.SELL:
                held = account.holdings.get(order.asset_id, ZERO)
                sell_units = min(held, order.units)
                if sell_units <= ZERO:
                    continue
                fill_px = mid_px * (1.0 - slip_bps * 0.0001)
                gross = q_money_down(float(sell_units) * fill_px)
                fee = q_money(float(gross) * self._fee_bps * 0.0001)
                net_proceeds = gross - fee
                if net_proceeds < ZERO:
                    net_proceeds = ZERO

                account.holdings[order.asset_id] = held - sell_units
                if account.holdings[order.asset_id] <= ZERO:
                    account.holdings.pop(order.asset_id, None)
                account.cash += net_proceeds
                account.cumulative_fees += fee
                account.monthly_turnover_notional += gross

                slip_cost = q_money(float(sell_units) * (mid_px - fill_px))
                total_fees += fee
                total_slippage += slip_cost
                executed.append(order)
            else:
                fill_px = mid_px * (1.0 + slip_bps * 0.0001)
                unit_cost_with_fee = fill_px * (1.0 + self._fee_bps * 0.0001)

                # Cash-safe clamping: never allow cash < 0.00 even under higher realized slippage
                max_affordable_units = q_units_down(float(account.cash) / unit_cost_with_fee)
                buy_units = min(order.units, max_affordable_units)
                if buy_units <= ZERO:
                    continue

                gross = q_money(float(buy_units) * fill_px)
                fee = q_money(float(gross) * self._fee_bps * 0.0001)
                total_outflow = gross + fee
                while total_outflow > account.cash and buy_units > ZERO:
                    buy_units = q_units_down(float(buy_units) * 0.995)
                    gross = q_money(float(buy_units) * fill_px)
                    fee = q_money(float(gross) * self._fee_bps * 0.0001)
                    total_outflow = gross + fee

                if buy_units <= ZERO or total_outflow > account.cash:
                    continue

                account.cash -= total_outflow
                account.holdings[order.asset_id] = (
                    account.holdings.get(order.asset_id, ZERO) + buy_units
                )
                account.cumulative_fees += fee
                account.monthly_turnover_notional += gross

                slip_cost = q_money(float(buy_units) * (fill_px - mid_px))
                total_fees += fee
                total_slippage += slip_cost
                executed.append(order)

        return ExecutionReceipt(
            batch_id=batch_id,
            account_id=account.account_id,
            day=day,
            executed_orders=tuple(executed),
            total_fees=total_fees,
            total_slippage_cost=total_slippage,
            net_cash_delta=account.cash - starting_cash,
        )
