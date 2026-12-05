"""Invariant verification tests for all 10 ComplianceGuardAgent boundaries & HMAC gate."""

from __future__ import annotations

import unittest
from decimal import Decimal

import numpy as np

from yubi_pms.agents import (
    ComplianceGuardAgent,
    ComplianceViolationError,
    ExecutionAgent,
    MarketRegimeAgent,
)
from yubi_pms.models import (
    AssetClass,
    ClientAccount,
    CreditRating,
    InvestorSegment,
    MandateIPS,
    MarketRegime,
    MarketSnapshot,
    OrderSide,
    ProposedOrder,
    RiskProfile,
)
from yubi_pms.universe import INITIAL_PRICES, build_default_universe


class TestComplianceInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.universe = build_default_universe()
        self.asset_map = {a.asset_id: a for a in self.universe}
        self.regime_agent = MarketRegimeAgent(self.universe)
        snap = MarketSnapshot(
            day=0,
            regime=MarketRegime.NORMAL,
            prices=dict(INITIAL_PRICES),
            returns={a.asset_id: 0.0 for a in self.universe},
            policy_rate=0.065,
            credit_spread_bps=110.0,
            liquidity_multiplier=1.0,
        )
        self.cov = self.regime_agent.observe(snap).cov_matrix_annual
        self.guard = ComplianceGuardAgent()
        self.exec_agent = ExecutionAgent(self.guard)

    def _make_account(self, **mandate_overrides) -> ClientAccount:
        defaults = dict(
            risk_profile=RiskProfile.GROWTH,
            investor_segment=InvestorSegment.HNI_GROWTH,
            max_volatility_annual=0.14,
            max_drawdown_limit=0.18,
            min_cash_buffer_pct=0.05,
            max_single_issuer_pct=0.15,
            max_sector_pct=0.25,
            max_illiquid_pct=0.10,
            max_portfolio_duration=4.5,
            min_credit_rating=CreditRating.A,
            allowed_asset_classes=frozenset(AssetClass),
            restricted_issuers=frozenset({"TATA"}),
            esg_only=False,
            accredited=True,
        )
        defaults.update(mandate_overrides)
        return ClientAccount(
            account_id="TEST-001",
            client_name="Test Account",
            initial_aum=Decimal("1000000.00"),
            cash=Decimal("1000000.00"),
            holdings={},
            mandate=MandateIPS(**defaults),
            high_water_mark=Decimal("1000000.00"),
        )

    def _buy(self, aid: str, units: str) -> ProposedOrder:
        u = Decimal(units)
        px = INITIAL_PRICES[aid]
        return ProposedOrder(
            order_id=f"O-{aid}-{units}",
            account_id="TEST-001",
            asset_id=aid,
            side=OrderSide.BUY,
            units=u,
            limit_price=px,
            estimated_notional=u * Decimal(str(px)),
            reason="adversarial_probe",
        )

    def _sell(self, aid: str, units: str) -> ProposedOrder:
        u = Decimal(units)
        px = INITIAL_PRICES[aid]
        return ProposedOrder(
            order_id=f"OS-{aid}-{units}",
            account_id="TEST-001",
            asset_id=aid,
            side=OrderSide.SELL,
            units=u,
            limit_price=px,
            estimated_notional=u * Decimal(str(px)),
            reason="adversarial_probe",
        )

    def test_inv01_blocks_cash_overdraft(self) -> None:
        acc = self._make_account()
        # Attempt to buy 12,000 units @ 100 = 1,200,000 > 1,000,000 cash
        dec = self.guard.verify_and_filter(
            0, acc, (self._buy("SOV_GSEC_3Y", "12000"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-01" in v for v in dec.violations_prevented))

    def test_inv02_blocks_oversell_and_shorting(self) -> None:
        acc = self._make_account()
        dec = self.guard.verify_and_filter(
            0, acc, (self._sell("SOV_GSEC_3Y", "10"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-02" in v for v in dec.violations_prevented))

    def test_inv03_blocks_same_tick_wash_churn(self) -> None:
        acc = self._make_account()
        acc.holdings["SOV_GSEC_3Y"] = Decimal("500")
        orders = (self._sell("SOV_GSEC_3Y", "100"), self._buy("SOV_GSEC_3Y", "100"))
        dec = self.guard.verify_and_filter(
            0, acc, orders, self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 1)
        self.assertEqual(dec.approved_orders[0].side, OrderSide.SELL)
        self.assertTrue(any("INV-03" in v for v in dec.violations_prevented))

    def test_inv04_blocks_unsuitable_rating_and_restricted_issuer(self) -> None:
        acc = self._make_account(min_credit_rating=CreditRating.AAA, accredited=False)
        orders = (
            self._buy("AA_TATA_3Y", "500"),   # restricted issuer + below AAA
            self._buy("HY_BAJAJ_4Y", "500"),  # accredited-only + below AAA
        )
        dec = self.guard.verify_and_filter(
            0, acc, orders, self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertEqual(len(dec.rejected_orders), 2)
        self.assertTrue(all("INV-04" in v for v in dec.violations_prevented))

    def test_inv05_blocks_single_issuer_concentration(self) -> None:
        acc = self._make_account(max_single_issuer_pct=0.12, max_sector_pct=0.50)
        # 2,000 units @ 100 = 200,000 = 20% > 12%
        dec = self.guard.verify_and_filter(
            0, acc, (self._buy("AAA_HDFC_3Y", "2000"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-05" in v for v in dec.violations_prevented))

    def test_inv06_blocks_sector_concentration(self) -> None:
        acc = self._make_account(max_single_issuer_pct=0.20, max_sector_pct=0.22)
        # HDFC (14%) + ICICI (12%) both in FINANCIALS -> 26% > 22%
        orders = (self._buy("AAA_HDFC_3Y", "1400"), self._buy("AA_ICICI_5Y", "1200"))
        dec = self.guard.verify_and_filter(
            0, acc, orders, self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 1)
        self.assertTrue(any("INV-06" in v for v in dec.violations_prevented))

    def test_inv07_blocks_illiquidity_breach(self) -> None:
        acc = self._make_account(max_illiquid_pct=0.05)
        dec = self.guard.verify_and_filter(
            0, acc, (self._buy("INVIT_GRID", "1000"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-07" in v for v in dec.violations_prevented))

    def test_inv08_blocks_portfolio_duration_breach(self) -> None:
        acc = self._make_account(max_portfolio_duration=2.5, max_volatility_annual=0.20)
        # 5,000 units of 10Y G-Sec (duration 7.4) => portfolio duration 3.7 > 2.5
        dec = self.guard.verify_and_filter(
            0, acc, (self._buy("SOV_GSEC_10Y", "5000"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-08" in v for v in dec.violations_prevented))

    def test_inv09_blocks_ex_ante_volatility_breach(self) -> None:
        acc = self._make_account(
            max_volatility_annual=0.03,
            max_single_issuer_pct=0.50,
            max_sector_pct=0.50,
        )
        # 40% in MidCap Equity (vol ~25.5%) => portfolio vol ~10% > 3%
        dec = self.guard.verify_and_filter(
            0, acc, (self._buy("EQ_MIDCAP_ALPHA", "4000"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-09" in v for v in dec.violations_prevented))

    def test_inv10_blocks_liquidity_buffer_breach(self) -> None:
        acc = self._make_account(
            min_cash_buffer_pct=0.20,
            max_single_issuer_pct=0.90,
            max_sector_pct=0.90,
            max_portfolio_duration=10.0,
        )
        # Try putting 85% into 3Y GSec -> liquid buffer drops to 15% < 20%
        dec = self.guard.verify_and_filter(
            0, acc, (self._buy("SOV_GSEC_3Y", "8500"),), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertEqual(len(dec.approved_orders), 0)
        self.assertTrue(any("INV-10" in v for v in dec.violations_prevented))

    def test_execution_cannot_bypass_or_tamper_certificate(self) -> None:
        acc = self._make_account()
        order = self._buy("SOV_GSEC_3Y", "100")
        dec = self.guard.verify_and_filter(
            0, acc, (order,), self.universe, INITIAL_PRICES, self.cov
        )
        self.assertIsNotNone(dec.certificate)

        # 1. Missing certificate
        with self.assertRaises(ComplianceViolationError):
            self.exec_agent.execute_orders(
                "B-NO-CERT", 0, acc, (order,), None, self.universe, INITIAL_PRICES
            )

        # 2. Tampered order payload with original certificate
        tampered = self._buy("SOV_GSEC_3Y", "9999")
        with self.assertRaises(ComplianceViolationError):
            self.exec_agent.execute_orders(
                "B-TAMPER", 0, acc, (tampered,), dec.certificate, self.universe, INITIAL_PRICES
            )

        # 3. Wrong day replay
        with self.assertRaises(ComplianceViolationError):
            self.exec_agent.execute_orders(
                "B-REPLAY", 1, acc, (order,), dec.certificate, self.universe, INITIAL_PRICES
            )


if __name__ == "__main__":
    unittest.main()
