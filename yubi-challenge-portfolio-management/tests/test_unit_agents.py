"""Unit tests for MarketRegimeAgent, SuitabilityAgent, AllocationAgent, and ExecutionAgent."""

from __future__ import annotations

import unittest
from decimal import Decimal

import numpy as np

from yubi_pms.agents import (
    AllocationAgent,
    ComplianceGuardAgent,
    ComplianceViolationError,
    ExecutionAgent,
    MarketRegimeAgent,
    SuitabilityAgent,
)
from yubi_pms.agents.suitability import is_asset_suitable
from yubi_pms.models import (
    AssetClass,
    CreditRating,
    MarketRegime,
    MarketSnapshot,
    OrderSide,
    ProposedOrder,
    RiskProfile,
    ZERO,
)
from yubi_pms.universe import INITIAL_PRICES, build_default_universe, generate_client_accounts


class TestUnitAgents(unittest.TestCase):
    def setUp(self) -> None:
        self.universe = build_default_universe()
        self.accounts = generate_client_accounts(count=12, seed=7)

    def test_market_regime_covariance_is_spd_and_detects_stress(self) -> None:
        agent = MarketRegimeAgent(self.universe)
        prices = dict(INITIAL_PRICES)
        # Feed 25 crisis-like shocks
        for d in range(25):
            rets = {
                a.asset_id: (-0.025 if a.equity_beta > 0.5 else 0.0002)
                for a in self.universe
            }
            for k, r in rets.items():
                prices[k] *= 1.0 + r
            snap = MarketSnapshot(
                day=d,
                regime=MarketRegime.NORMAL,  # deliberately mask true label to prove no leakage
                prices=dict(prices),
                returns=rets,
                policy_rate=0.065,
                credit_spread_bps=310.0,
                liquidity_multiplier=3.1,
            )
            est = agent.observe(snap)

        eigvals = np.linalg.eigvalsh(est.cov_matrix_annual)
        self.assertTrue(np.all(eigvals > 0.0), "Covariance matrix must be strictly SPD")
        self.assertIn(
            est.detected_regime,
            (MarketRegime.RISK_OFF_CRISIS, MarketRegime.LIQUIDITY_CRUNCH),
        )
        self.assertGreater(est.stress_score, 0.5)

    def test_suitability_gates_and_rated_vs_unrated_assets(self) -> None:
        # Balanced retail account: allows LARGE_CAP_EQUITY (CreditRating.NR) and AA+ bonds,
        # but blocks accredited-only HY_BAJAJ_4Y and non-ESG if esg_only=True.
        bal = next(a for a in self.accounts if a.mandate.risk_profile == RiskProfile.BALANCED)
        bal.mandate.accredited = False
        bal.mandate.esg_only = True
        asset_map = {a.asset_id: a for a in self.universe}

        ok_eq, _ = is_asset_suitable(asset_map["EQ_NIFTY_CORE"], bal)
        self.assertTrue(ok_eq, "Unrated equity ETF should pass debt credit rating floor")

        ok_hy, _ = is_asset_suitable(asset_map["HY_BAJAJ_4Y"], bal)
        self.assertFalse(ok_hy, "Accredited/HY asset must be blocked for non-accredited balanced client")

        ok_non_esg, _ = is_asset_suitable(asset_map["AAA_REC_7Y"], bal)
        self.assertFalse(ok_non_esg, "Non-ESG bond must be blocked when esg_only=True")

    def test_cppi_drawdown_throttle_tightens_vol_budget(self) -> None:
        regime_agent = MarketRegimeAgent(self.universe)
        snap = MarketSnapshot(
            day=0,
            regime=MarketRegime.NORMAL,
            prices=dict(INITIAL_PRICES),
            returns={a.asset_id: 0.0 for a in self.universe},
            policy_rate=0.065,
            credit_spread_bps=110.0,
            liquidity_multiplier=1.0,
        )
        est = regime_agent.observe(snap)
        acc = self.accounts[0]
        suit = SuitabilityAgent()

        env_healthy = suit.evaluate(0, acc, self.universe, INITIAL_PRICES, est)
        # Simulate 90% of max drawdown consumed
        acc.high_water_mark = Decimal(str(float(acc.cash) / (1.0 - acc.mandate.max_drawdown_limit * 0.90)))
        env_stressed = suit.evaluate(1, acc, self.universe, INITIAL_PRICES, est)

        self.assertLess(env_stressed.effective_vol_budget, env_healthy.effective_vol_budget)
        self.assertGreater(env_stressed.effective_cash_floor, env_healthy.effective_cash_floor)

    def test_allocation_and_idempotent_execution(self) -> None:
        regime_agent = MarketRegimeAgent(self.universe)
        snap = MarketSnapshot(
            day=0,
            regime=MarketRegime.NORMAL,
            prices=dict(INITIAL_PRICES),
            returns={a.asset_id: 0.0 for a in self.universe},
            policy_rate=0.065,
            credit_spread_bps=110.0,
            liquidity_multiplier=1.0,
        )
        est = regime_agent.observe(snap)
        acc = self.accounts[0]

        suit = SuitabilityAgent()
        alloc = AllocationAgent()
        guard = ComplianceGuardAgent()
        exec_agent = ExecutionAgent(guard)

        env = suit.evaluate(0, acc, self.universe, INITIAL_PRICES, est)
        w = alloc.compute_target_weights(acc, self.universe, INITIAL_PRICES, est, env)
        self.assertAlmostEqual(float(np.sum(w)), min(1.0, float(np.sum(w))), places=4)
        self.assertLessEqual(float(np.sum(w)), 1.0001)

        orders = alloc.generate_orders(0, acc, self.universe, INITIAL_PRICES, w, env)
        decision = guard.verify_and_filter(
            0, acc, orders, self.universe, INITIAL_PRICES, est.cov_matrix_annual
        )
        self.assertIsNotNone(decision.certificate)

        receipt = exec_agent.execute_orders(
            "BATCH-UNIT-0",
            0,
            acc,
            decision.approved_orders,
            decision.certificate,
            self.universe,
            INITIAL_PRICES,
        )
        self.assertGreaterEqual(acc.cash, ZERO)
        self.assertGreater(len(receipt.executed_orders), 0)

        # Duplicate batch_id must be rejected (zero double-fills)
        with self.assertRaises(ComplianceViolationError):
            exec_agent.execute_orders(
                "BATCH-UNIT-0",
                0,
                acc,
                decision.approved_orders,
                decision.certificate,
                self.universe,
                INITIAL_PRICES,
            )


if __name__ == "__main__":
    unittest.main()
