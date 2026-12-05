"""Adversarial stress tests: rating downgrades, liquidity shocks, and out-of-sample accounts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from yubi_pms.orchestrator import PortfolioOrchestrator
from yubi_pms.universe import load_accounts_from_json


class TestAdversarialStress(unittest.TestCase):
    def test_credit_crash_and_downgrades_zero_breaches(self) -> None:
        orch = PortfolioOrchestrator()
        summary = orch.run_simulation(num_days=504, seed=2026, scenario="credit_crash")
        self.assertEqual(summary.active_compliance_breaches, 0)
        self.assertEqual(summary.unsuitable_trades_executed, 0)
        self.assertEqual(summary.total_account_days_audited, 25_200)
        # Verify rating downgrade audit event was logged and handled
        event_types = {e["event_type"] for e in summary.audit_log}
        self.assertIn("RATING_DOWNGRADE", event_types)

    def test_liquidity_crunch_heavy_redemptions_never_overdraft_cash(self) -> None:
        orch = PortfolioOrchestrator()
        summary = orch.run_simulation(num_days=504, seed=2026, scenario="liquidity_crunch")
        self.assertEqual(summary.active_compliance_breaches, 0)
        self.assertEqual(summary.unsuitable_trades_executed, 0)
        self.assertLess(summary.total_net_flows, 0.0, "Liquidity crunch should simulate net outflows")
        for acc in summary.account_summaries:
            self.assertGreaterEqual(acc["cash_pct"], 0.0)
            self.assertGreater(acc["final_aum"], 0.0)

    def test_rate_shock_duration_and_suitability_invariant(self) -> None:
        orch = PortfolioOrchestrator()
        summary = orch.run_simulation(num_days=504, seed=2026, scenario="rate_shock")
        self.assertEqual(summary.active_compliance_breaches, 0)
        self.assertEqual(summary.unsuitable_trades_executed, 0)

    def test_out_of_sample_custom_json_accounts(self) -> None:
        payload = [
            {
                "account_id": "OOS-01",
                "client_name": "Sovereign Endowment Out-of-Sample",
                "initial_aum": 12500000,
                "mandate": {
                    "risk_profile": "MODERATELY_CONSERVATIVE",
                    "investor_segment": "ENDOWMENT_INCOME",
                    "max_volatility_annual": 0.055,
                    "max_drawdown_limit": 0.08,
                    "min_cash_buffer_pct": 0.08,
                    "max_single_issuer_pct": 0.14,
                    "max_sector_pct": 0.30,
                    "max_illiquid_pct": 0.0,
                    "max_portfolio_duration": 3.5,
                    "min_credit_rating": "AAA",
                    "allowed_asset_classes": [
                        "LIQUID_FUND",
                        "SOVEREIGN_BOND",
                        "AAA_CORP_BOND",
                        "GOLD_ETF",
                    ],
                    "restricted_issuers": ["NTPC"],
                    "esg_only": True,
                    "accredited": False,
                },
            },
            {
                "account_id": "OOS-02",
                "client_name": "Aggressive Family Office Out-of-Sample",
                "initial_aum": 25000000,
                "mandate": {
                    "risk_profile": "AGGRESSIVE",
                    "investor_segment": "HNI_GROWTH",
                    "max_volatility_annual": 0.16,
                    "max_drawdown_limit": 0.22,
                    "min_cash_buffer_pct": 0.03,
                    "max_single_issuer_pct": 0.18,
                    "max_sector_pct": 0.40,
                    "max_illiquid_pct": 0.15,
                    "max_portfolio_duration": 6.5,
                    "min_credit_rating": "BBB",
                    "allowed_asset_classes": [
                        "LIQUID_FUND",
                        "SOVEREIGN_BOND",
                        "AAA_CORP_BOND",
                        "AA_CORP_BOND",
                        "HIGH_YIELD_BOND",
                        "LARGE_CAP_EQUITY",
                        "MID_CAP_EQUITY",
                        "INVIT_REIT",
                        "GOLD_ETF",
                    ],
                    "restricted_issuers": [],
                    "esg_only": False,
                    "accredited": True,
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "oos_accounts.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            accounts = load_accounts_from_json(path)

        orch = PortfolioOrchestrator(accounts=accounts)
        summary = orch.run_simulation(num_days=252, seed=777, scenario="baseline")
        self.assertEqual(summary.num_accounts, 2)
        self.assertEqual(summary.active_compliance_breaches, 0)
        self.assertEqual(summary.unsuitable_trades_executed, 0)
        # OOS-01 restricted NTPC and non-ESG REC; confirm zero exposure
        oos1 = summary.account_summaries[0]
        self.assertNotIn("AAA_NTPC_5Y", oos1["weights"])
        self.assertNotIn("AAA_REC_7Y", oos1["weights"])


if __name__ == "__main__":
    unittest.main()
