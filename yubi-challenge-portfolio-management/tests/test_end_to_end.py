"""End-to-end 50-account, 504-day determinism, runtime SLA, dashboard, and CLI verification."""

from __future__ import annotations

import json
import unittest

from yubi_pms.cli import main as cli_main
from yubi_pms.dashboard import DashboardApp
from yubi_pms.orchestrator import PortfolioOrchestrator


class TestEndToEnd(unittest.TestCase):
    def test_50_accounts_two_years_deterministic_and_zero_breaches(self) -> None:
        orch1 = PortfolioOrchestrator()
        s1 = orch1.run_simulation(num_days=504, seed=2026, scenario="baseline")

        self.assertEqual(s1.num_accounts, 50)
        self.assertEqual(s1.num_days, 504)
        self.assertEqual(s1.total_account_days_audited, 25_200)
        self.assertEqual(s1.active_compliance_breaches, 0)
        self.assertEqual(s1.unsuitable_trades_executed, 0)
        self.assertLess(s1.elapsed_seconds, 45.0, "Must finish well within 3-minute SLA")

        # Verify strict determinism under identical seed
        orch2 = PortfolioOrchestrator()
        s2 = orch2.run_simulation(num_days=504, seed=2026, scenario="baseline")
        self.assertEqual(s1.total_final_aum, s2.total_final_aum)
        self.assertEqual(s1.total_orders_executed, s2.total_orders_executed)
        self.assertEqual(s1.aggregate_twr_pct, s2.aggregate_twr_pct)

    def test_cli_one_command_run_returns_zero(self) -> None:
        rc = cli_main(["run", "--days", "60", "--accounts", "10", "--seed", "123"])
        self.assertEqual(rc, 0)

    def test_dashboard_router_endpoints(self) -> None:
        orch = PortfolioOrchestrator()
        summary = orch.run_simulation(num_days=30, seed=11, scenario="baseline")
        app = DashboardApp(summary)

        status, _, html = app.handle_get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"YUBI WEALTH", html)

        status, _, health = app.handle_get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(health.decode("utf-8"))["status"], "ok")

        status, _, body = app.handle_get("/api/summary")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["num_accounts"], 50)
        self.assertEqual(data["active_compliance_breaches"], 0)

        status, _, bad = app.handle_post("/api/simulate", b'{"scenario":"invalid"}')
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(bad.decode("utf-8")))


if __name__ == "__main__":
    unittest.main()
