"""One-command CLI entrypoint for the Yubi Autonomous Portfolio Management System."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List

from yubi_pms.dashboard import serve_dashboard
from yubi_pms.orchestrator import PortfolioOrchestrator, SimulationSummary
from yubi_pms.simulator import ScenarioName
from yubi_pms.universe import load_accounts_from_json


def _print_summary(summary: SimulationSummary) -> None:
    print("=" * 78)
    print(f"YUBI WEALTH — AUTONOMOUS MULTI-AGENT PMS [{summary.scenario.upper()}]")
    print("=" * 78)
    print(f"Accounts Managed           : {summary.num_accounts}")
    print(f"Simulation Horizon         : {summary.num_days} trading days ({summary.num_days / 252.0:.2f} years)")
    print(f"Account-Days Audited       : {summary.total_account_days_audited:,}")
    print(f"Active Compliance Breaches : {summary.active_compliance_breaches}")
    print(f"Unsuitable Trades Executed : {summary.unsuitable_trades_executed}")
    print(f"Violations Pre-Blocked     : {summary.total_violations_prevented}")
    print(f"Orders Proposed / Executed : {summary.total_orders_proposed} / {summary.total_orders_executed}")
    print(f"Total Initial AUM          : {summary.total_initial_aum:,.2f}")
    print(f"Total Final AUM            : {summary.total_final_aum:,.2f} (Net Flows: {summary.total_net_flows:+,.2f})")
    print(f"Aggregate TWR / Mean CAGR  : {summary.aggregate_twr_pct:.2f}% / {summary.mean_cagr_pct:.2f}%")
    print(f"Mean Sharpe / Worst Max DD : {summary.mean_sharpe:.2f} / {summary.worst_max_drawdown_pct:.2f}%")
    print(
        f"Runtime / Latency          : {summary.elapsed_seconds:.3f}s "
        f"(avg step {summary.avg_step_latency_ms:.3f} ms, p95 rebal {summary.p95_rebalance_latency_ms:.3f} ms)"
    )
    print("=" * 78)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Yubi Autonomous Multi-Agent Portfolio Management System")
    sub = parser.add_subparsers(dest="command")

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--accounts", type=int, default=50, help="Number of client accounts (default: 50)")
        p.add_argument("--days", type=int, default=504, help="Trading days to simulate (default: 504)")
        p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
        p.add_argument(
            "--scenario",
            choices=["baseline", "credit_crash", "rate_shock", "liquidity_crunch"],
            default="baseline",
            help="Market & lifecycle scenario",
        )
        p.add_argument("--accounts-json", type=str, default=None, help="Optional custom JSON accounts file")
        p.add_argument("--export-json", type=str, default=None, help="Write simulation summary JSON to path")

    p_run = sub.add_parser("run", help="Run full 50-account 2-year simulation end-to-end")
    _add_common(p_run)
    p_run.add_argument("--serve", action="store_true", help="Launch web dashboard after simulation")
    p_run.add_argument("--port", type=int, default=8080, help="Dashboard HTTP port")

    p_stress = sub.add_parser("stress", help="Run baseline + all 3 adversarial stress scenarios")
    p_stress.add_argument("--days", type=int, default=504)
    p_stress.add_argument("--seed", type=int, default=2026)

    p_serve = sub.add_parser("serve", help="Run simulation and launch interactive web dashboard")
    _add_common(p_serve)
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "stress":
        scenarios: List[ScenarioName] = ["baseline", "credit_crash", "rate_shock", "liquidity_crunch"]
        all_ok = True
        for sc in scenarios:
            orch = PortfolioOrchestrator()
            summary = orch.run_simulation(num_days=args.days, seed=args.seed, scenario=sc)
            _print_summary(summary)
            if summary.active_compliance_breaches > 0 or summary.unsuitable_trades_executed > 0:
                all_ok = False
        return 0 if all_ok else 1

    custom_accounts = load_accounts_from_json(args.accounts_json) if getattr(args, "accounts_json", None) else None
    if custom_accounts is not None:
        orch = PortfolioOrchestrator(accounts=custom_accounts)
    else:
        from yubi_pms.universe import generate_client_accounts

        orch = PortfolioOrchestrator(accounts=generate_client_accounts(count=args.accounts, seed=42))

    summary = orch.run_simulation(
        num_days=args.days,
        seed=args.seed,
        scenario=args.scenario,
    )
    _print_summary(summary)

    if getattr(args, "export_json", None):
        out_path = Path(args.export_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        print(f"Exported report -> {out_path}")

    if summary.active_compliance_breaches > 0 or summary.unsuitable_trades_executed > 0:
        return 1

    if cmd == "serve" or getattr(args, "serve", False):
        serve_dashboard(
            summary,
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8080),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
