"""Lightweight local web dashboard served over Python stdlib HTTP server."""

from __future__ import annotations

import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from yubi_pms.orchestrator import PortfolioOrchestrator, SimulationSummary
from yubi_pms.simulator import ScenarioName

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Yubi Wealth — Autonomous Portfolio Management System</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #1a2234;
    --border: #263248;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    padding: 16px 24px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  .brand { font-size: 1.15rem; font-weight: 700; letter-spacing: 0.02em; }
  .brand span { color: var(--accent); }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  select, input, button {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 12px; font-size: 0.875rem;
  }
  button {
    background: linear-gradient(135deg, #0284c7, #2563eb); border: none;
    font-weight: 600; cursor: pointer;
  }
  button:disabled { opacity: 0.55; cursor: wait; }
  main { padding: 20px 24px; max-width: 1440px; margin: 0 auto; display: grid; gap: 18px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .kpi .label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; }
  .kpi .sub { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
  .ok { color: var(--green); }
  .warn { color: var(--amber); }
  .bad { color: var(--red); }
  .grid-2 { display: grid; grid-template-columns: 1.6fr 1fr; gap: 18px; }
  @media (max-width: 1020px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }
  .card h2 { margin: 0 0 12px; font-size: 0.95rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .pipeline {
    display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 0.8rem;
  }
  .node {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px;
  }
  .node strong { display: block; color: var(--accent); }
  .arrow { color: var(--muted); font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; }
  tr:hover { background: var(--panel-alt); cursor: pointer; }
  .scroll-box { max-height: 360px; overflow-y: auto; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
    background: rgba(56, 189, 248, 0.14); color: var(--accent);
  }
  .badge-green { background: rgba(16, 185, 129, 0.16); color: var(--green); }
  .badge-amber { background: rgba(245, 158, 11, 0.16); color: var(--amber); }
  .bar-row { margin-bottom: 10px; font-size: 0.8rem; }
  .bar-bg { background: var(--panel-alt); height: 8px; border-radius: 99px; overflow: hidden; margin-top: 4px; }
  .bar-fill { height: 100%; background: var(--accent); }
  svg { width: 100%; height: 210px; display: block; }
  .pill-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
</style>
</head>
<body>
<header>
  <div class="brand">YUBI WEALTH <span>// Autonomous Multi-Agent PMS</span></div>
  <div class="controls">
    <label for="scenarioSelect" style="font-size:0.82rem;color:var(--muted);">Scenario:</label>
    <select id="scenarioSelect">
      <option value="baseline">Baseline 2-Year Markov Regimes</option>
      <option value="credit_crash">Adversarial: Credit Crash + Downgrades</option>
      <option value="rate_shock">Adversarial: Rate Shock (+300 bps)</option>
      <option value="liquidity_crunch">Adversarial: Liquidity Crunch + Redemptions</option>
    </select>
    <button id="runBtn" onclick="runScenario()">Run 50-Account Simulation</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>Closed-Loop Multi-Agent Execution Pipeline</h2>
    <div class="pipeline">
      <div class="node"><strong>1. MarketRegimeAgent</strong>EWMA + Shrunk Cov</div>
      <span class="arrow">&rarr;</span>
      <div class="node"><strong>2. SuitabilityAgent</strong>IPS + CPPI Drawdown</div>
      <span class="arrow">&rarr;</span>
      <div class="node"><strong>3. AllocationAgent</strong>Convex QP (SLSQP)</div>
      <span class="arrow">&rarr;</span>
      <div class="node"><strong>4. ComplianceGuardAgent</strong>10 Hard Invariants + HMAC</div>
      <span class="arrow">&rarr;</span>
      <div class="node"><strong>5. ExecutionAgent</strong>Idempotent Settlement</div>
    </div>
  </section>

  <section class="kpi-grid" id="kpiGrid"></section>

  <section class="grid-2">
    <div class="card">
      <h2>Aggregate AUM Trajectory (504 Trading Days) &amp; Stress Regime</h2>
      <svg id="aumChart" viewBox="0 0 720 210" preserveAspectRatio="none"></svg>
      <div class="pill-list" id="regimePills"></div>
    </div>
    <div class="card">
      <h2 id="detailTitle">Account Inspector (Click any row below)</h2>
      <div id="accountDetail" style="font-size:0.85rem;color:var(--muted);">Select an account from the table to inspect holdings, equity curve, and IPS limits.</div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;">
        <h2 style="margin:0;">50 Client Accounts Ledger</h2>
        <input id="filterInput" type="text" placeholder="Filter by ID, segment, or risk..." oninput="renderAccounts()" />
      </div>
      <div class="scroll-box">
        <table>
          <thead>
            <tr>
              <th>ID</th><th>Segment</th><th>Risk</th><th>Final AUM</th><th>TWR %</th><th>Sharpe</th><th>Max DD / Cap</th><th>Vol / Cap</th>
            </tr>
          </thead>
          <tbody id="accountsBody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>Immutable Compliance &amp; Lifecycle Audit Log (Latest Events)</h2>
      <div class="scroll-box" id="auditBox" style="font-size:0.78rem;"></div>
    </div>
  </section>
</main>

<script>
let STATE = null;

function fmtMoney(v) {
  if (Math.abs(v) >= 1e7) return "Rs " + (v / 1e7).toFixed(2) + " Cr";
  if (Math.abs(v) >= 1e5) return "Rs " + (v / 1e5).toFixed(2) + " L";
  return "Rs " + v.toLocaleString("en-IN", {maximumFractionDigits: 0});
}

async function fetchState() {
  const res = await fetch("/api/summary");
  STATE = await res.json();
  renderAll();
}

async function runScenario() {
  const btn = document.getElementById("runBtn");
  const scenario = document.getElementById("scenarioSelect").value;
  btn.disabled = true;
  btn.textContent = "Running 504 days...";
  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scenario})
    });
    STATE = await res.json();
    renderAll();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 50-Account Simulation";
  }
}

function renderAll() {
  if (!STATE) return;
  document.getElementById("scenarioSelect").value = STATE.scenario;
  renderKpis();
  renderTimeline();
  renderAccounts();
  renderAudit();
  if (STATE.account_summaries.length > 0) {
    inspectAccount(STATE.account_summaries[0].account_id);
  }
}

function renderKpis() {
  const breachCls = STATE.active_compliance_breaches === 0 && STATE.unsuitable_trades_executed === 0 ? "ok" : "bad";
  const cards = [
    {label: "Compliance Breaches", val: STATE.active_compliance_breaches, sub: `${STATE.total_account_days_audited.toLocaleString()} account-days audited`, cls: breachCls},
    {label: "Unsuitable Trades", val: STATE.unsuitable_trades_executed, sub: `${STATE.total_violations_prevented} violations pre-blocked`, cls: breachCls},
    {label: "Aggregate AUM", val: fmtMoney(STATE.total_final_aum), sub: `Init ${fmtMoney(STATE.total_initial_aum)} | TWR ${STATE.aggregate_twr_pct}%`, cls: ""},
    {label: "Mean CAGR / Sharpe", val: `${STATE.mean_cagr_pct}% / ${STATE.mean_sharpe}`, sub: `Worst Max DD: ${STATE.worst_max_drawdown_pct}%`, cls: "ok"},
    {label: "Orders Executed", val: STATE.total_orders_executed, sub: `of ${STATE.total_orders_proposed} proposed`, cls: ""},
    {label: "Runtime Speed", val: `${STATE.elapsed_seconds}s`, sub: `p95 rebal ${STATE.p95_rebalance_latency_ms} ms`, cls: ""},
  ];
  document.getElementById("kpiGrid").innerHTML = cards.map(c => `
    <div class="kpi">
      <div class="label">${c.label}</div>
      <div class="val ${c.cls}">${c.val}</div>
      <div class="sub">${c.sub}</div>
    </div>
  `).join("");
}

function renderTimeline() {
  const tl = STATE.timeline;
  const svg = document.getElementById("aumChart");
  if (!tl.length) return;
  const vals = tl.map(t => t.total_aum);
  const minV = Math.min(...vals) * 0.985;
  const maxV = Math.max(...vals) * 1.015;
  const w = 720, h = 210, pad = 12;
  const pts = tl.map((t, i) => {
    const x = pad + (i / (tl.length - 1)) * (w - 2 * pad);
    const y = h - pad - ((t.total_aum - minV) / Math.max(1, maxV - minV)) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

  svg.innerHTML = `
    <defs>
      <linearGradient id="grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.35"/>
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0"/>
      </linearGradient>
    </defs>
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${pts}" />
  `;
  const pills = Object.entries(STATE.regime_counts)
    .filter(([, count]) => count > 0)
    .map(([name, count]) => `<span class="badge">${name}: ${count}d</span>`)
    .join("");
  document.getElementById("regimePills").innerHTML = pills;
}

function renderAccounts() {
  const q = (document.getElementById("filterInput").value || "").toLowerCase();
  const rows = STATE.account_summaries.filter(a =>
    a.account_id.toLowerCase().includes(q) ||
    a.segment.toLowerCase().includes(q) ||
    a.risk_profile.toLowerCase().includes(q)
  );
  document.getElementById("accountsBody").innerHTML = rows.map(a => `
    <tr onclick="inspectAccount('${a.account_id}')">
      <td><strong>${a.account_id}</strong></td>
      <td>${a.segment}</td>
      <td><span class="badge">${a.risk_profile}</span></td>
      <td>${fmtMoney(a.final_aum)}</td>
      <td class="${a.twr_pct >= 0 ? 'ok' : 'bad'}">${a.twr_pct}%</td>
      <td>${a.sharpe}</td>
      <td>${a.max_drawdown_pct}% / ${a.max_dd_limit_pct}%</td>
      <td>${a.realized_vol_pct}% / ${a.max_vol_limit_pct}%</td>
    </tr>
  `).join("");
}

function inspectAccount(aid) {
  const a = STATE.account_summaries.find(x => x.account_id === aid);
  if (!a) return;
  document.getElementById("detailTitle").textContent = `${a.account_id} — ${a.risk_profile}`;
  const ddRatio = Math.min(100, (a.max_drawdown_pct / Math.max(0.1, a.max_dd_limit_pct)) * 100);
  const volRatio = Math.min(100, (a.realized_vol_pct / Math.max(0.1, a.max_vol_limit_pct)) * 100);
  const holdingsHtml = Object.entries(a.weights)
    .sort((x, y) => y[1] - x[1])
    .map(([k, v]) => `<span class="badge badge-green">${k}: ${v}%</span>`)
    .join("");
  document.getElementById("accountDetail").innerHTML = `
    <div style="margin-bottom:10px;color:var(--text);">
      <strong>${a.client_name}</strong><br/>
      Initial: ${fmtMoney(a.initial_aum)} &rarr; Final: ${fmtMoney(a.final_aum)} | TWR: <strong>${a.twr_pct}%</strong> | Cash: <strong>${a.cash_pct}%</strong>
    </div>
    <div class="bar-row">
      Realized Vol (${a.realized_vol_pct}% vs IPS Cap ${a.max_vol_limit_pct}%)
      <div class="bar-bg"><div class="bar-fill" style="width:${volRatio.toFixed(1)}%"></div></div>
    </div>
    <div class="bar-row">
      Max Drawdown (${a.max_drawdown_pct}% vs IPS Cap ${a.max_dd_limit_pct}%)
      <div class="bar-bg"><div class="bar-fill" style="width:${ddRatio.toFixed(1)}%;background:var(--green)"></div></div>
    </div>
    <div style="margin-top:8px;"><strong>Portfolio Holdings:</strong></div>
    <div class="pill-list">${holdingsHtml}<span class="badge badge-amber">CASH: ${a.cash_pct}%</span></div>
  `;
}

function renderAudit() {
  const box = document.getElementById("auditBox");
  const items = [...STATE.audit_log].reverse();
  box.innerHTML = items.map(r => `
    <div style="padding:6px 0;border-bottom:1px solid var(--border);">
      <span class="badge">${r.agent}</span>
      <strong>D${r.day} [${r.account_id}]</strong>
      <span style="color:var(--muted);">${r.event_type}</span>: ${r.detail}
    </div>
  `).join("");
}

fetchState();
</script>
</body>
</html>
"""


class DashboardApp:
    """Pure HTTP request router for the PMS dashboard (testable without sockets)."""

    def __init__(self, initial_summary: SimulationSummary) -> None:
        self.state: Dict[str, Any] = {"summary": asdict(initial_summary)}

    def handle_get(self, path: str) -> tuple[int, str, bytes]:
        if path in ("/", "/index.html"):
            return HTTPStatus.OK, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8")
        if path == "/api/summary":
            return (
                HTTPStatus.OK,
                "application/json; charset=utf-8",
                json.dumps(self.state["summary"]).encode("utf-8"),
            )
        if path == "/health":
            return (
                HTTPStatus.OK,
                "application/json; charset=utf-8",
                json.dumps({"status": "ok"}).encode("utf-8"),
            )
        return (
            HTTPStatus.NOT_FOUND,
            "application/json; charset=utf-8",
            json.dumps({"error": "not found"}).encode("utf-8"),
        )

    def handle_post(self, path: str, raw_body: bytes) -> tuple[int, str, bytes]:
        if path != "/api/simulate":
            return (
                HTTPStatus.NOT_FOUND,
                "application/json; charset=utf-8",
                json.dumps({"error": "not found"}).encode("utf-8"),
            )
        req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        scenario: ScenarioName = req.get("scenario", "baseline")
        if scenario not in ("baseline", "credit_crash", "rate_shock", "liquidity_crunch"):
            return (
                HTTPStatus.BAD_REQUEST,
                "application/json; charset=utf-8",
                json.dumps({"error": "invalid scenario"}).encode("utf-8"),
            )
        orch = PortfolioOrchestrator()
        summary = orch.run_simulation(num_days=504, seed=2026, scenario=scenario)
        self.state["summary"] = asdict(summary)
        return (
            HTTPStatus.OK,
            "application/json; charset=utf-8",
            json.dumps(self.state["summary"]).encode("utf-8"),
        )


def create_dashboard_server(
    initial_summary: SimulationSummary,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create the ThreadingHTTPServer serving the interactive PMS dashboard."""
    app = DashboardApp(initial_summary)

    class Handler(BaseHTTPRequestHandler):
        def _write(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            status, ctype, body = app.handle_get(self.path)
            self._write(status, ctype, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            status, ctype, body = app.handle_post(self.path, raw)
            self._write(status, ctype, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)


def serve_dashboard(
    initial_summary: SimulationSummary,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Start blocking HTTP server serving the interactive PMS dashboard."""
    server = create_dashboard_server(initial_summary, host=host, port=port)
    print(f"Yubi PMS Dashboard listening at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
