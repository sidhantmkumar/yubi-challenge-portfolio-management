# Yubi Wealth — Autonomous Portfolio Management System (Problem 5)

A deterministic, closed-loop **multi-agent portfolio management system** engineered to continuously manage **50 heterogeneous client accounts** over a **2-year (504 trading-day) horizon** with **zero compliance breaches** and **zero unsuitable trades**.

---

## Architecture Overview

```
MarketSnapshot (Day t)
   │
   ▼
1. MarketRegimeAgent ──► Online EWMA moments + diagonal shrinkage + observable regime detector
   │
   ▼
2. SuitabilityAgent ───► Per-client IPS eligibility mask, CPPI drawdown throttle, forced unwinds
   │
   ▼
3. AllocationAgent ────► Vectorized SLSQP convex QP (analytical Jacobians) + sell-first order sizer
   │
   ▼
4. ComplianceGuardAgent ► Deterministic 10-invariant verifier + HMAC-SHA256 ComplianceCertificate
   │
   ▼
5. ExecutionAgent ─────► Certificate-gated, idempotent settlement with Decimal cash conservation
```

### Repository Structure

```
yubi-challenge-portfolio-management/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/
│   └── yubi_pms/
│       ├── __init__.py
│       ├── models.py          # Immutable dataclasses, Decimal money, IPS, Orders, Certificates
│       ├── universe.py        # 16-instrument multi-asset universe & 50-account IPS generator
│       ├── simulator.py       # 504-day Student-t Markov regime & lifecycle shock simulator
│       ├── orchestrator.py    # Closed-loop 5-agent orchestrator & end-of-day audit engine
│       ├── dashboard.py       # Self-contained HTTP server & interactive web UI
│       ├── cli.py             # One-command CLI (`run`, `stress`, `serve`)
│       └── agents/
│           ├── market_regime.py
│           ├── suitability.py
│           ├── allocation.py
│           ├── compliance.py
│           └── execution.py
└── tests/
    ├── test_unit_agents.py
    ├── test_compliance_invariants.py
    ├── test_adversarial_stress.py
    └── test_end_to_end.py
```

---

## One-Command Execution Routine

Run the full 50-account, 504-day simulation end-to-end (completes in ~8 seconds):

### Local Python (Windows PowerShell)
```powershell
$env:PYTHONPATH="src"; python -m yubi_pms.cli run
```

### Local Python (Linux/macOS / Makefile)
```bash
make run
```

### Docker (Fully Pinned Container)
```bash
docker build -t yubi-pms . && docker run --rm yubi-pms
```

### Additional Commands
- **Run all 4 stress scenarios** (`baseline`, `credit_crash`, `rate_shock`, `liquidity_crunch`):
  ```powershell
  $env:PYTHONPATH="src"; python -m yubi_pms.cli stress
  ```
- **Launch interactive web dashboard** at `http://127.0.0.1:8080`:
  ```powershell
  $env:PYTHONPATH="src"; python -m yubi_pms.cli serve --port 8080
  ```
- **Run automated unit, invariant, and adversarial test suite**:
  ```powershell
  $env:PYTHONPATH="src"; python -m unittest discover -s tests -v
  ```
- **Evaluate out-of-sample client accounts from JSON**:
  ```powershell
  $env:PYTHONPATH="src"; python -m yubi_pms.cli run --accounts-json path/to/accounts.json
  ```
