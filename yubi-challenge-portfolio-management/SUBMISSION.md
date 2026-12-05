**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Sidhant Kumar 
**Institution & Roll Identifier:** VIT Bhopal University- 23BAI10858 
**GitHub Repository Link:** https://github.com/sidhantmkumar/yubi-challenge-portfolio-management 
**Target Commit Hash:** [Exact 7-to-40 character SHA]

## 1. Problem Definition
Continuous asset management across 50 distinct client accounts over a two-year (504 trading-day) horizon requires adapting portfolios to changing macro regimes while strictly respecting heterogeneous Investment Policy Statements (IPS). Clients differ in risk tier, credit floor, issuer/sector caps, illiquidity limits, duration ceilings, ESG/accreditation rules, and mid-horizon cash flows or mandate downgrades. Any unsuitable buy, cash overdraft, or concentration breach violates fiduciary compliance.

## 2. Solution Approach with Use Case
A single command (`python -m yubi_pms.cli run` or `serve`) runs a daily closed-loop five-agent pipeline across all 50 accounts:
1. **MarketRegimeAgent:** Updates covariance and infers macro regimes from observable returns, policy rates, and spreads.
2. **SuitabilityAgent:** Builds per-account investable masks, throttles risk via CPPI drawdown scaling, and flags downgraded holdings for unwind.
3. **AllocationAgent:** Solves drift- and cost-aware convex optimization inside the feasible IPS polytope.
4. **ComplianceGuardAgent:** Audits every proposed order against 10 hard invariants and signs valid batches via HMAC-SHA256.
5. **ExecutionAgent:** Settles sells before buys with `Decimal` accounting and idempotent batch protection.

**Trade-Off:** Pairing stochastic quantitative estimation with a zero-ML deterministic compliance gate and event-driven + 21-day rebalancing trades minor intraday tracking precision for guaranteed safety and an 18.8× speedup.

## 3. User Interface Design
A zero-dependency local web dashboard (`http://127.0.0.1:8080`) complements the CLI. Operators can trigger all four scenarios (`baseline`, `credit_crash`, `rate_shock`, `liquidity_crunch`), monitor aggregate AUM and compliance KPIs, filter all 50 accounts, inspect holdings and IPS utilization bars, and review immutable audit logs.

## 4. System Architecture & Technical Approach
- **MarketRegimeAgent:** Uses RiskMetrics EWMA ($\lambda=0.94$) with 22% diagonal shrinkage so $\Sigma_t$ stays symmetric positive-definite without ground-truth regime leakage.
- **SuitabilityAgent:** Enforces eligibility gates and CPPI drawdown defense (cutting `effective_vol_budget` to 35% when drawdown reaches 80% of limit).
- **AllocationAgent:** Minimizes $\frac{\gamma}{2} w^T \Sigma_t w - \mu_t^T w + \sum_j c_j \sqrt{(w_j - w_{j,\text{cur}})^2 + \epsilon}$ via `SLSQP` with a single vectorized linear constraint matrix $A_{\text{ineq}} w \le b_{\text{ineq}}$, analytical Jacobians, and a liquid-fund defensive fallback.

## 5. Invariants, Concurrency & Edge Conditions
`ComplianceGuardAgent` enforces 10 invariants (`INV-01`–`INV-10`): `Decimal` cash non-negativity, no oversells/shorts, no same-tick wash churn, suitability/credit/ESG/accredited gating, single-issuer and sector caps, T3 illiquidity cap, duration cap, ex-ante volatility cap, and liquid buffer floor. `ExecutionAgent` rejects any batch lacking a valid `ComplianceCertificate` bound to `(account_id, day, orders_digest)` or repeating a `batch_id`. Tests explicitly cover credit downgrades, 18% unexpected redemptions, issuer bans, and out-of-sample JSON accounts.

## 6. Empirical Benchmarks & Performance Metrics
Benchmarked across **50 accounts × 504 days (25,200 account-days/scenario)** on Windows Python 3.11.9 (`numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.0.5`), 16-asset universe, initial AUM ₹674.19M, 5 bps fee + square-root impact:

| Scenario | Breaches | Unsuitable | Pre-Blocked | TWR | Mean CAGR | Worst DD | Time | p95 Rebal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 0 | 91 | +12.32% | 6.99% | 11.50% | 5.75–7.59s | 4.21–6.13 ms |
| Credit Crash | 0 | 0 | 78 | +11.76% | 6.87% | 8.50% | 8.52s | 7.66 ms |
| Rate Shock | 0 | 0 | 68 | +12.31% | 6.93% | 11.30% | 6.02s | 4.55 ms |
| Liquidity Crunch | 0 | 0 | 70 | +15.52% | 9.32% | 5.06% | 6.72s | 5.15 ms |

All 22 automated unit, invariant, adversarial, and dashboard tests pass.

## 7. Trade-Off Analysis & Scalability Limits
Using a 0.5% optimization safety margin sacrifices minimal theoretical yield to prevent settlement rounding breaches. At 10× scale (500–5,000 accounts), sequential `SLSQP` solves and Python daily audits become CPU-bound; remediation uses `ProcessPoolExecutor` account sharding with shared read-only `RegimeEstimate`, OSQP warm-starts, and vectorized $(K \times N)$ audit matrices.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity with Gemini 4 Hydrogen (High).
- **Flaws Diagnosed & Fixed:**
  1. *Unrated Asset Rating-Gate Bug:* Initial suitability compared `credit_rating < min_credit_rating` on all assets, blocking `LARGE_CAP_EQUITY` and `GOLD_ETF` (`NR=1`) for `AA`-floor mandates. Restricted rating checks to `_RATED_ASSET_CLASSES` and added unit regression coverage.
  2. *Optimizer Bottleneck & TC Over-Penalty:* Initial `SLSQP` used 14 Python lambda constraints and an accidental `100×` turnover cost multiplier, causing `142.74s` runtime and cash drag. Vectorized $A_{\text{ineq}} w \le b_{\text{ineq}}$ with analytical Jacobians and corrected bps scaling, cutting runtime to `~6–7.6s`.
