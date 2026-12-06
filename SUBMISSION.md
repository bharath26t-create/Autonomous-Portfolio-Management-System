**Submission Header:** Problem 5 â€“ Autonomous Portfolio Management System  
**Candidate Name:** Bharath
**Institution & Roll Identifier:** Vellore institute of Technology-23BCE8995  
**GitHub Repository Link:** https://github.com/bharath26t-create/Autonomous-Portfolio-Management-System  
**Target Commit Hash:** 5e212075aff04e0f73f7bb61ab5f832cefe3bf9e

## 1. Problem Definition
Institutional wealth platforms must continuously rebalance heterogeneous client portfolios under shifting macro regimes and tight liquidity while strictly preventing unsuitable trades, overdrafts, or mandate breaches. Production execution requires hard pre-trade/post-trade guardrails, exact double-entry accounting, and deterministic auditability across 50 accounts over 504 trading days.

## 2. Solution Approach with Use Case
**User Flow:**
1. One command (`make run` or `docker run`) initializes 50 client accounts across five archetypes (Conservative Income, Moderate Balanced, Balanced Growth, Aggressive Growth, ESG Institutional) and a 16-asset universe.
2. Daily, `StochasticMarketSimulator` emits a `MarketSnapshot` with regime-dependent spreads and ADV liquidity caps.
3. `MacroSignalAgent` infers macro regime posteriors and shrinkage covariance.
4. `PortfolioOptimizationAgent` evaluates hysteresis bands and solves a mandate-constrained convex QP when triggered.
5. `RiskComplianceGuardrailAgent` sanitizes weights, enforces turnover/ADV/cash caps, and verifies orders against the independent `ComplianceEngine`.
6. `ExecutionAgent` executes `SELL`s before `BUY`s with square-root impact and posts balanced entries to `Ledger`.
7. Telemetry emits latency percentiles, risk-return analytics, and a deterministic SHA-256 digest.

**Decision Trade-Off:** Decoupling `PortfolioOptimizationAgent` from `RiskComplianceGuardrailAgent` and `ComplianceEngine` adds sub-millisecond verification overhead but eliminates single-agent failure modes via zero-trust defense-in-depth.

## 3. User Interface Design
Not applicable (headless institutional CLI and containerized batch engine). Provides Click commands (`run`, `benchmark`), terminal scorecards, JSON export (`--json-out`), and JSONL audit logs (`--log-file`).

## 4. System Architecture & Technical Approach
**Mathematical Formulation:** `MacroSignalAgent` maintains a 60-day rolling window, updating a 4-state Bayesian HMM filter and EWMA covariance ($\lambda=0.94$) shrunk ($\alpha=0.22$) toward a diagonal-prior target with eigenvalue flooring ($\ge 10^{-5}$). `PortfolioOptimizationAgent` solves:
$$\max_{w \in \mathcal{W}_c} \hat{\mu}_t^T w - \frac{\gamma_{\text{eff}}}{2} w^T \hat{\Sigma}_t w - \kappa_{\text{tc}} \sum_i \sqrt{(w_i - w_{i,\text{curr}})^2 + \epsilon}$$
subject to $\sum w_i = 1 - c_{\text{target}}$, box/asset-class bounds, and ex-ante variance $w^T \hat{\Sigma}_t w \le (0.90\sigma_{\max})^2$.

**Primitives & Data Structures:** Domain entities (`Order`, `Fill`, `PortfolioState`, `LedgerEntry`) use frozen Pydantic v2 models and fixed-point `Decimal` (`0.01` USD, `0.0001` shares). Optimization uses SciPy `SLSQP` with analytical Jacobians and a guaranteed-feasible defensive fallback.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed Invariants:** (1) Zero unsuitable `BUY` trades (`RiskTier`, `AssetClass`, `Sector`, `ESG`, credit rating); (2) zero negative cash (`ROUND_DOWN` sizing + live post-sell cash guards); (3) zero short positions; (4) exact double-entry `Ledger` parity ($\sum \text{Debits} = \sum \text{Credits}$, `cash_diff=0.00`, `share_diff=0.0000`); (5) ADV, turnover, concentration, and drawdown circuit-breaker compliance.

**Adversarial Tests (`tests/`):** Hypothesis fuzzing over unconstrained weight vectors; `-34%` flash crash with `95%` ADV drought and `12x` spread shock; passive drift repair plus rogue `SINX`/`TQQQ` injection; 30-day sustained crisis regime; bit-for-bit SHA-256 replay tests.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 11, Python 3.13.7, `numpy==2.4.2`, `scipy==1.18.0`, `pydantic==2.13.4`. Baseline: 50 accounts (`$324.79M` AUM), 16 assets, 504 trading days (`25,250` account-days, `seed=2026`, `44,866` fills).

- **Compliance & Parity:** `0` violations, `0` unsuitable trades, `0` negative cash events, `0` parity failures (`1,818` guardrail repairs).
- **Throughput & Determinism (3 runs):** `32.343s` min, `32.493s` median, `33.236s` max (`760â€“781` acct-days/s); identical SHA-256 `fe43e7ea359203da...`.
- **Stage Latency (ms):** `portfolio_opt` p50 `0.082` / p99 `3.783`; `risk_guardrail` p50 `0.046` / p99 `0.871`; `execution_ledger` p50 `0.092` / p99 `0.728`; `post_trade_audit` p50 `0.128` / p99 `0.279`; `total_day` p50 `56.75` / p99 `158.40`.
- **Financials (`seed=2026` crash path: SPY `-29.9%`, QQQ `-36.0%`):** Final AUM `$334.61M` (`+3.03%`); Conservative Income CAGR `+5.61%` (Sharpe `0.36`, MaxDD `4.67%`); Aggressive Growth MaxDD contained at `26.26%` (limit `28%`). Bull path (`seed=101`, 10 accts): `+13.11%` return, Worst MaxDD `14.71%`.

## 7. Trade-Off Analysis & Scalability Limits
**Trade-Offs:** Hybrid `float64` optimization plus `Decimal` accounting trades negligible boundary conversion for sub-millisecond QP convergence and zero penny drift. Sequential `SELL`-before-`BUY` execution eliminates intraday overdrafts instead of cross-account netting.

**10x Scale Bottlenecks & Remediation:** At 500 accounts Ã— 504 days (~325s single-process), Python-loop `SLSQP` and single-process `Ledger` append become CPU-bound. Remediation: (1) parallelize per-account optimization across worker pools (`SignalSnapshot` broadcast read-only); (2) batch QPs in OSQP/Cython; (3) shard `Ledger` by `client_id` for concurrent settlement.

## 8. AI Assistance Audit Log (Mandatory)
**Tools Used:** Antigravity AI coding assistant (Gemini 4 Hydrogen).

**Flawed AI Logic Diagnosed & Fixed:** Initial code in `GuardrailAgent._apply_turnover_and_cash_caps` scaled `BUY` orders down for turnover/cash limits while leaving paired `SELL` orders unscaled, and `PortfolioOptimizationAgent._check_trigger` applied a `+0.0005` lower-bound trigger even when an asset class's mandate floor was `0.00`. This induced daily churn and pushed `FIXED_INCOME` below its `0.10` floor during rotations, causing repeated compliance blocks. **Fix:** Implemented symmetric turnover scaling across sells and buys, added class-aware sell throttling in `_repair_orders`, gated lower-bound checks on `lo > 0.0`, and added a 50â€“80 bps hysteresis deadbandâ€”cutting runtime from `58.6s` to `32.5s` and eliminating spurious blocks.
