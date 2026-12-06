# Yubi Engineering Challenge — Problem Statement 5: Autonomous Portfolio Management System

An institutional-grade, deterministic multi-agent portfolio management engine executing continuous daily asset management across **50 distinct client accounts** over a **2-year horizon (504 trading days)** with **zero compliance breaches**, **zero unsuitable trades**, and **exact double-entry ledger parity**.

---

## One-Command Execution

Run the full 50-account, 504-day simulation end-to-end (completes in ~33 seconds):

```bash
make run
```

Or via `uv` directly:

```bash
uv run --frozen --no-dev python -m src.main
```

Or via Docker:

```bash
docker build -t yubi-challenge-ps5 . && docker run --rm yubi-challenge-ps5
```

Additional commands:

```bash
make test       # Run invariant, adversarial, and end-to-end replay suites (pytest + hypothesis)
make benchmark  # Run 3x 50-account x 504-day determinism and latency benchmark
make lint       # Run Ruff static checks
```

---

## Architectural Execution Flow

```text
+-------------------------------------------------------------------------+
|                 StochasticMarketSimulator (PCG64 RNG)                   |
|  16 Assets | 4-Regime Markov Chain | Cholesky GBM + Jump Diffusion      |
|  Regime-Dependent Bid/Ask Spreads & ADV Liquidity Caps                  |
+------------------------------------+------------------------------------+
                                     | MarketSnapshot (t)
                                     v
+-------------------------------------------------------------------------+
|                        MacroSignalAgent                                 |
|  Bayesian 4-Regime HMM Filter | EWMA + Diagonal-Shrinkage Covariance    |
|  Regime-Conditioned Equilibrium + Momentum Expected Return Vector       |
+------------------------------------+------------------------------------+
                                     | SignalSnapshot (t)
                                     v
        For each ClientProfile (ACC-001 .. ACC-050) on day t:
+-------------------------------------------------------------------------+
|                    PortfolioOptimizationAgent                           |
|  Hysteresis No-Trade Band | Eligible Universe Mask | SLSQP Convex QP    |
|  Analytical Jacobian | Smooth L1 Turnover Penalty | Drawdown Scaling    |
+------------------------------------+------------------------------------+
                                     | RebalanceProposal
                                     v
+-------------------------------------------------------------------------+
|             RiskComplianceGuardrailAgent  <--->  ComplianceEngine       |
|  Zero-Trust Pre-Trade Filter | Suitability & Concentration Clamping     |
|  Symmetric Turnover/ADV/Cash Scaling | Iterative Deterministic Repair   |
+------------------------------------+------------------------------------+
                                     | Verified Order Tuple
                                     v
+-------------------------------------------------------------------------+
|                          ExecutionAgent                                 |
|  Deterministic SELL-First Sequencing | Sqrt Market Impact | Live Cash   |
|  Reserve Protection | Partial Fills | Daily Risk-Free Cash Accrual      |
+------------------------------------+------------------------------------+
                                     | Balanced Journal Entries & Fills
                                     v
+-------------------------------------------------------------------------+
|            Double-Entry Ledger  +  Post-Trade Compliance Audit          |
|  Exact Decimal Parity (0.00) | Latency Telemetry (p50/p95/p99)          |
+-------------------------------------------------------------------------+
```

---

## Design Rationale

1. **Zero-Trust Separation of Duties**: `PortfolioOptimizationAgent` cannot submit orders directly. Every proposal passes through `RiskComplianceGuardrailAgent` and an independent stateless `ComplianceEngine` enforcing suitability (`RiskTier`, `AssetClass`, `Sector`, `ESG`, credit score), concentration caps, asset-class bounds, ex-ante volatility ceilings, drawdown circuit breakers, ADV participation limits, and turnover caps.
2. **Hybrid Precision Boundary**: Matrix covariance estimation and SLSQP convex optimization operate in `float64` for sub-millisecond numerical convergence, while all order quantities, fills, cash balances, and journal postings execute in quantized `Decimal` (`CENT = 0.01`, `SHARE_QUANT = 0.0001`) with `ROUND_DOWN` sizing on buys to guarantee zero negative cash and exact double-entry parity.
3. **Symmetric Scaling & Hysteresis Deadbands**: Turnover constraints scale sells and buys symmetrically to preserve asset-class conservation, and a 50–80 bps hysteresis deadband between optimizer targets and rebalance triggers eliminates boundary ping-pong churn.
4. **Deterministic Reproducibility**: `PCG64` seeding and deterministic ticker sorting guarantee bit-for-bit identical SHA-256 final state across replays.

---

## Repository Layout

```text
yubi-challenge-ps5/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── uv.lock
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── domain/        # Immutable Pydantic models & double-entry Decimal ledger
│   ├── market/        # 16-asset universe, 50 client mandates, regime-switching GBM simulator
│   ├── agents/        # MacroSignal, PortfolioOptimization, RiskComplianceGuardrail, Execution
│   ├── compliance/    # Stateless zero-trust pre-trade & post-trade hard rule verifier
│   └── telemetry/     # Structured JSON logging, p50/p95/p99 latency, Sharpe/Sortino/MaxDD
└── tests/
    ├── test_invariants.py
    ├── test_adversarial.py
    └── test_simulation.py
```
