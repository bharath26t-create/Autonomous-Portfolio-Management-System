"""Adversarial stress tests: flash crashes, liquidity droughts, passive drift, and rogue proposals."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from src.agents import (
    ExecutionAgent,
    MacroSignalAgent,
    RebalanceProposal,
    RiskComplianceGuardrailAgent,
)
from src.compliance import ComplianceEngine
from src.domain import (
    ZERO_CENT,
    ClientSegment,
    Ledger,
    MarketRegime,
    PortfolioState,
    quantize_cent,
    quantize_share,
)
from src.main import run_simulation
from src.market import (
    StochasticMarketSimulator,
    build_50_client_accounts,
    build_institutional_universe,
)
from src.market.simulator import ShockOverride


def test_flash_crash_and_liquidity_drought_zero_violations() -> None:
    """Inject a -30% equity flash crash and 95% liquidity drought mid-simulation across 20 accounts."""
    shocks = {
        30: ShockOverride(
            forced_regime=MarketRegime.CRISIS_LIQUIDITY_CRUNCH,
            return_shocks={
                "SPY": -0.28,
                "QQQ": -0.34,
                "VTV": -0.24,
                "EFA": -0.26,
                "EEM": -0.32,
                "TQQQ": -0.72,
                "CRYP": -0.55,
                "HYLD": -0.18,
            },
            adv_multiplier_override=0.05,  # 95% ADV drought
            spread_multiplier_override=12.0,  # 12x wider bid-ask spreads
        ),
        31: ShockOverride(
            forced_regime=MarketRegime.CRISIS_LIQUIDITY_CRUNCH,
            adv_multiplier_override=0.08,
            spread_multiplier_override=8.0,
        ),
        32: ShockOverride(
            forced_regime=MarketRegime.BEAR_HIGH_VOL,
            adv_multiplier_override=0.20,
            spread_multiplier_override=4.0,
        ),
    }
    report = run_simulation(
        num_accounts=20,
        trading_days=65,
        seed=2026,
        shock_schedule=shocks,
    )
    assert report.total_compliance_violations == 0
    assert report.total_unsuitable_trades == 0
    assert report.total_negative_cash_events == 0
    assert report.total_ledger_parity_failures == 0
    assert report.total_fills > 0


def test_passive_drift_and_rogue_optimizer_repair() -> None:
    """Test guardrail auto-remediation on concentration drift, cash deficit, and rogue proposals."""
    assets = build_institutional_universe()
    clients = build_50_client_accounts(seed=2026)
    esg_client = next(c for c in clients if c.segment == ClientSegment.ESG_INSTITUTIONAL)

    sim = StochasticMarketSimulator(assets=assets, seed=55)
    snap = sim.initial_snapshot()
    prices = snap.mid_prices()
    macro = MacroSignalAgent(assets=assets)
    signal = macro.observe_and_infer(snap)
    compliance = ComplianceEngine(assets=assets)
    guardrail = RiskComplianceGuardrailAgent(assets=assets, compliance_engine=compliance)
    exe = ExecutionAgent()
    ledger = Ledger()

    # Construct drifted portfolio:
    # - SPY at ~44% (breaching 28% concentration cap)
    # - Cash at ~1% (breaching min_cash_reserve_pct)
    # - Remainder in AGG
    spy_qty = quantize_share(Decimal("8500.0000"))
    agg_qty = quantize_share(Decimal("55000.0000"))
    low_cash = Decimal("100000.00")
    spy_cost = quantize_cent(spy_qty * prices["SPY"])
    agg_cost = quantize_cent(agg_qty * prices["AGG"])
    total_init = low_cash + spy_cost + agg_cost

    # Seed ledger consistently with pre-existing positions
    ledger.record_initial_funding(esg_client.client_id, total_init, day_index=0)
    from src.domain import Fill, OrderSide

    for idx, (t, q, px) in enumerate((("SPY", spy_qty, prices["SPY"]), ("AGG", agg_qty, prices["AGG"])), start=1):
        gross = quantize_cent(q * px)
        ledger.record_fill(
            Fill(
                fill_id=f"SEED-{idx}",
                order_id=f"SEED-O-{idx}",
                day_index=0,
                client_id=esg_client.client_id,
                ticker=t,
                side=OrderSide.BUY,
                filled_qty=q,
                exec_price=px,
                gross_notional=gross,
                fee_paid=ZERO_CENT,
                slippage_cost=ZERO_CENT,
                net_cash_delta=-gross,
            )
        )

    portfolio = PortfolioState(
        client_id=esg_client.client_id,
        day_index=0,
        cash=low_cash,
        positions={"SPY": spy_qty, "AGG": agg_qty},
        cost_basis={"SPY": spy_cost, "AGG": agg_cost},
        peak_nav=total_init,
        last_nav=total_init,
    )

    # Inject a rogue proposal trying to buy ESG-restricted SINX, TQQQ, and overweight SPY to 60%
    rogue = RebalanceProposal(
        client_id=esg_client.client_id,
        day_index=0,
        target_weights={"SPY": 0.60, "SINX": 0.25, "TQQQ": 0.15, "FAKE_TICKER": 0.20},
        target_cash_weight=0.0,
        rebalance_triggered=True,
        trigger_reason="rogue_injection",
    )

    decision = guardrail.filter_and_verify(esg_client, portfolio, rogue, snap, signal)
    assert decision.was_repaired
    assert all(o.ticker not in ("SINX", "TQQQ", "FAKE_TICKER") for o in decision.approved_orders)
    assert all(o.side == OrderSide.SELL for o in decision.approved_orders)

    res = exe.execute_batch(esg_client, portfolio, decision.approved_orders, snap, ledger)
    post = compliance.verify_post_trade(
        client=esg_client,
        portfolio=res.updated_portfolio,
        fills=res.fills,
        snapshot=snap,
        ledger=ledger,
        tickers=signal.tickers,
        cov_matrix=signal.covariance_matrix_annual,
    )
    assert post.passed
    assert res.updated_portfolio.cash > low_cash
    assert res.updated_portfolio.weights(prices)["SPY"] < portfolio.weights(prices)["SPY"]


def test_sustained_toxic_crisis_regime_30_days() -> None:
    """Force 30 consecutive days of CRISIS_LIQUIDITY_CRUNCH across 25 accounts."""
    shocks = {
        d: ShockOverride(forced_regime=MarketRegime.CRISIS_LIQUIDITY_CRUNCH)
        for d in range(1, 31)
    }
    report = run_simulation(num_accounts=25, trading_days=35, seed=314, shock_schedule=shocks)
    assert report.total_compliance_violations == 0
    assert report.total_unsuitable_trades == 0
    assert report.total_negative_cash_events == 0
    assert report.total_ledger_parity_failures == 0
    assert np.isfinite(report.mean_sharpe_ratio)
