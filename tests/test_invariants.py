"""Property-based & unit invariant tests proving 0 compliance breaches and exact ledger parity."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from src.agents import (
    ExecutionAgent,
    MacroSignalAgent,
    RebalanceProposal,
    RiskComplianceGuardrailAgent,
)
from src.compliance import ComplianceEngine
from src.domain import (
    ZERO_CENT,
    ZERO_SHARE,
    ClientSegment,
    Ledger,
    Order,
    OrderSide,
    PortfolioState,
    quantize_cent,
    quantize_share,
)
from src.market import (
    StochasticMarketSimulator,
    build_50_client_accounts,
    build_institutional_universe,
)


def test_double_entry_ledger_parity_over_random_fills() -> None:
    """Verify exact Decimal trial balance, cash, share, and accounting identity parity."""
    assets = build_institutional_universe()
    sim = StochasticMarketSimulator(assets=assets, seed=7)
    snap = sim.initial_snapshot()
    prices = snap.mid_prices()
    clients = build_50_client_accounts(seed=7)
    client = clients[2]  # BALANCED_GROWTH

    ledger = Ledger()
    ledger.record_initial_funding(client.client_id, client.initial_cash, day_index=0)
    portfolio = PortfolioState(
        client_id=client.client_id,
        day_index=0,
        cash=client.initial_cash,
        peak_nav=client.initial_cash,
        last_nav=client.initial_cash,
    )
    exe = ExecutionAgent()

    # Execute sequence of BUYs then partial SELLs then full SELLs across multiple days
    buy_orders = (
        Order(
            order_id="ORD-1",
            day_index=0,
            client_id=client.client_id,
            ticker="SPY",
            side=OrderSide.BUY,
            quantity=Decimal("150.2500"),
            limit_price=snap.quotes["SPY"].ask_price,
            expected_notional=quantize_cent(Decimal("150.2500") * snap.quotes["SPY"].ask_price),
        ),
        Order(
            order_id="ORD-2",
            day_index=0,
            client_id=client.client_id,
            ticker="AGG",
            side=OrderSide.BUY,
            quantity=Decimal("400.5000"),
            limit_price=snap.quotes["AGG"].ask_price,
            expected_notional=quantize_cent(Decimal("400.5000") * snap.quotes["AGG"].ask_price),
        ),
    )
    res1 = exe.execute_batch(client, portfolio, buy_orders, snap, ledger)
    portfolio = res1.updated_portfolio
    parity1 = ledger.verify_parity(client.client_id, portfolio, prices)
    assert parity1.is_balanced
    assert parity1.trial_balance_diff == ZERO_CENT
    assert parity1.cash_diff == ZERO_CENT
    assert parity1.max_share_diff == ZERO_SHARE
    assert parity1.accounting_identity_diff == ZERO_CENT
    assert parity1.nav_parity_diff == ZERO_CENT

    # Next day partial sell on SPY and full exit on AGG
    snap2 = sim.step()
    prices2 = snap2.mid_prices()
    sell_orders = (
        Order(
            order_id="ORD-3",
            day_index=1,
            client_id=client.client_id,
            ticker="SPY",
            side=OrderSide.SELL,
            quantity=Decimal("50.1250"),
            limit_price=snap2.quotes["SPY"].bid_price,
            expected_notional=quantize_cent(Decimal("50.1250") * snap2.quotes["SPY"].bid_price),
        ),
        Order(
            order_id="ORD-4",
            day_index=1,
            client_id=client.client_id,
            ticker="AGG",
            side=OrderSide.SELL,
            quantity=portfolio.positions["AGG"],
            limit_price=snap2.quotes["AGG"].bid_price,
            expected_notional=quantize_cent(portfolio.positions["AGG"] * snap2.quotes["AGG"].bid_price),
        ),
    )
    res2 = exe.execute_batch(client, portfolio, sell_orders, snap2, ledger)
    portfolio = res2.updated_portfolio
    parity2 = ledger.verify_parity(client.client_id, portfolio, prices2)
    assert parity2.is_balanced
    assert ledger.cost_basis_balance(client.client_id, "AGG") == ZERO_CENT
    assert "AGG" not in portfolio.positions


@given(
    client_idx=st.integers(min_value=0, max_value=49),
    raw_weights=st.lists(st.floats(min_value=0.0, max_value=1.5), min_size=16, max_size=16),
    cash_scale=st.floats(min_value=0.05, max_value=1.0),
)
@settings(max_examples=40, deadline=None)
def test_property_guardrail_never_produces_unsuitable_or_negative_cash_state(
    client_idx: int,
    raw_weights: list[float],
    cash_scale: float,
) -> None:
    """Property test: arbitrary unconstrained weight proposals never breach hard invariants."""
    assets = build_institutional_universe()
    clients = build_50_client_accounts(seed=2026)
    client = clients[client_idx]
    sim = StochasticMarketSimulator(assets=assets, seed=99)
    snap = sim.initial_snapshot()
    macro = MacroSignalAgent(assets=assets)
    signal = macro.observe_and_infer(snap)
    compliance = ComplianceEngine(assets=assets)
    guardrail = RiskComplianceGuardrailAgent(assets=assets, compliance_engine=compliance)
    exe = ExecutionAgent()
    ledger = Ledger()

    init_cash = quantize_cent(float(client.initial_cash) * cash_scale)
    ledger.record_initial_funding(client.client_id, init_cash, day_index=0)
    portfolio = PortfolioState(
        client_id=client.client_id,
        day_index=0,
        cash=init_cash,
        peak_nav=init_cash,
        last_nav=init_cash,
    )

    proposed_map = {assets[i].ticker: raw_weights[i] for i in range(len(assets))}
    proposal = RebalanceProposal(
        client_id=client.client_id,
        day_index=0,
        target_weights=proposed_map,
        target_cash_weight=0.0,
        rebalance_triggered=True,
        trigger_reason="hypothesis_fuzz",
    )

    decision = guardrail.filter_and_verify(client, portfolio, proposal, snap, signal)
    # Every approved order must pass independent ComplianceEngine
    if decision.approved_orders:
        pre = compliance.verify_pre_trade(
            client=client,
            portfolio=portfolio,
            orders=decision.approved_orders,
            snapshot=snap,
            tickers=signal.tickers,
            cov_matrix=signal.covariance_matrix_annual,
        )
        assert pre.approved, f"Guardrail emitted non-compliant orders: {pre.violations}"

    res = exe.execute_batch(client, portfolio, decision.approved_orders, snap, ledger)
    post = compliance.verify_post_trade(
        client=client,
        portfolio=res.updated_portfolio,
        fills=res.fills,
        snapshot=snap,
        ledger=ledger,
        tickers=signal.tickers,
        cov_matrix=signal.covariance_matrix_annual,
    )
    assert post.passed, f"Post-trade audit failed: {post.violations}"
    assert res.updated_portfolio.cash >= ZERO_CENT
    assert all(q >= ZERO_SHARE for q in res.updated_portfolio.positions.values())
    assert post.ledger_balanced


def test_mandate_suitability_rejects_all_restricted_instruments() -> None:
    """Explicitly test that ComplianceEngine blocks every ineligible instrument per segment."""
    assets = build_institutional_universe()
    clients = build_50_client_accounts(seed=2026)
    sim = StochasticMarketSimulator(assets=assets, seed=1)
    snap = sim.initial_snapshot()
    compliance = ComplianceEngine(assets=assets)
    cov = tuple(tuple(float(v) for v in row) for row in np.diag([a.annual_vol**2 for a in assets]))
    tickers = tuple(a.ticker for a in assets)

    # Find one Conservative and one ESG Institutional client
    cons = next(c for c in clients if c.segment == ClientSegment.CONSERVATIVE_INCOME)
    esg = next(c for c in clients if c.segment == ClientSegment.ESG_INSTITUTIONAL)

    for client, forbidden_tickers in (
        (cons, ("SPY", "QQQ", "HYLD", "TQQQ", "CRYP", "SINX", "DBC")),
        (esg, ("SINX", "DBC", "CRYP", "TQQQ")),
    ):
        portfolio = PortfolioState(
            client_id=client.client_id,
            day_index=0,
            cash=client.initial_cash,
            peak_nav=client.initial_cash,
            last_nav=client.initial_cash,
        )
        for ticker in forbidden_tickers:
            qty = quantize_share(Decimal("10.0000"))
            bad_order = (
                Order(
                    order_id=f"BAD-{ticker}",
                    day_index=0,
                    client_id=client.client_id,
                    ticker=ticker,
                    side=OrderSide.BUY,
                    quantity=qty,
                    limit_price=snap.quotes[ticker].ask_price,
                    expected_notional=quantize_cent(qty * snap.quotes[ticker].ask_price),
                ),
            )
            res = compliance.verify_pre_trade(
                client=client,
                portfolio=portfolio,
                orders=bad_order,
                snapshot=snap,
                tickers=tickers,
                cov_matrix=cov,
            )
            assert not res.approved
            assert any(v.rule_code == "SUITABILITY_VIOLATION" for v in res.violations)
