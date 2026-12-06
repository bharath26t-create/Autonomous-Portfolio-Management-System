"""CLI entrypoint and multi-agent simulation orchestrator for Autonomous Portfolio Management."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import click
import numpy as np

from src.agents import (
    ExecutionAgent,
    MacroSignalAgent,
    PortfolioOptimizationAgent,
    RiskComplianceGuardrailAgent,
)
from src.compliance import ComplianceEngine
from src.domain import (
    ZERO_CENT,
    ClientProfile,
    ClientSegment,
    Ledger,
    PortfolioState,
)
from src.market import (
    StochasticMarketSimulator,
    build_50_client_accounts,
    build_institutional_universe,
)
from src.market.simulator import ShockOverride
from src.telemetry import (
    LatencyTracker,
    SimulationReport,
    compute_account_performance,
    configure_json_logger,
)
from src.telemetry.metrics import SegmentAggregate


def run_simulation(
    num_accounts: int = 50,
    trading_days: int = 504,
    seed: int = 2026,
    shock_schedule: dict[int, ShockOverride] | None = None,
    log_file: Path | None = None,
) -> SimulationReport:
    """Execute end-to-end deterministic multi-agent portfolio management simulation."""
    logger = configure_json_logger(log_file=log_file)
    assets = build_institutional_universe()
    all_clients = build_50_client_accounts(seed=seed)
    clients: tuple[ClientProfile, ...] = all_clients[:num_accounts]

    simulator = StochasticMarketSimulator(assets=assets, seed=seed)
    macro_agent = MacroSignalAgent(assets=assets)
    opt_agent = PortfolioOptimizationAgent(assets=assets)
    compliance_engine = ComplianceEngine(assets=assets)
    guardrail_agent = RiskComplianceGuardrailAgent(
        assets=assets, compliance_engine=compliance_engine
    )
    execution_agent = ExecutionAgent()
    ledger = Ledger()
    tracker = LatencyTracker()

    portfolios: dict[str, PortfolioState] = {}
    nav_histories: dict[str, list[float]] = {}
    fill_counts: dict[str, int] = defaultdict(int)

    for client in clients:
        ledger.record_initial_funding(client.client_id, client.initial_cash, day_index=0)
        portfolios[client.client_id] = PortfolioState(
            client_id=client.client_id,
            day_index=0,
            cash=client.initial_cash,
            peak_nav=client.initial_cash,
            last_nav=client.initial_cash,
        )
        nav_histories[client.client_id] = [float(client.initial_cash)]

    total_compliance_violations = 0
    total_unsuitable_trades = 0
    total_negative_cash_events = 0
    total_ledger_parity_failures = 0
    guardrail_interventions = 0
    total_fills = 0
    regime_counts: dict[str, int] = defaultdict(int)

    sim_t0 = time.perf_counter()

    # Day 0 initial deployment + trading_days stochastic steps
    for day in range(trading_days + 1):
        day_t0 = time.perf_counter_ns()
        with tracker.measure("market_step"):
            if day == 0:
                snapshot = simulator.initial_snapshot()
            else:
                override = shock_schedule.get(day) if shock_schedule else None
                snapshot = simulator.step(shock_override=override)

        regime_counts[snapshot.regime.value] += 1

        with tracker.measure("macro_signal"):
            signal = macro_agent.observe_and_infer(snapshot)

        for slot, client in enumerate(clients):
            cid = client.client_id
            state = portfolios[cid]

            with tracker.measure("portfolio_opt"):
                proposal = opt_agent.propose(
                    client=client,
                    client_slot=slot,
                    portfolio=state,
                    snapshot=snapshot,
                    signal=signal,
                )

            with tracker.measure("risk_guardrail"):
                decision = guardrail_agent.filter_and_verify(
                    client=client,
                    portfolio=state,
                    proposal=proposal,
                    snapshot=snapshot,
                    signal=signal,
                )
            if decision.was_repaired:
                guardrail_interventions += 1

            with tracker.measure("execution_ledger"):
                exec_res = execution_agent.execute_batch(
                    client=client,
                    portfolio=state,
                    orders=decision.approved_orders,
                    snapshot=snapshot,
                    ledger=ledger,
                )

            with tracker.measure("post_trade_audit"):
                audit = compliance_engine.verify_post_trade(
                    client=client,
                    portfolio=exec_res.updated_portfolio,
                    fills=exec_res.fills,
                    snapshot=snapshot,
                    ledger=ledger,
                    tickers=signal.tickers,
                    cov_matrix=signal.covariance_matrix_annual,
                )

            if not audit.passed:
                total_compliance_violations += len(audit.violations)
                for v in audit.violations:
                    if v.rule_code == "SUITABILITY_VIOLATION":
                        total_unsuitable_trades += 1
                    elif v.rule_code == "NEGATIVE_CASH":
                        total_negative_cash_events += 1
                    elif v.rule_code == "LEDGER_PARITY_BREACH":
                        total_ledger_parity_failures += 1
                logger.error(
                    "Post-trade invariant breach",
                    extra={
                        "day_index": day,
                        "client_id": cid,
                        "violations": [v.model_dump() for v in audit.violations],
                    },
                )

            portfolios[cid] = exec_res.updated_portfolio
            fill_counts[cid] += len(exec_res.fills)
            total_fills += len(exec_res.fills)
            if day > 0:
                nav_histories[cid].append(float(exec_res.updated_portfolio.last_nav))
            else:
                nav_histories[cid][0] = float(exec_res.updated_portfolio.last_nav)

        tracker.record("total_day", time.perf_counter_ns() - day_t0)

        if log_file is not None and (day % 63 == 0 or day == trading_days):
            logger.info(
                "Simulation checkpoint",
                extra={
                    "day_index": day,
                    "market_regime": snapshot.regime.value,
                    "inferred_regime": signal.inferred_regime.value,
                    "total_fills": total_fills,
                    "violations": total_compliance_violations,
                },
            )

    wall_seconds = time.perf_counter() - sim_t0
    account_perfs = tuple(
        compute_account_performance(
            client=c,
            portfolio=portfolios[c.client_id],
            nav_history=nav_histories[c.client_id],
            fill_count=fill_counts[c.client_id],
        )
        for c in clients
    )

    # Aggregate segment metrics
    seg_buckets: dict[ClientSegment, list] = defaultdict(list)
    for ap in account_perfs:
        seg_buckets[ap.segment].append(ap)

    segment_summaries = []
    for seg in ClientSegment:
        items = seg_buckets.get(seg, [])
        if not items:
            continue
        segment_summaries.append(
            SegmentAggregate(
                segment=seg,
                account_count=len(items),
                total_initial_aum=sum((x.initial_nav for x in items), ZERO_CENT),
                total_final_aum=sum((x.final_nav for x in items), ZERO_CENT),
                mean_cagr_pct=round(float(np.mean([x.cagr_pct for x in items])), 2),
                mean_vol_pct=round(float(np.mean([x.annualized_vol_pct for x in items])), 2),
                mean_sharpe=round(float(np.mean([x.sharpe_ratio for x in items])), 3),
                mean_sortino=round(float(np.mean([x.sortino_ratio for x in items])), 3),
                worst_max_drawdown_pct=round(max(x.max_drawdown_pct for x in items), 2),
            )
        )

    total_init_aum = sum((x.initial_nav for x in account_perfs), ZERO_CENT)
    total_fin_aum = sum((x.final_nav for x in account_perfs), ZERO_CENT)
    agg_ret = (
        float((total_fin_aum - total_init_aum) / total_init_aum) * 100.0
        if total_init_aum > ZERO_CENT
        else 0.0
    )

    # Deterministic SHA-256 hash over final portfolio states and ledger entry count/cash
    hasher = hashlib.sha256()
    for c in clients:
        p = portfolios[c.client_id]
        pos_str = ",".join(f"{t}:{q}" for t, q in sorted(p.positions.items()))
        hasher.update(f"{c.client_id}|{p.cash}|{p.last_nav}|{pos_str};".encode())
    hasher.update(f"entries={len(ledger.entries)}".encode())

    return SimulationReport(
        seed=seed,
        num_accounts=num_accounts,
        trading_days=trading_days,
        wall_time_seconds=round(wall_seconds, 3),
        account_days_per_sec=round((num_accounts * (trading_days + 1)) / max(wall_seconds, 1e-6), 1),
        total_fills=total_fills,
        total_compliance_violations=total_compliance_violations,
        total_unsuitable_trades=total_unsuitable_trades,
        total_negative_cash_events=total_negative_cash_events,
        total_ledger_parity_failures=total_ledger_parity_failures,
        guardrail_interventions=guardrail_interventions,
        total_initial_aum=total_init_aum,
        total_final_aum=total_fin_aum,
        aggregate_return_pct=round(agg_ret, 2),
        mean_sharpe_ratio=round(float(np.mean([x.sharpe_ratio for x in account_perfs])), 3),
        mean_sortino_ratio=round(float(np.mean([x.sortino_ratio for x in account_perfs])), 3),
        worst_max_drawdown_pct=round(max(x.max_drawdown_pct for x in account_perfs), 2),
        regime_day_counts=dict(regime_counts),
        state_sha256=hasher.hexdigest(),
        latency_by_stage=tracker.summary(),
        segment_summaries=tuple(segment_summaries),
        account_performances=account_perfs,
    )


def _print_report(report: SimulationReport) -> None:
    click.echo("=" * 78)
    click.echo("YUBI CHALLENGE PS5 — AUTONOMOUS PORTFOLIO MANAGEMENT ENGINE")
    click.echo("=" * 78)
    click.echo(
        f"Accounts: {report.num_accounts} | Horizon: {report.trading_days} days | "
        f"Seed: {report.seed} | Wall Time: {report.wall_time_seconds:.3f}s "
        f"({report.account_days_per_sec:.0f} acct-days/s)"
    )
    click.echo(
        f"Initial AUM: ${report.total_initial_aum:,.2f} -> "
        f"Final AUM: ${report.total_final_aum:,.2f} ({report.aggregate_return_pct:+.2f}%)"
    )
    click.echo(
        f"Mean Sharpe: {report.mean_sharpe_ratio:.3f} | "
        f"Mean Sortino: {report.mean_sortino_ratio:.3f} | "
        f"Worst MaxDD: {report.worst_max_drawdown_pct:.2f}%"
    )
    click.echo("-" * 78)
    click.echo("ZERO-TRUST COMPLIANCE & ACCOUNTING INVARIANTS:")
    click.echo(
        f"  Compliance Violations : {report.total_compliance_violations} | "
        f"Unsuitable Trades: {report.total_unsuitable_trades}"
    )
    click.echo(
        f"  Negative Cash Events  : {report.total_negative_cash_events} | "
        f"Ledger Parity Fails: {report.total_ledger_parity_failures}"
    )
    click.echo(
        f"  Total Fills Executed  : {report.total_fills} | "
        f"Guardrail Repairs: {report.guardrail_interventions}"
    )
    click.echo(f"  Deterministic SHA-256 : {report.state_sha256}")
    click.echo("-" * 78)
    click.echo("SEGMENT PERFORMANCE:")
    for seg in report.segment_summaries:
        click.echo(
            f"  {seg.segment.value:<22} n={seg.account_count:<2} "
            f"CAGR={seg.mean_cagr_pct:>5.2f}% Vol={seg.mean_vol_pct:>5.2f}% "
            f"Sharpe={seg.mean_sharpe:>5.2f} MaxDD={seg.worst_max_drawdown_pct:>5.2f}%"
        )
    click.echo("-" * 78)
    click.echo("STAGE LATENCY TELEMETRY (ms):")
    for stage, st in report.latency_by_stage.items():
        click.echo(
            f"  {stage:<18} n={st.count:<6} "
            f"p50={st.p50_ms:>7.4f} p95={st.p95_ms:>7.4f} p99={st.p99_ms:>7.4f} max={st.max_ms:>7.4f}"
        )
    click.echo("=" * 78)


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Autonomous Multi-Agent Portfolio Management System CLI."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(run)


@cli.command()
@click.option("--accounts", default=50, show_default=True, type=int, help="Number of client accounts.")
@click.option("--days", default=504, show_default=True, type=int, help="Trading days to simulate.")
@click.option("--seed", default=2026, show_default=True, type=int, help="Deterministic RNG seed.")
@click.option("--json-out", default=None, type=click.Path(path_type=Path), help="Optional JSON report path.")
@click.option("--log-file", default=None, type=click.Path(path_type=Path), help="Optional JSONL telemetry path.")
def run(
    accounts: int,
    days: int,
    seed: int,
    json_out: Path | None,
    log_file: Path | None,
) -> None:
    """Run full multi-agent portfolio management simulation."""
    report = run_simulation(
        num_accounts=accounts,
        trading_days=days,
        seed=seed,
        log_file=log_file,
    )
    _print_report(report)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
        click.echo(f"Saved JSON report to {json_out}")

    if (
        report.total_compliance_violations > 0
        or report.total_unsuitable_trades > 0
        or report.total_negative_cash_events > 0
        or report.total_ledger_parity_failures > 0
    ):
        raise SystemExit(1)


@cli.command()
@click.option("--runs", default=3, show_default=True, type=int, help="Benchmark repetitions.")
@click.option("--accounts", default=50, show_default=True, type=int)
@click.option("--days", default=504, show_default=True, type=int)
def benchmark(runs: int, accounts: int, days: int) -> None:
    """Execute multi-run latency and determinism benchmark."""
    times: list[float] = []
    hashes: set[str] = set()
    last_report: SimulationReport | None = None
    for idx in range(runs):
        rep = run_simulation(num_accounts=accounts, trading_days=days, seed=2026)
        times.append(rep.wall_time_seconds)
        hashes.add(rep.state_sha256)
        last_report = rep
        click.echo(
            f"Run {idx + 1}/{runs}: {rep.wall_time_seconds:.3f}s | "
            f"throughput={rep.account_days_per_sec:.0f} acct-days/s | "
            f"violations={rep.total_compliance_violations} | sha256={rep.state_sha256[:16]}"
        )
    assert last_report is not None
    click.echo(
        f"Benchmark Summary: min={min(times):.3f}s median={float(np.median(times)):.3f}s "
        f"max={max(times):.3f}s | Deterministic Parity={'PASS' if len(hashes) == 1 else 'FAIL'}"
    )
    if len(hashes) != 1:
        raise SystemExit(1)


if __name__ == "__main__":
    cli()
