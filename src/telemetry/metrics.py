"""High-resolution latency tracking (p50/p95/p99) and financial performance analytics."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.domain.models import ClientProfile, ClientSegment, PortfolioState


class LatencyStats(BaseModel):
    """Millisecond latency distribution for a pipeline stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: str
    count: int
    total_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


class LatencyTracker:
    """Records nanosecond execution timings across pipeline stages."""

    def __init__(self) -> None:
        self._samples_ns: dict[str, list[int]] = defaultdict(list)

    def record(self, stage: str, elapsed_ns: int) -> None:
        """Record a single stage measurement in nanoseconds."""
        self._samples_ns[stage].append(elapsed_ns)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Context manager capturing wall-clock nanosecond duration of a block."""
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self._samples_ns[stage].append(time.perf_counter_ns() - t0)

    def summary(self) -> dict[str, LatencyStats]:
        """Compute exact percentile latency summaries across all recorded stages."""
        out: dict[str, LatencyStats] = {}
        for stage, ns_list in self._samples_ns.items():
            if not ns_list:
                continue
            arr_ms = np.array(ns_list, dtype=np.float64) / 1_000_000.0
            out[stage] = LatencyStats(
                stage=stage,
                count=int(arr_ms.size),
                total_ms=round(float(np.sum(arr_ms)), 3),
                mean_ms=round(float(np.mean(arr_ms)), 4),
                p50_ms=round(float(np.percentile(arr_ms, 50)), 4),
                p95_ms=round(float(np.percentile(arr_ms, 95)), 4),
                p99_ms=round(float(np.percentile(arr_ms, 99)), 4),
                max_ms=round(float(np.max(arr_ms)), 4),
            )
        return out


class AccountPerformance(BaseModel):
    """Risk-adjusted financial performance summary for a single client account."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    segment: ClientSegment
    initial_nav: Decimal
    final_nav: Decimal
    total_return_pct: float
    cagr_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float
    var_95_daily_pct: float
    cvar_95_daily_pct: float
    total_fees_usd: Decimal
    annualized_turnover_pct: float
    fill_count: int


class SegmentAggregate(BaseModel):
    """Segment-level average risk-return metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    segment: ClientSegment
    account_count: int
    total_initial_aum: Decimal
    total_final_aum: Decimal
    mean_cagr_pct: float
    mean_vol_pct: float
    mean_sharpe: float
    mean_sortino: float
    worst_max_drawdown_pct: float


class SimulationReport(BaseModel):
    """End-to-end simulation scorecard, compliance proof, and latency telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    num_accounts: int
    trading_days: int
    wall_time_seconds: float
    account_days_per_sec: float
    total_fills: int
    total_compliance_violations: int
    total_unsuitable_trades: int
    total_negative_cash_events: int
    total_ledger_parity_failures: int
    guardrail_interventions: int
    total_initial_aum: Decimal
    total_final_aum: Decimal
    aggregate_return_pct: float
    mean_sharpe_ratio: float
    mean_sortino_ratio: float
    worst_max_drawdown_pct: float
    regime_day_counts: dict[str, int]
    state_sha256: str
    latency_by_stage: dict[str, LatencyStats]
    segment_summaries: tuple[SegmentAggregate, ...]
    account_performances: tuple[AccountPerformance, ...]


def compute_account_performance(
    client: ClientProfile,
    portfolio: PortfolioState,
    nav_history: list[float],
    fill_count: int,
    risk_free_rate_annual: float = 0.042,
) -> AccountPerformance:
    """Compute institutional risk-return ratios from daily NAV time series."""
    navs = np.array(nav_history, dtype=np.float64)
    initial = float(client.initial_cash)
    final = float(navs[-1]) if navs.size > 0 else initial
    n_days = max(1, navs.size - 1)

    total_ret = (final / initial) - 1.0
    years = n_days / 252.0
    cagr = ((final / initial) ** (1.0 / max(years, 1e-6)) - 1.0) if final > 0 else -1.0

    daily_rets = np.diff(navs) / np.maximum(navs[:-1], 1e-9) if navs.size >= 2 else np.zeros(1)
    ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if daily_rets.size > 1 else 0.0

    rf_daily = risk_free_rate_annual / 252.0
    excess_daily = daily_rets - rf_daily
    mean_excess_ann = float(np.mean(excess_daily) * 252.0)
    sharpe = (mean_excess_ann / ann_vol) if ann_vol > 1e-8 else 0.0

    downside = np.minimum(0.0, excess_daily)
    downside_dev_ann = float(np.sqrt(np.mean(downside**2)) * np.sqrt(252.0))
    sortino = (mean_excess_ann / downside_dev_ann) if downside_dev_ann > 1e-8 else 0.0

    running_peak = np.maximum.accumulate(navs)
    drawdowns = (running_peak - navs) / np.maximum(running_peak, 1e-9)
    max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0
    calmar = (cagr / max_dd) if max_dd > 1e-6 else 0.0

    var_95 = float(-np.percentile(daily_rets, 5)) if daily_rets.size > 0 else 0.0
    tail = daily_rets[daily_rets <= -var_95]
    cvar_95 = float(-np.mean(tail)) if tail.size > 0 else var_95

    avg_nav = float(np.mean(navs)) if navs.size > 0 else initial
    ann_turnover = (
        (float(portfolio.cumulative_turnover_notional) / (2.0 * max(avg_nav, 1.0))) / max(years, 1e-6)
    )

    return AccountPerformance(
        client_id=client.client_id,
        segment=client.segment,
        initial_nav=client.initial_cash,
        final_nav=portfolio.last_nav,
        total_return_pct=round(total_ret * 100.0, 2),
        cagr_pct=round(cagr * 100.0, 2),
        annualized_vol_pct=round(ann_vol * 100.0, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        calmar_ratio=round(calmar, 3),
        var_95_daily_pct=round(var_95 * 100.0, 3),
        cvar_95_daily_pct=round(cvar_95 * 100.0, 3),
        total_fees_usd=portfolio.cumulative_fees,
        annualized_turnover_pct=round(ann_turnover * 100.0, 2),
        fill_count=fill_count,
    )
