"""End-to-end deterministic replay, CLI integration, and performance SLA tests."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from src.main import cli, run_simulation


def test_deterministic_replay_identical_sha256() -> None:
    """Two independent runs with identical seed must produce bit-for-bit identical states."""
    rep_a = run_simulation(num_accounts=15, trading_days=126, seed=2026)
    rep_b = run_simulation(num_accounts=15, trading_days=126, seed=2026)
    rep_c = run_simulation(num_accounts=15, trading_days=126, seed=9999)

    assert rep_a.state_sha256 == rep_b.state_sha256
    assert rep_a.total_final_aum == rep_b.total_final_aum
    assert rep_a.total_fills == rep_b.total_fills
    assert rep_a.state_sha256 != rep_c.state_sha256


def test_full_scale_50_accounts_504_days_zero_breaches_and_sla() -> None:
    """Full 50 accounts x 504 trading days benchmark: 0 breaches and well within 3-minute SLA."""
    report = run_simulation(num_accounts=50, trading_days=504, seed=2026)

    assert report.num_accounts == 50
    assert report.trading_days == 504
    assert report.total_compliance_violations == 0
    assert report.total_unsuitable_trades == 0
    assert report.total_negative_cash_events == 0
    assert report.total_ledger_parity_failures == 0
    assert report.total_fills > 5000
    assert report.wall_time_seconds < 120.0

    # Verify latency telemetry ordering invariants
    for stage, stats in report.latency_by_stage.items():
        assert stats.count > 0, f"Empty stage {stage}"
        assert 0.0 <= stats.p50_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms


def test_cli_run_with_json_and_jsonl_telemetry(tmp_path: Path) -> None:
    """Verify CLI produces valid exit code, JSON report, and structured JSONL logs."""
    json_out = tmp_path / "report.json"
    log_out = tmp_path / "events.jsonl"

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "run",
            "--accounts",
            "5",
            "--days",
            "20",
            "--seed",
            "2026",
            "--json-out",
            str(json_out),
            "--log-file",
            str(log_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Compliance Violations : 0" in res.output
    assert json_out.exists()
    assert log_out.exists()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["num_accounts"] == 5
    assert payload["total_compliance_violations"] == 0
    assert len(payload["account_performances"]) == 5

    log_lines = [line for line in log_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(log_lines) >= 2
    first_event = json.loads(log_lines[0])
    assert "timestamp" in first_event
    assert "market_regime" in first_event
