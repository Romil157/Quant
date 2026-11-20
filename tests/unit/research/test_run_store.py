"""Tests for local dashboard backtest persistence."""
from datetime import date

import pandas as pd
import pytest

from quant.research.experiment import ExperimentTracker
from quant.research.run_store import run_tracked_backtest


def _result() -> dict:
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    return {
        "equity_curve": pd.Series([100_000.0, 101_000.0, 99_000.0, 102_000.0], index=dates),
        "returns": pd.Series([0.01, -0.0198, 0.0303], index=dates[1:]),
        "fills": [],
    }


def test_run_tracked_backtest_saves_results_and_artifacts(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.sqlite")

    experiment, results = run_tracked_backtest(
        tracker,
        name="Momentum run",
        strategy="momentum",
        dataset="mock: NIFTYBEES.NS",
        symbols=["NIFTYBEES.NS"],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 31),
        config={"provider": "mock", "construction_method": "equal_weight"},
        run=_result,
        artifacts_root=tmp_path / "runs",
    )

    assert experiment.status == "completed"
    assert experiment.config["provider"] == "mock"
    assert experiment.metrics["total_return"] == pytest.approx(0.02)
    assert len(results["equity_curve"]) == 4
    artifacts = {row["artifact_type"]: row["artifact_path"] for row in tracker.get_artifacts(experiment.experiment_id)}
    assert set(artifacts) == {"equity_curve", "returns", "fills", "report"}
    assert all((tmp_path / "runs" / experiment.experiment_id / name).exists() for name in (
        "equity_curve.csv", "returns.csv", "fills.csv", "summary.json",
    ))


def test_failed_backtest_is_recorded_without_artifacts(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.sqlite")

    def fail():
        raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider unavailable"):
        run_tracked_backtest(
            tracker,
            name="Failed run",
            strategy="momentum",
            dataset="mock: NIFTYBEES.NS",
            symbols=["NIFTYBEES.NS"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 31),
            config={"provider": "mock"},
            run=fail,
            artifacts_root=tmp_path / "runs",
        )

    failed = tracker.list_experiments(status="failed")
    assert len(failed) == 1
    assert "provider unavailable" in failed[0].notes
    assert tracker.get_artifacts(failed[0].experiment_id) == []


def test_invalid_backtest_result_is_failed(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.sqlite")

    with pytest.raises(ValueError, match="equity_curve and returns"):
        run_tracked_backtest(
            tracker,
            name="Malformed result",
            strategy="momentum",
            dataset="mock: NIFTYBEES.NS",
            symbols=["NIFTYBEES.NS"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 31),
            config={"provider": "mock"},
            run=lambda: {},
            artifacts_root=tmp_path / "runs",
        )

    assert tracker.list_experiments(status="failed")[0].status == "failed"
