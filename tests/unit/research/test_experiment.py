"""Unit tests for experiment tracking."""
import os
import tempfile
from datetime import datetime

from quant.research.experiment import (
    ExperimentTracker,
)


def test_experiment_creation():
    """Test experiment creation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_experiments.sqlite")
        tracker = ExperimentTracker(db_path)

        exp = tracker.create_experiment(
            name="Test Experiment",
            strategy="MomentumStrategy",
            dataset="SP500",
            parameters={"lookback": 20, "top_n": 10},
            start_date=datetime(2023, 1, 1),
            end_date=datetime(2023, 12, 31),
            random_seed=42,
        )

        assert exp.experiment_id is not None
        assert exp.name == "Test Experiment"
        assert exp.strategy == "MomentumStrategy"
        assert exp.parameters["lookback"] == 20
        assert exp.status == "running"


def test_experiment_update():
    """Test experiment update."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_experiments.sqlite")
        tracker = ExperimentTracker(db_path)

        exp = tracker.create_experiment(
            name="Test",
            strategy="TestStrategy",
            dataset="TestData",
            parameters={},
            start_date=datetime(2023, 1, 1),
            end_date=datetime(2023, 12, 31),
        )

        # Update with metrics
        success = tracker.update_experiment(
            exp.experiment_id,
            metrics={"sharpe_ratio": 1.5, "total_return": 0.2},
            status="completed",
        )

        assert success

        # Retrieve and verify
        updated = tracker.get_experiment(exp.experiment_id)
        assert updated.status == "completed"
        assert updated.metrics["sharpe_ratio"] == 1.5
        assert updated.metrics["total_return"] == 0.2


def test_list_experiments():
    """Test listing experiments."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_experiments.sqlite")
        tracker = ExperimentTracker(db_path)

        # Create multiple experiments
        for i in range(3):
            tracker.create_experiment(
                name=f"Exp {i}",
                strategy="Momentum" if i % 2 == 0 else "MeanReversion",
                dataset="SP500",
                parameters={"param": i},
                start_date=datetime(2023, 1, 1),
                end_date=datetime(2023, 12, 31),
            )

        # List all
        all_exps = tracker.list_experiments()
        assert len(all_exps) == 3

        # Filter by strategy
        momentum = tracker.list_experiments(strategy="Momentum")
        assert len(momentum) == 2

        meanrev = tracker.list_experiments(strategy="MeanReversion")
        assert len(meanrev) == 1


def test_experiment_artifacts():
    """Test experiment artifacts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_experiments.sqlite")
        tracker = ExperimentTracker(db_path)

        exp = tracker.create_experiment(
            name="Test",
            strategy="TestStrategy",
            dataset="TestData",
            parameters={},
            start_date=datetime(2023, 1, 1),
            end_date=datetime(2023, 12, 31),
        )

        # Add artifact
        artifact_id = tracker.add_artifact(
            exp.experiment_id,
            "equity_curve",
            "/path/to/equity.parquet",
        )

        assert artifact_id > 0

        # Get artifacts
        artifacts = tracker.get_artifacts(exp.experiment_id)
        assert len(artifacts) == 1
        assert artifacts[0]['artifact_type'] == "equity_curve"
        assert artifacts[0]['artifact_path'] == "/path/to/equity.parquet"


def test_best_experiments():
    """Test getting best experiments by metric."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_experiments.sqlite")
        tracker = ExperimentTracker(db_path)

        for i in range(5):
            exp = tracker.create_experiment(
                name=f"Exp {i}",
                strategy="Momentum",
                dataset="SP500",
                parameters={"lookback": 10 + i * 10},
                start_date=datetime(2023, 1, 1),
                end_date=datetime(2023, 12, 31),
            )

            # Add varying metrics
            tracker.update_experiment(
                exp.experiment_id,
                metrics={"sharpe_ratio": 0.5 + i * 0.2, "total_return": 0.1 + i * 0.05},
                status="completed",
            )

        # Get top 3 by Sharpe
        best = tracker.get_best_experiments(metric="sharpe_ratio", top_n=3)
        assert len(best) == 3

        # Should be sorted descending
        assert best[0].metrics["sharpe_ratio"] > best[1].metrics["sharpe_ratio"]
        assert best[1].metrics["sharpe_ratio"] > best[2].metrics["sharpe_ratio"]


def test_delete_experiment():
    """Test experiment deletion."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_experiments.sqlite")
        tracker = ExperimentTracker(db_path)

        exp = tracker.create_experiment(
            name="Test",
            strategy="TestStrategy",
            dataset="TestData",
            parameters={},
            start_date=datetime(2023, 1, 1),
            end_date=datetime(2023, 12, 31),
        )

        # Add artifact
        tracker.add_artifact(exp.experiment_id, "test", "/path")

        # Delete
        deleted = tracker.delete_experiment(exp.experiment_id)
        assert deleted

        # Verify deleted
        retrieved = tracker.get_experiment(exp.experiment_id)
        assert retrieved is None

        # Artifacts should also be deleted
        artifacts = tracker.get_artifacts(exp.experiment_id)
        assert len(artifacts) == 0


def test_completed_experiment_is_immutable_and_secrets_redacted(tmp_path):
    """Finalized experiments cannot be overwritten or deleted, and secrets are redacted."""
    import pytest

    from quant.research.experiment import ImmutableExperimentError

    db_path = tmp_path / "immutable.sqlite"
    tracker = ExperimentTracker(db_path)

    exp = tracker.create_experiment(
        name="Immutable Run",
        strategy="momentum",
        dataset="mock",
        parameters={"lookback": 20},
        start_date=datetime(2024, 1, 1),
        end_date=datetime(2024, 3, 1),
        config={"api_key": "super-secret-value", "provider": "mock"},
        data_fingerprint="abc123",
    )
    assert exp.config["api_key"] == "***"
    assert exp.reproducibility_status == "reproducible"

    tracker.update_experiment(exp.experiment_id, metrics={"sharpe_ratio": 1.2}, status="completed")

    with pytest.raises(ImmutableExperimentError):
        tracker.update_experiment(exp.experiment_id, metrics={"sharpe_ratio": 9.9})

    with pytest.raises(ImmutableExperimentError):
        tracker.delete_experiment(exp.experiment_id)


def test_experiment_runner_replay_and_fingerprint_guard(tmp_path):
    """ExperimentRunner records full provenance and verifies data fingerprint on replay."""
    import pytest

    from quant.backtest.engine import BacktestConfig
    from quant.backtest.execution import ExecutionConfig
    from quant.data import download_data
    from quant.research.experiment import ExperimentRunner
    from quant.strategies import create_strategy

    tracker = ExperimentTracker(tmp_path / "runner.sqlite")
    runner = ExperimentRunner(
        tracker,
        BacktestConfig(
            initial_capital=100_000.0,
            execution=ExecutionConfig(use_indian_costs=False, commission_bps=0.0, spread_bps=0.0, slippage_bps=0.0),
        ),
    )
    data = download_data(["NIFTYBEES.NS"], "2024-01-01", "2024-03-31", provider="mock")

    exp = runner.run_experiment(
        name="Baseline BH",
        strategy_name="buy_and_hold",
        dataset="mock:NIFTYBEES.NS",
        parameters={},
        data=data,
        strategy_factory=lambda p: create_strategy("buy_and_hold", **p),
        random_seed=42,
    )
    assert exp.status == "completed"
    assert len(exp.data_fingerprint) == 64

    replayed = runner.replay(
        exp.experiment_id,
        data=data,
        strategy_factory=lambda p: create_strategy("buy_and_hold", **p),
    )
    assert replayed.metrics["total_return"] == pytest.approx(exp.metrics["total_return"])

    # Mutating data must fail strict replay check
    tampered = {"NIFTYBEES.NS": data["NIFTYBEES.NS"].copy()}
    tampered["NIFTYBEES.NS"].iloc[0, tampered["NIFTYBEES.NS"].columns.get_loc("close")] *= 1.5
    with pytest.raises(ValueError, match="Data fingerprint mismatch"):
        runner.replay(
            exp.experiment_id,
            data=tampered,
            strategy_factory=lambda p: create_strategy("buy_and_hold", **p),
        )
