"""Persistence helpers for reproducible dashboard backtests."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from quant.analytics import calculate_max_drawdown, calculate_sharpe, calculate_sortino
from quant.backtest.india_costs import COST_MODEL_VERSION
from quant.research.experiment import Experiment, ExperimentTracker, _sanitize_for_json


def _json_value(value: Any) -> Any:
    """Convert common config and metric values to strict JSON-compatible values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date, Path)):
        return str(value)
    if is_dataclass(value):
        return _json_value(asdict(cast(Any, value)))
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def calculate_run_metrics(results: dict[str, Any]) -> dict[str, float | int | None]:
    """Calculate the comparable metrics saved with each dashboard run."""
    equity = results.get("equity_curve")
    returns = results.get("returns")
    if not isinstance(equity, pd.Series) or not isinstance(returns, pd.Series):
        raise ValueError("Backtest results must include equity_curve and returns series")
    if len(equity) < 2 or len(returns) < 2:
        raise ValueError("Backtest results contain too few observations to report")

    start_equity = float(equity.iloc[0])
    end_equity = float(equity.iloc[-1])
    if not math.isfinite(start_equity) or start_equity <= 0 or not math.isfinite(end_equity):
        raise ValueError("Backtest equity values must be finite and start above zero")

    return {
        "total_return": end_equity / start_equity - 1.0,
        "sharpe_ratio": _json_value(calculate_sharpe(returns)),
        "sortino_ratio": _json_value(calculate_sortino(returns)),
        "max_drawdown": _json_value(calculate_max_drawdown(equity)),
        "num_trades": len(results.get("fills", [])),
        "observations": len(returns),
    }


def run_tracked_backtest(
    tracker: ExperimentTracker,
    *,
    name: str,
    strategy: str,
    dataset: str,
    symbols: list[str],
    start_date: date,
    end_date: date,
    config: dict[str, Any],
    run: Callable[[], dict[str, Any]],
    artifacts_root: str | Path = "reports/runs",
    parameters: dict[str, Any] | None = None,
    random_seed: int = 42,
    data_provider: str = "mock",
    data_fingerprint: str = "",
    initial_capital: float = 0.0,
    benchmark: str = "",
) -> tuple[Experiment, dict[str, Any]]:
    """Create a run record, execute a backtest, and persist immutable result artifacts."""
    stored_config = _json_value(_sanitize_for_json(config))
    merged_params = _json_value({"symbols": symbols, **(parameters or {})})
    experiment = tracker.create_experiment(
        name=name,
        strategy=strategy,
        dataset=dataset,
        parameters=merged_params,
        start_date=datetime.combine(start_date, datetime.min.time()),
        end_date=datetime.combine(end_date, datetime.min.time()),
        random_seed=random_seed,
        config=stored_config,
        data_provider=data_provider,
        data_fingerprint=data_fingerprint,
        cost_model_version=COST_MODEL_VERSION,
        initial_capital=initial_capital or float(stored_config.get("initial_capital", 0.0) or 0.0),
        benchmark=benchmark,
    )

    try:
        results = run()
        metrics = calculate_run_metrics(results)
        artifact_dir = Path(artifacts_root) / experiment.experiment_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        for key, filename in (("equity_curve", "equity_curve.csv"), ("returns", "returns.csv")):
            series = results[key]
            path = artifact_dir / filename
            series.rename(key).to_csv(path, index_label="date")
            tracker.add_artifact(experiment.experiment_id, key, str(path))

        fills = results.get("fills", [])
        fill_rows = []
        for fill in fills:
            side = getattr(fill, "side", "")
            fill_rows.append({
                "timestamp": getattr(fill, "timestamp", None),
                "symbol": getattr(fill, "symbol", ""),
                "side": getattr(side, "value", side),
                "quantity": getattr(fill, "quantity", None),
                "price": getattr(fill, "price", None),
                "commission": getattr(fill, "commission", None),
                "value": getattr(fill, "value", None),
            })
        fills_path = artifact_dir / "fills.csv"
        pd.DataFrame(fill_rows, columns=[
            "timestamp", "symbol", "side", "quantity", "price", "commission", "value",
        ]).to_csv(fills_path, index=False)
        tracker.add_artifact(experiment.experiment_id, "fills", str(fills_path))

        summary_path = artifact_dir / "summary.json"
        summary_path.write_text(json.dumps({
            "experiment_id": experiment.experiment_id,
            "name": name,
            "strategy": strategy,
            "dataset": dataset,
            "symbols": symbols,
            "parameters": merged_params,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "random_seed": random_seed,
            "git_commit": experiment.git_commit,
            "data_provider": data_provider,
            "data_fingerprint": data_fingerprint,
            "cost_model_version": COST_MODEL_VERSION,
            "python_version": experiment.python_version,
            "dependency_fingerprint": experiment.dependency_fingerprint,
            "config": stored_config,
            "metrics": metrics,
        }, indent=2, allow_nan=False), encoding="utf-8")
        tracker.add_artifact(experiment.experiment_id, "report", str(summary_path))

        tracker.update_experiment(experiment.experiment_id, metrics=metrics, status="completed")
        saved = tracker.get_experiment(experiment.experiment_id)
        if saved is None:
            raise RuntimeError("Run record disappeared after backtest completion")
        return saved, results
    except Exception as exc:
        tracker.update_experiment(
            experiment.experiment_id,
            status="failed",
            notes=f"{type(exc).__name__}: {exc}",
            reproducibility_status="failed",
        )
        raise
