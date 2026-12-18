"""Immutable SQLite-backed experiment registry and reproducible runner."""
from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import subprocess
import sys
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from quant.backtest.india_costs import COST_MODEL_VERSION
from quant.data.provenance import compute_dataframe_fingerprint

if TYPE_CHECKING:
    from quant.backtest.engine import BacktestConfig

_SENSITIVE_KEY_TOKENS = ("password", "secret", "api_key", "token", "dsn")
_FINAL_STATUSES = frozenset({"completed", "failed"})
_VALID_STATUSES = frozenset({"running", "completed", "failed"})
_SCHEMA_VERSION = 2


class ImmutableExperimentError(ValueError):
    """Raised when attempting to mutate or delete a finalized experiment record."""


def _sanitize_for_json(value: Any, *, key_hint: str = "") -> Any:
    """Convert nested structures to canonical JSON while masking sensitive fields."""
    if key_hint and any(tok in key_hint.lower() for tok in _SENSITIVE_KEY_TOKENS):
        return "***"
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, Path)):
        return str(value)
    if is_dataclass(value):
        return _sanitize_for_json(asdict(cast(Any, value)))
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v, key_hint=str(k)) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, float) and (pd.isna(value) or value in (float("inf"), float("-inf"))):
        return None
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(_sanitize_for_json(value), sort_keys=True, allow_nan=False)


def _capture_git_state() -> tuple[str | None, bool]:
    """Capture current git HEAD SHA and dirty working-tree flag (best effort)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return sha or None, bool(dirty_out)
    except Exception:
        return None, False


def _capture_dependency_fingerprint() -> str:
    """Hash uv.lock (if present) or Python runtime version for env provenance."""
    lock_path = Path("uv.lock")
    if lock_path.exists():
        return hashlib.sha256(lock_path.read_bytes()).hexdigest()[:16]
    return hashlib.sha256(f"{sys.version}:{platform.platform()}".encode()).hexdigest()[:16]


def _file_sha256(path_str: str) -> str | None:
    p = Path(path_str)
    if p.is_file():
        return hashlib.sha256(p.read_bytes()).hexdigest()
    return None


@dataclass
class Experiment:
    """Experiment metadata and outcome record."""

    experiment_id: str
    name: str
    strategy: str
    dataset: str
    parameters: dict
    start_date: datetime
    end_date: datetime
    random_seed: int
    git_commit: str | None
    created_at: datetime
    status: str = "running"
    metrics: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    notes: str = ""
    strategy_version: str = "2.0.0"
    exchange: str = "NSE"
    data_provider: str = "mock"
    data_fingerprint: str = ""
    dataset_version: str = ""
    dirty_tree: bool = False
    python_version: str = ""
    dependency_fingerprint: str = ""
    cost_model_version: str = COST_MODEL_VERSION
    initial_capital: float = 0.0
    currency: str = "INR"
    benchmark: str = ""
    reproducibility_status: str = "reproducible"


class ExperimentTracker:
    """Append-only SQLite experiment registry with migrations and artifact hashes."""

    def __init__(self, db_path: str | Path = "data/metadata/experiments.sqlite"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema, WAL journal mode, indexes, and migrations."""
        with self._get_conn() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    parameters TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    random_seed INTEGER NOT NULL,
                    git_commit TEXT,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    metrics TEXT,
                    config TEXT,
                    notes TEXT
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiment_artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    artifact_sha256 TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id) ON DELETE CASCADE
                )
            """)

            # Migrate existing tables to v2 columns if needed
            exp_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()
            }
            v2_exp_columns = {
                "strategy_version": "TEXT DEFAULT '2.0.0'",
                "exchange": "TEXT DEFAULT 'NSE'",
                "data_provider": "TEXT DEFAULT 'mock'",
                "data_fingerprint": "TEXT DEFAULT ''",
                "dataset_version": "TEXT DEFAULT ''",
                "dirty_tree": "INTEGER DEFAULT 0",
                "python_version": "TEXT DEFAULT ''",
                "dependency_fingerprint": "TEXT DEFAULT ''",
                "cost_model_version": f"TEXT DEFAULT '{COST_MODEL_VERSION}'",
                "initial_capital": "REAL DEFAULT 0.0",
                "currency": "TEXT DEFAULT 'INR'",
                "benchmark": "TEXT DEFAULT ''",
                "reproducibility_status": "TEXT DEFAULT 'reproducible'",
            }
            for col_name, col_def in v2_exp_columns.items():
                if col_name not in exp_cols:
                    conn.execute(f"ALTER TABLE experiments ADD COLUMN {col_name} {col_def}")

            art_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(experiment_artifacts)").fetchall()
            }
            if "artifact_sha256" not in art_cols:
                conn.execute("ALTER TABLE experiment_artifacts ADD COLUMN artifact_sha256 TEXT")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_strategy ON experiments(strategy)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_date ON experiments(created_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_artifacts_experiment_id "
                "ON experiment_artifacts(experiment_id)"
            )
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            conn.commit()

    @contextmanager
    def _get_conn(self):
        """Get database connection with foreign keys and busy timeout enabled."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def create_experiment(
        self,
        name: str,
        strategy: str,
        dataset: str,
        parameters: dict,
        start_date: datetime,
        end_date: datetime,
        random_seed: int = 42,
        git_commit: str | None = None,
        config: dict | None = None,
        notes: str = "",
        *,
        strategy_version: str = "2.0.0",
        exchange: str = "NSE",
        data_provider: str = "mock",
        data_fingerprint: str = "",
        dataset_version: str = "",
        cost_model_version: str = COST_MODEL_VERSION,
        initial_capital: float = 0.0,
        currency: str = "INR",
        benchmark: str = "",
        reproducibility_status: str | None = None,
    ) -> Experiment:
        """Create a new experiment record with automatic provenance capture."""
        auto_sha, dirty = _capture_git_state()
        eff_git = git_commit if git_commit is not None else auto_sha
        py_ver = platform.python_version()
        dep_fp = _capture_dependency_fingerprint()
        sanitized_cfg = _sanitize_for_json(config or {})
        now = datetime.now(UTC)

        if reproducibility_status is None:
            repro = "reproducible" if data_fingerprint else "incomplete_data_fingerprint"
        else:
            repro = reproducibility_status

        for _ in range(5):
            experiment_id = uuid.uuid4().hex[:12]
            exp = Experiment(
                experiment_id=experiment_id,
                name=name,
                strategy=strategy,
                dataset=dataset,
                parameters=_sanitize_for_json(parameters),
                start_date=start_date,
                end_date=end_date,
                random_seed=random_seed,
                git_commit=eff_git,
                created_at=now,
                config=sanitized_cfg,
                notes=notes,
                strategy_version=strategy_version,
                exchange=exchange,
                data_provider=data_provider,
                data_fingerprint=data_fingerprint,
                dataset_version=dataset_version,
                dirty_tree=dirty,
                python_version=py_ver,
                dependency_fingerprint=dep_fp,
                cost_model_version=cost_model_version,
                initial_capital=initial_capital,
                currency=currency,
                benchmark=benchmark,
                reproducibility_status=repro,
            )
            try:
                with self._get_conn() as conn:
                    conn.execute(
                        """
                        INSERT INTO experiments (
                            experiment_id, name, strategy, dataset, parameters,
                            start_date, end_date, random_seed, git_commit,
                            created_at, status, metrics, config, notes,
                            strategy_version, exchange, data_provider, data_fingerprint,
                            dataset_version, dirty_tree, python_version,
                            dependency_fingerprint, cost_model_version, initial_capital,
                            currency, benchmark, reproducibility_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            exp.experiment_id,
                            exp.name,
                            exp.strategy,
                            exp.dataset,
                            _canonical_json(exp.parameters),
                            exp.start_date.isoformat(),
                            exp.end_date.isoformat(),
                            exp.random_seed,
                            exp.git_commit,
                            exp.created_at.isoformat(),
                            exp.status,
                            _canonical_json(exp.metrics),
                            _canonical_json(exp.config),
                            exp.notes,
                            exp.strategy_version,
                            exp.exchange,
                            exp.data_provider,
                            exp.data_fingerprint,
                            exp.dataset_version,
                            1 if exp.dirty_tree else 0,
                            exp.python_version,
                            exp.dependency_fingerprint,
                            exp.cost_model_version,
                            exp.initial_capital,
                            exp.currency,
                            exp.benchmark,
                            exp.reproducibility_status,
                        ),
                    )
                    conn.commit()
                return exp
            except sqlite3.IntegrityError:
                continue

        raise RuntimeError("Failed to allocate unique experiment_id after retries")

    ALLOWED_UPDATE_COLUMNS: set[str] = {"metrics", "status", "notes", "reproducibility_status"}

    def update_experiment(
        self,
        experiment_id: str,
        metrics: dict | None = None,
        status: str | None = None,
        notes: str | None = None,
        reproducibility_status: str | None = None,
    ) -> bool:
        """Finalize or update a running experiment (refuses mutating finalized records)."""
        if status is not None and status not in _VALID_STATUSES:
            raise ValueError(f"Invalid experiment status: {status!r}")

        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT status FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                return False
            if row["status"] in _FINAL_STATUSES:
                raise ImmutableExperimentError(
                    f"Experiment {experiment_id!r} is already {row['status']!r} and is immutable."
                )

            fields: list[str] = []
            params: list[Any] = []
            if metrics is not None and "metrics" in self.ALLOWED_UPDATE_COLUMNS:
                fields.append("metrics")
                params.append(_canonical_json(metrics))
            if status is not None and "status" in self.ALLOWED_UPDATE_COLUMNS:
                fields.append("status")
                params.append(status)
            if notes is not None and "notes" in self.ALLOWED_UPDATE_COLUMNS:
                fields.append("notes")
                params.append(notes)
            if reproducibility_status is not None and "reproducibility_status" in self.ALLOWED_UPDATE_COLUMNS:
                fields.append("reproducibility_status")
                params.append(reproducibility_status)

            if not fields:
                return False

            query = (
                f"UPDATE experiments SET {', '.join(f'{f} = ?' for f in fields)} "
                "WHERE experiment_id = ? AND status = 'running'"
            )
            params.append(experiment_id)
            cursor = conn.execute(query, params)
            conn.commit()
            return bool(cursor.rowcount > 0)

    def get_experiment(self, experiment_id: str) -> Experiment | None:
        """Get experiment by ID."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            return self._row_to_experiment(row) if row else None

    def list_experiments(
        self,
        strategy: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Experiment]:
        """List experiments with optional filters."""
        with self._get_conn() as conn:
            query = "SELECT * FROM experiments WHERE 1=1"
            params: list[str | int] = []

            if strategy:
                query += " AND strategy = ?"
                params.append(strategy)
            if status:
                query += " AND status = ?"
                params.append(status)

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.append(limit)
            params.append(offset)

            rows = conn.execute(query, params).fetchall()
            return [self._row_to_experiment(row) for row in rows]

    def get_best_experiments(
        self,
        metric: str = "sharpe_ratio",
        strategy: str | None = None,
        top_n: int = 10,
    ) -> list[Experiment]:
        """Get top completed experiments by metric across the entire registry."""
        with self._get_conn() as conn:
            query = "SELECT * FROM experiments WHERE status = 'completed'"
            params: list[str] = []
            if strategy:
                query += " AND strategy = ?"
                params.append(strategy)
            rows = conn.execute(query, params).fetchall()

        exps = [self._row_to_experiment(r) for r in rows]

        def get_metric(exp: Experiment) -> float:
            val = exp.metrics.get(metric)
            return float(val) if val is not None else -float("inf")

        return sorted(exps, key=get_metric, reverse=True)[:top_n]

    def compare_experiments(self, experiment_ids: list[str]) -> list[dict[str, Any]]:
        """Return side-by-side comparison rows for the requested experiment IDs."""
        comparison: list[dict[str, Any]] = []
        for eid in experiment_ids:
            exp = self.get_experiment(eid)
            if exp is None:
                continue
            comparison.append({
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "strategy": exp.strategy,
                "status": exp.status,
                "data_provider": exp.data_provider,
                "data_fingerprint": exp.data_fingerprint,
                "git_commit": exp.git_commit,
                "cost_model_version": exp.cost_model_version,
                "random_seed": exp.random_seed,
                "reproducibility_status": exp.reproducibility_status,
                **exp.metrics,
            })
        return comparison

    def add_artifact(
        self,
        experiment_id: str,
        artifact_type: str,
        artifact_path: str,
    ) -> int:
        """Record an artifact and its SHA-256 hash for a running experiment."""
        sha = _file_sha256(artifact_path)
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT status FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown experiment_id: {experiment_id!r}")
            if row["status"] in _FINAL_STATUSES:
                raise ImmutableExperimentError(
                    f"Cannot add artifacts to finalized experiment {experiment_id!r}."
                )
            cursor = conn.execute(
                """
                INSERT INTO experiment_artifacts (
                    experiment_id, artifact_type, artifact_path, artifact_sha256, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (experiment_id, artifact_type, artifact_path, sha, datetime.now(UTC).isoformat()),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def get_artifacts(self, experiment_id: str) -> list[dict]:
        """Get artifacts for an experiment."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_artifacts WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def _row_to_experiment(self, row: sqlite3.Row) -> Experiment:
        """Convert database row to Experiment object."""
        keys = set(row.keys())
        return Experiment(
            experiment_id=row["experiment_id"],
            name=row["name"],
            strategy=row["strategy"],
            dataset=row["dataset"],
            parameters=json.loads(row["parameters"]),
            start_date=datetime.fromisoformat(row["start_date"]),
            end_date=datetime.fromisoformat(row["end_date"]),
            random_seed=row["random_seed"],
            git_commit=row["git_commit"],
            created_at=datetime.fromisoformat(row["created_at"]),
            status=row["status"],
            metrics=json.loads(row["metrics"]) if row["metrics"] else {},
            config=json.loads(row["config"]) if row["config"] else {},
            notes=row["notes"] or "",
            strategy_version=row["strategy_version"] if "strategy_version" in keys else "2.0.0",
            exchange=row["exchange"] if "exchange" in keys else "NSE",
            data_provider=row["data_provider"] if "data_provider" in keys else "mock",
            data_fingerprint=row["data_fingerprint"] if "data_fingerprint" in keys else "",
            dataset_version=row["dataset_version"] if "dataset_version" in keys else "",
            dirty_tree=bool(row["dirty_tree"]) if "dirty_tree" in keys else False,
            python_version=row["python_version"] if "python_version" in keys else "",
            dependency_fingerprint=row["dependency_fingerprint"] if "dependency_fingerprint" in keys else "",
            cost_model_version=row["cost_model_version"] if "cost_model_version" in keys else COST_MODEL_VERSION,
            initial_capital=float(row["initial_capital"]) if "initial_capital" in keys and row["initial_capital"] is not None else 0.0,
            currency=row["currency"] if "currency" in keys else "INR",
            benchmark=row["benchmark"] if "benchmark" in keys else "",
            reproducibility_status=row["reproducibility_status"] if "reproducibility_status" in keys else "reproducible",
        )

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an unfinalized (running) experiment; finalized records are immutable."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT status FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                return False
            if row["status"] in _FINAL_STATUSES:
                raise ImmutableExperimentError(
                    f"Cannot delete finalized experiment {experiment_id!r} ({row['status']})."
                )
            conn.execute("DELETE FROM experiment_artifacts WHERE experiment_id = ?", (experiment_id,))
            cursor = conn.execute("DELETE FROM experiments WHERE experiment_id = ?", (experiment_id,))
            conn.commit()
            return bool(cursor.rowcount > 0)


def compute_universe_fingerprint(data: dict[str, pd.DataFrame]) -> str:
    """Compute a deterministic SHA-256 fingerprint across a multi-symbol dataset dict."""
    hasher = hashlib.sha256()
    for sym in sorted(data):
        hasher.update(sym.encode("utf-8"))
        hasher.update(compute_dataframe_fingerprint(data[sym]).encode("utf-8"))
    return hasher.hexdigest()


class ExperimentRunner:
    """High-level experiment runner with full provenance capture and replay."""

    def __init__(
        self,
        tracker: ExperimentTracker,
        backtest_config: BacktestConfig,
    ):
        self.tracker = tracker
        self.backtest_config = backtest_config

    def run_experiment(
        self,
        name: str,
        strategy_name: str,
        dataset: str,
        parameters: dict,
        data: dict[str, pd.DataFrame],
        strategy_factory,
        random_seed: int = 42,
        git_commit: str | None = None,
        config: dict | None = None,
        notes: str = "",
        *,
        data_provider: str = "mock",
        exchange: str = "NSE",
    ) -> Experiment:
        """Run a complete experiment with immutable tracking and full config snapshot."""
        start_date, end_date = self._get_date_range(data)
        data_fp = compute_universe_fingerprint(data)

        merged_config = _sanitize_for_json({
            "backtest_config": self.backtest_config,
            **(config or {}),
        })

        exp = self.tracker.create_experiment(
            name=name,
            strategy=strategy_name,
            dataset=dataset,
            parameters=parameters,
            start_date=start_date,
            end_date=end_date,
            random_seed=random_seed,
            git_commit=git_commit,
            config=merged_config,
            notes=notes,
            exchange=exchange,
            data_provider=data_provider,
            data_fingerprint=data_fp,
            initial_capital=self.backtest_config.initial_capital,
            reproducibility_status="reproducible" if data else "unreproducible_empty_data",
        )

        try:
            strategy = strategy_factory(parameters)
            from quant.backtest.engine import BacktestEngine

            engine = BacktestEngine(self.backtest_config)
            engine.execution.rng = __import__("numpy").random.default_rng(random_seed)
            engine.set_strategy(strategy)
            results = engine.run(data)

            metrics = self._calculate_metrics(results)

            # Save artifacts before finalizing status to keep finalized experiments immutable
            self._save_artifacts(exp.experiment_id, results)
            self.tracker.update_experiment(
                exp.experiment_id,
                metrics=metrics,
                status="completed",
            )

            result = self.tracker.get_experiment(exp.experiment_id)
            if result is None:
                raise RuntimeError(f"Experiment {exp.experiment_id} not found after creation")
            return result

        except Exception as e:
            self.tracker.update_experiment(
                exp.experiment_id,
                status="failed",
                notes=f"{type(e).__name__}: {e}",
                reproducibility_status="failed",
            )
            raise

    def replay(
        self,
        experiment_id: str,
        *,
        data: dict[str, pd.DataFrame],
        strategy_factory,
        strict_data_match: bool = True,
    ) -> Experiment:
        """Replay a recorded experiment, verifying data fingerprint parity."""
        orig = self.tracker.get_experiment(experiment_id)
        if orig is None:
            raise ValueError(f"Experiment {experiment_id!r} not found")

        replay_fp = compute_universe_fingerprint(data)
        if strict_data_match and orig.data_fingerprint and replay_fp != orig.data_fingerprint:
            raise ValueError(
                f"Data fingerprint mismatch during replay of {experiment_id!r}: "
                f"expected {orig.data_fingerprint}, got {replay_fp}"
            )

        return self.run_experiment(
            name=f"{orig.name} (replay {orig.experiment_id})",
            strategy_name=orig.strategy,
            dataset=orig.dataset,
            parameters=orig.parameters,
            data=data,
            strategy_factory=strategy_factory,
            random_seed=orig.random_seed,
            config=orig.config,
            notes=f"Replay of {orig.experiment_id}",
            data_provider=orig.data_provider,
            exchange=orig.exchange,
        )

    def _get_date_range(self, data: dict[str, pd.DataFrame]) -> tuple[datetime, datetime]:
        """Extract date range from data."""
        all_dates: list[Any] = []
        for df in data.values():
            all_dates.extend(df.index.tolist())

        if not all_dates:
            now = datetime.now(UTC)
            return now, now

        all_dates = sorted(all_dates)
        return pd.Timestamp(all_dates[0]).to_pydatetime(), pd.Timestamp(all_dates[-1]).to_pydatetime()

    def _calculate_metrics(self, results: dict) -> dict:
        """Calculate standard metrics from backtest results."""
        returns = results.get("returns")
        equity = results.get("equity_curve")

        if returns is None or len(returns) < 2:
            return {}

        from quant.analytics import (
            calculate_calmar,
            calculate_max_drawdown,
            calculate_sharpe,
            calculate_sortino,
        )

        total_return = float(results.get("total_return", 0.0))
        sharpe = float(calculate_sharpe(returns))
        max_dd = float(calculate_max_drawdown(equity)) if equity is not None and len(equity) > 0 else 0.0
        sortino = float(calculate_sortino(returns))
        calmar = float(calculate_calmar(returns, max_dd))

        return {
            "total_return": total_return,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown": max_dd,
            "num_trades": len(results.get("fills", [])),
            "win_rate": float((returns > 0).mean()) if len(returns) > 0 else 0.0,
        }

    def _save_artifacts(self, experiment_id: str, results: dict) -> None:
        """Save artifacts as Parquet files."""
        artifact_dir = Path("reports/experiments") / experiment_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        equity = results.get("equity_curve")
        if equity is not None:
            path = artifact_dir / "equity_curve.parquet"
            equity.to_frame("equity").to_parquet(path)
            self.tracker.add_artifact(experiment_id, "equity_curve", str(path))

        returns = results.get("returns")
        if returns is not None:
            path = artifact_dir / "returns.parquet"
            returns.to_frame("returns").to_parquet(path)
            self.tracker.add_artifact(experiment_id, "returns", str(path))

        fills = results.get("fills")
        if fills:
            path = artifact_dir / "fills.parquet"
            pd.DataFrame([
                {
                    "order_id": f.order_id,
                    "symbol": f.symbol,
                    "side": f.side.value,
                    "quantity": f.quantity,
                    "price": f.price,
                    "timestamp": f.timestamp,
                    "commission": f.commission,
                }
                for f in fills
            ]).to_parquet(path)
            self.tracker.add_artifact(experiment_id, "fills", str(path))

        acct = results.get("account_history")
        if acct:
            path = artifact_dir / "account_history.parquet"
            pd.DataFrame([
                {
                    "timestamp": a.timestamp,
                    "cash": a.cash,
                    "total_value": a.total_value,
                    "gross_exposure": a.gross_exposure,
                    "net_exposure": a.net_exposure,
                }
                for a in acct
            ]).to_parquet(path)
            self.tracker.add_artifact(experiment_id, "account_history", str(path))
