"""Shared quantitative research service layer decoupling UI from engine internals."""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant.analytics import calculate_drawdown
from quant.backtest.engine import BacktestConfig, BacktestEngine
from quant.backtest.execution import ExecutionConfig
from quant.backtest.india_costs import COST_MODEL_VERSION, IndianCostConfig
from quant.backtest.types import Position
from quant.data import download_data
from quant.data.provenance import compute_dataframe_fingerprint
from quant.data.validation import run_full_validation_suite
from quant.paper.engine import PaperState
from quant.portfolio.construction import (
    ConstructionMethod,
    PortfolioConstraints,
    black_litterman,
    equal_weight,
    hierarchical_risk_parity,
    inverse_volatility,
    maximum_diversification,
    maximum_sharpe,
    mean_cvar_portfolio,
    minimum_variance,
    risk_parity,
    shrinkage_covariance,
)
from quant.research.experiment import Experiment, ExperimentTracker
from quant.research.run_store import run_tracked_backtest
from quant.risk.engine import RiskEngine, RiskLimits
from quant.risk.factors import StatisticalFactorRiskModel
from quant.strategies.builtins import create_strategy

DEFAULT_NSE_UNIVERSE: list[str] = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
]

DATA_ORIGIN_BADGES: dict[str, str] = {
    "historical": "HISTORICAL MARKET DATA",
    "simulated_backtest": "SIMULATED BACKTEST OUTPUT",
    "simulated_paper": "SIMULATED PAPER TRADING (NON-LIVE)",
    "synthetic": "SYNTHETIC / MOCK DATA",
}


def safe_resolve_artifact_path(
    artifact_path: str | Path,
    allowed_roots: list[Path] | None = None,
) -> Path | None:
    """Resolve an artifact path strictly within approved workspace subdirectories."""
    roots = allowed_roots or [Path("reports").resolve(), Path("data").resolve()]
    try:
        candidate = Path(artifact_path).resolve()
    except (OSError, RuntimeError):
        return None
    if not candidate.is_file():
        return None
    for root in roots:
        try:
            candidate.relative_to(root.resolve())
            return candidate
        except ValueError:
            continue
    return None


def _extract_close_matrix(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Align close price series across loaded symbol DataFrames."""
    series_map: dict[str, pd.Series] = {}
    for sym, df in data.items():
        if not df.empty and "close" in df.columns:
            series_map[sym] = df["close"].astype(float)
    if not series_map:
        return pd.DataFrame()
    return pd.DataFrame(series_map).dropna(how="all")


def load_and_validate_universe(
    symbols: list[str],
    start_date: date | str,
    end_date: date | str,
    *,
    provider: str = "mock",
) -> dict[str, Any]:
    """Load symbol OHLCV frames and run the deterministic data validation suite."""
    clean_symbols = [s.strip().upper() for s in symbols if s.strip()]
    if not clean_symbols:
        raise ValueError("At least one instrument symbol must be provided.")

    start_str = start_date.isoformat() if isinstance(start_date, date) else str(start_date)
    end_str = end_date.isoformat() if isinstance(end_date, date) else str(end_date)

    data = download_data(clean_symbols, start_str, end_str, provider=provider)
    validation_reports: dict[str, dict[str, Any]] = {}
    provenance_rows: list[dict[str, Any]] = []

    for sym, df in data.items():
        val_res = run_full_validation_suite(df)
        prov = df.attrs.get("provenance", {})
        check_rows = [
            {"severity": "ERROR", "message": msg} for msg in val_res.errors
        ] + [
            {"severity": "WARNING", "message": msg} for msg in val_res.warnings
        ]
        if not check_rows:
            check_rows = [{"severity": "PASS", "message": "All 8 OHLCV integrity checks passed."}]
        validation_reports[sym] = {
            "is_valid": bool(val_res.is_valid),
            "error_count": len(val_res.errors),
            "warning_count": len(val_res.warnings),
            "metrics": dict(val_res.metrics),
            "checks": check_rows,
        }
        provenance_rows.append(
            {
                "symbol": sym,
                "provider": prov.get("provider", provider),
                "exchange": prov.get("exchange", "NSE"),
                "rows": len(df),
                "start": str(df.index.min()) if not df.empty else "",
                "end": str(df.index.max()) if not df.empty else "",
                "adjustment_mode": prov.get("adjustment_mode", "raw"),
                "is_synthetic": bool(prov.get("is_synthetic", provider == "mock")),
                "fingerprint_sha256": str(prov.get("fingerprint_sha256", ""))[:16],
                "validation": "PASS" if val_res.is_valid else f"FAIL ({len(val_res.errors)})",
            }
        )

    hasher = hashlib.sha256()
    for sym in sorted(data.keys()):
        hasher.update(f"{sym}:{compute_dataframe_fingerprint(data[sym])};".encode())
    universe_fingerprint = hasher.hexdigest()
    return {
        "data": data,
        "validation_reports": validation_reports,
        "provenance": provenance_rows,
        "universe_fingerprint": universe_fingerprint,
        "origin_badge": DATA_ORIGIN_BADGES["synthetic"] if provider == "mock" else DATA_ORIGIN_BADGES["historical"],
    }


def run_strategy_preview(
    strategy_name: str,
    params: dict[str, Any],
    symbols: list[str],
    start_date: date | str,
    end_date: date | str,
    *,
    provider: str = "mock",
) -> dict[str, Any]:
    """Generate step-by-step historical signals for visual inspection in Strategy Studio."""
    universe = load_and_validate_universe(symbols, start_date, end_date, provider=provider)
    data: dict[str, pd.DataFrame] = universe["data"]
    strategy = create_strategy(strategy_name, **params)

    # Align timestamps cleanly without cross-symbol forward leakage
    common_index = sorted({ts for df in data.values() for ts in df.index})
    signal_rows: list[dict[str, Any]] = []
    panel_frames: dict[tuple[str, str], pd.Series] = {}
    for sym, df in data.items():
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                panel_frames[(sym, col)] = df[col]
    panel_df = pd.DataFrame(panel_frames).sort_index()

    for ts in common_index:
        up_to_ts = panel_df.loc[:ts]
        sig = strategy.generate_signals(up_to_ts, pd.Timestamp(ts).to_pydatetime())
        row = {"timestamp": ts}
        for sym in data:
            row[sym] = float(sig.get(sym, 0.0))
        signal_rows.append(row)

    signal_df = pd.DataFrame(signal_rows).set_index("timestamp") if signal_rows else pd.DataFrame()
    return {
        "signals": signal_df,
        "close_prices": _extract_close_matrix(data),
        "universe_fingerprint": universe["universe_fingerprint"],
        "origin_badge": universe["origin_badge"],
    }


def execute_tracked_backtest(
    tracker: ExperimentTracker,
    *,
    run_name: str,
    strategy_name: str,
    strategy_params: dict[str, Any],
    symbols: list[str],
    start_date: date,
    end_date: date,
    provider: str = "mock",
    initial_capital: float = 1_000_000.0,
    execution_timing: Literal["next_open", "same_close"] = "next_open",
    use_indian_costs: bool = True,
    commission_bps: float = 2.0,
    spread_bps: float = 2.0,
    slippage_bps: float = 3.0,
    construction_method: ConstructionMethod = ConstructionMethod.EQUAL_WEIGHT,
    long_only: bool = True,
    max_position: float = 0.25,
    max_gross_exposure: float = 1.0,
    rebalance_freq: str = "weekly",
    benchmark_symbol: str = "",
    random_seed: int = 42,
    artifacts_root: str | Path = "reports/runs",
) -> tuple[Experiment, dict[str, Any]]:
    """Run an end-to-end event-driven backtest and persist an immutable experiment record."""
    universe = load_and_validate_universe(symbols, start_date, end_date, provider=provider)
    data: dict[str, pd.DataFrame] = universe["data"]
    strategy = create_strategy(strategy_name, **strategy_params)

    exec_cfg = ExecutionConfig(
        use_indian_costs=use_indian_costs,
        commission_bps=0.0 if use_indian_costs else commission_bps,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        indian_cost_config=IndianCostConfig() if use_indian_costs else None,
    )
    constraints = PortfolioConstraints(
        long_only=long_only,
        max_position=max_position,
        max_gross_exposure=max_gross_exposure,
        max_net_exposure=1.0 if long_only else max_gross_exposure,
    )
    bt_config = BacktestConfig(
        initial_capital=initial_capital,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        execution=exec_cfg,
        execution_timing=execution_timing,
        construction_method=construction_method,
        portfolio_constraints=constraints,
        benchmark_symbols=[benchmark_symbol] if benchmark_symbol else [],
    )
    engine = BacktestEngine(bt_config)

    snapshot_config = {
        "strategy": strategy_name,
        "strategy_params": strategy_params,
        "symbols": list(data.keys()),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "provider": provider,
        "initial_capital": initial_capital,
        "execution_timing": execution_timing,
        "use_indian_costs": use_indian_costs,
        "commission_bps": commission_bps,
        "spread_bps": spread_bps,
        "slippage_bps": slippage_bps,
        "construction_method": construction_method.value,
        "constraints": asdict(constraints),
        "cost_model_version": COST_MODEL_VERSION if use_indian_costs else "custom_bps",
        "rebalance_freq": rebalance_freq,
        "random_seed": random_seed,
    }

    experiment, results = run_tracked_backtest(
        tracker,
        name=run_name,
        strategy=strategy_name,
        dataset=provider,
        symbols=list(data.keys()),
        start_date=start_date,
        end_date=end_date,
        config=snapshot_config,
        run=lambda: engine.run(data, strategy),
        artifacts_root=artifacts_root,
        parameters=strategy_params,
        random_seed=random_seed,
        data_provider=provider,
        data_fingerprint=universe["universe_fingerprint"],
        initial_capital=initial_capital,
        benchmark=benchmark_symbol,
    )
    results["final_positions"] = dict(engine.portfolio.positions)
    results["final_prices"] = dict(engine.current_prices)
    results["provenance"] = universe["provenance"]
    results["validation_reports"] = universe["validation_reports"]
    results["data_fingerprint"] = universe["universe_fingerprint"]
    results["asset_returns"] = _extract_close_matrix(data).pct_change().dropna()
    results["origin_badge"] = DATA_ORIGIN_BADGES["simulated_backtest"]
    return experiment, results


def optimize_universe_portfolio(
    data: dict[str, pd.DataFrame],
    method: ConstructionMethod,
    constraints: PortfolioConstraints,
    *,
    lookback_bars: int = 252,
) -> dict[str, Any]:
    """Optimize portfolio weights across loaded symbol DataFrames."""
    close_df = _extract_close_matrix(data)
    returns_df = close_df.pct_change().dropna().iloc[-lookback_bars:]
    if returns_df.shape[0] < 10 or returns_df.shape[1] < 2:
        raise ValueError("Portfolio optimization requires at least 2 symbols and 10 return observations.")

    exp_ret = returns_df.mean() * 252.0
    cov = shrinkage_covariance(returns_df) * 252.0

    if method == ConstructionMethod.EQUAL_WEIGHT:
        weights = equal_weight(exp_ret, constraints)
    elif method == ConstructionMethod.INVERSE_VOLATILITY:
        weights = inverse_volatility(returns_df, constraints)
    elif method == ConstructionMethod.MINIMUM_VARIANCE:
        weights = minimum_variance(cov, constraints)
    elif method == ConstructionMethod.MAXIMUM_SHARPE:
        weights = maximum_sharpe(exp_ret, cov, constraints=constraints)
    elif method == ConstructionMethod.HIERARCHICAL_RISK_PARITY:
        weights = hierarchical_risk_parity(cov, constraints)
    elif method == ConstructionMethod.RISK_PARITY:
        weights = risk_parity(cov, constraints)
    elif method == ConstructionMethod.MAXIMUM_DIVERSIFICATION:
        weights = maximum_diversification(cov, constraints)
    elif method == ConstructionMethod.MEAN_CVAR:
        weights = mean_cvar_portfolio(returns_df, constraints=constraints)
    elif method == ConstructionMethod.BLACK_LITTERMAN:
        n_assets = len(returns_df.columns)
        mkt_w = pd.Series(1.0 / n_assets, index=returns_df.columns)
        weights = black_litterman(cov, mkt_w, np.eye(n_assets), exp_ret.to_numpy(), constraints=constraints)
    else:
        weights = equal_weight(exp_ret, constraints)

    w_arr = weights.reindex(cov.index).fillna(0.0).to_numpy(dtype=float)
    cov_arr = cov.to_numpy(dtype=float)
    port_var = float(w_arr @ cov_arr @ w_arr)
    port_vol = float(np.sqrt(max(port_var, 0.0)))
    mrc = cov_arr @ w_arr
    rc = pd.Series(
        (w_arr * mrc) / port_var if port_var > 1e-12 else np.zeros_like(w_arr),
        index=cov.index,
    )
    hhi = float(np.sum(w_arr ** 2))
    eff_n = (1.0 / hhi) if hhi > 1e-12 else 0.0

    return {
        "weights": weights,
        "risk_contributions": rc,
        "expected_annual_return": float(np.dot(w_arr, exp_ret.reindex(cov.index).fillna(0.0).to_numpy())),
        "expected_annual_vol": port_vol,
        "concentration_hhi": hhi,
        "effective_n": eff_n,
        "correlation": returns_df.corr(),
        "asset_returns": returns_df,
    }


def compute_portfolio_risk_report(
    equity_curve: pd.Series,
    returns: pd.Series,
    positions: dict[str, Position] | None = None,
    prices: dict[str, float] | None = None,
    asset_returns: pd.DataFrame | None = None,
    *,
    rolling_window: int = 21,
) -> dict[str, Any]:
    """Compute RiskMetrics, actual-weight factor attribution, stress tests, and rolling series."""
    pos_dict = positions or {}
    px_dict = prices or {}
    engine = RiskEngine(RiskLimits())
    metrics = engine.calculate_metrics(
        equity_curve,
        returns,
        pos_dict,
        px_dict,
        asset_returns=asset_returns,
    )
    stress_df = engine.run_stress_tests(equity_curve, returns, pos_dict, px_dict)

    factor_summary: dict[str, Any] = {}
    total_val = float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else 0.0
    if asset_returns is not None and asset_returns.shape[1] >= 2 and asset_returns.shape[0] >= 10:
        model = StatisticalFactorRiskModel(n_factors=min(3, asset_returns.shape[1] - 1))
        model.fit(asset_returns)
        actual_weights = {
            sym: (pos.market_value / total_val)
            for sym, pos in pos_dict.items()
            if total_val > 0 and sym in asset_returns.columns and abs(pos.market_value) > 0
        }
        w_series = (
            pd.Series(actual_weights)
            if actual_weights
            else pd.Series(1.0 / asset_returns.shape[1], index=asset_returns.columns)
        )
        decomp = model.decompose_risk(w_series)
        factor_summary = {
            "exposures": decomp.portfolio_factor_exposures.to_dict(),
            "factor_risk_contributions": decomp.factor_risk_contributions.to_dict(),
            "systematic_risk_pct": float(decomp.systematic_risk_pct),
            "idiosyncratic_risk_pct": float(decomp.idiosyncratic_risk_pct),
            "used_actual_weights": bool(actual_weights),
        }

    clean_rets = returns.dropna()
    roll_std = clean_rets.rolling(rolling_window).std()
    rolling_vol = roll_std * np.sqrt(252.0)
    rolling_sharpe = (clean_rets.rolling(rolling_window).mean() / roll_std.replace(0.0, np.nan)) * np.sqrt(252.0)
    return {
        "metrics": metrics,
        "stress_tests": stress_df,
        "factor_attribution": factor_summary,
        "drawdown_series": calculate_drawdown(equity_curve),
        "rolling_sharpe": rolling_sharpe.dropna(),
        "rolling_vol": rolling_vol.dropna(),
    }


def get_paper_trading_snapshot(
    db_path: str | Path = "data/paper/state.db",
    initial_capital: float = 100_000.0,
) -> dict[str, Any]:
    """Read current simulated paper-trading account state from SQLite."""
    state = PaperState(str(db_path), initial_capital=initial_capital)
    cash = state.get_cash()
    positions = state.get_all_positions()
    pos_value = sum(float(p["market_value"]) for p in positions.values())
    return {
        "is_simulated": True,
        "origin_badge": DATA_ORIGIN_BADGES["simulated_paper"],
        "cash": cash,
        "positions_value": pos_value,
        "total_equity": cash + pos_value,
        "positions": list(positions.values()),
        "orders": state.get_orders(limit=50),
        "fills": state.get_fills(limit=50),
        "snapshots": state.get_account_history(limit=100),
    }


def get_registry_overview(
    db_path: str | Path = "reports/experiments.db",
    limit: int = 50,
) -> dict[str, Any]:
    """Summarize stored experiments for Overview and Experiment Registry tabs."""
    tracker = ExperimentTracker(db_path=str(db_path))
    exps = tracker.list_experiments(limit=limit)
    completed = sum(1 for e in exps if e.status == "completed")
    failed = sum(1 for e in exps if e.status == "failed")
    running = sum(1 for e in exps if e.status == "running")
    comparison = tracker.compare_experiments([e.experiment_id for e in exps[:10]])
    return {
        "experiments": exps,
        "counts": {
            "total": len(exps),
            "completed": completed,
            "failed": failed,
            "running": running,
        },
        "comparison": comparison,
    }
