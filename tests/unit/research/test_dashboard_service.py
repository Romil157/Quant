"""Stage 9 tests for research service facade and 8-workspace dashboard."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from quant.backtest.types import Position
from quant.portfolio.construction import ConstructionMethod, PortfolioConstraints
from quant.research.experiment import ExperimentTracker
from quant.research.service import (
    DEFAULT_NSE_UNIVERSE,
    compute_portfolio_risk_report,
    execute_tracked_backtest,
    get_paper_trading_snapshot,
    get_registry_overview,
    load_and_validate_universe,
    optimize_universe_portfolio,
    run_strategy_preview,
    safe_resolve_artifact_path,
)


def test_safe_resolve_artifact_path_blocks_traversal(tmp_path: Path) -> None:
    """Artifact resolution rejects paths outside approved directories."""
    allowed = tmp_path / "reports"
    allowed.mkdir()
    ok_file = allowed / "run_1" / "equity.json"
    ok_file.parent.mkdir(parents=True)
    ok_file.write_text("{}", encoding="utf-8")

    outside = tmp_path / "secrets.txt"
    outside.write_text("secret", encoding="utf-8")

    assert safe_resolve_artifact_path(ok_file, allowed_roots=[allowed]) == ok_file.resolve()
    assert safe_resolve_artifact_path(outside, allowed_roots=[allowed]) is None
    assert safe_resolve_artifact_path(allowed / ".." / "secrets.txt", allowed_roots=[allowed]) is None


def test_service_data_strategy_backtest_portfolio_and_risk(tmp_path: Path) -> None:
    """End-to-end service layer executes validation, backtest, optimization, and risk attribution."""
    start_dt = date(2024, 1, 1)
    end_dt = date(2024, 7, 1)
    symbols = DEFAULT_NSE_UNIVERSE[:3]

    universe = load_and_validate_universe(symbols, start_dt, end_dt, provider="mock")
    assert universe["universe_fingerprint"]
    assert "SYNTHETIC" in universe["origin_badge"]
    assert len(universe["provenance"]) == 3

    preview = run_strategy_preview("momentum", {"lookback": 10}, symbols[:2], start_dt, end_dt, provider="mock")
    assert not preview["signals"].empty

    tracker = ExperimentTracker(db_path=str(tmp_path / "exp.db"))
    exp, res = execute_tracked_backtest(
        tracker,
        run_name="svc_test",
        strategy_name="momentum",
        strategy_params={"lookback": 15, "rebalance_freq": 5},
        symbols=symbols,
        start_date=start_dt,
        end_date=end_dt,
        provider="mock",
        initial_capital=500_000.0,
        use_indian_costs=False,
        commission_bps=12.5,
        execution_timing="next_open",
        max_position=1.0,
        artifacts_root=tmp_path / "runs",
    )
    assert exp.status == "completed"
    assert exp.data_fingerprint == universe["universe_fingerprint"]
    assert "SIMULATED BACKTEST" in res["origin_badge"]

    opt = optimize_universe_portfolio(
        universe["data"],
        ConstructionMethod.RISK_PARITY,
        PortfolioConstraints(long_only=True, max_position=0.6),
    )
    assert float(opt["weights"].sum()) == pytest.approx(1.0, abs=1e-4)
    assert opt["effective_n"] >= 1.0

    # Actual non-equal weights should be respected in factor attribution
    eq = res["equity_curve"]
    rets = res["returns"]
    end_val = float(eq.iloc[-1])
    fake_pos = {
        symbols[0]: Position(symbol=symbols[0], quantity=100, avg_price=100.0, market_value=0.7 * end_val),
        symbols[1]: Position(symbol=symbols[1], quantity=50, avg_price=100.0, market_value=0.2 * end_val),
    }
    risk = compute_portfolio_risk_report(
        eq,
        rets,
        positions=fake_pos,
        prices={symbols[0]: 100.0, symbols[1]: 100.0},
        asset_returns=res["asset_returns"],
    )
    assert risk["factor_attribution"]["used_actual_weights"] is True
    assert not risk["stress_tests"].empty

    overview = get_registry_overview(db_path=str(tmp_path / "exp.db"))
    assert overview["counts"]["completed"] == 1

    paper_snap = get_paper_trading_snapshot(db_path=str(tmp_path / "paper.db"), initial_capital=100_000.0)
    assert paper_snap["is_simulated"] is True
    assert paper_snap["cash"] == pytest.approx(100_000.0)


def test_dashboard_overview_renders_without_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Streamlit AppTest boots dashboard/app.py cleanly on the Overview workspace."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    app_path = Path(__file__).resolve().parents[3] / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    # Sidebar lists all 8 required workspaces
    assert len(at.sidebar.radio) == 1
    assert len(at.sidebar.radio[0].options) == 8
