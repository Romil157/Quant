"""AegisQuant V2 Institutional Quantitative Research Workbench (NSE / BSE)."""
from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quant.backtest.india_costs import COST_MODEL_VERSION
from quant.paper.engine import PaperConfig, PaperEngine
from quant.portfolio.construction import ConstructionMethod, PortfolioConstraints
from quant.research.experiment import ExperimentTracker
from quant.research.service import (
    DATA_ORIGIN_BADGES,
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
from quant.strategies.builtins import STRATEGY_REGISTRY, create_strategy

st.set_page_config(
    page_title="AegisQuant V2 | India Quant Research Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

WORKSPACES = [
    "A. Overview",
    "B. Data Workbench",
    "C. Strategy Studio",
    "D. Backtesting Lab",
    "E. Portfolio Lab",
    "F. Risk Analytics",
    "G. Paper Trading",
    "H. Experiment Registry",
]

PLOT_TEMPLATE = "plotly_dark"
PLOT_BG = "#0d1321"
SURFACE_BG = "#131b2e"
ACCENT_BLUE = "#3b82f6"


def apply_institutional_theme() -> None:
    """Apply restrained dark graphite/navy CSS styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PLOT_BG};
            color: #e2e8f0;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #090e1a;
            border-right: 1px solid #1e293b;
        }}
        div[data-testid="stMetric"] {{
            background-color: {SURFACE_BG};
            border: 1px solid #1e293b;
            border-radius: 6px;
            padding: 12px 14px;
            font-variant-numeric: tabular-nums;
        }}
        .origin-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            background-color: #1e293b;
            color: #93c5fd;
            border: 1px solid #3b82f6;
            margin-bottom: 0.6rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_origin_badge(label: str) -> None:
    st.markdown(f'<span class="origin-badge">{label}</span>', unsafe_allow_html=True)


def _parse_symbols(raw: str) -> list[str]:
    return [s.strip().upper() for s in raw.replace("\n", ",").split(",") if s.strip()]


def _strategy_param_controls(strategy_name: str, key_prefix: str = "bt") -> dict[str, Any]:
    """Render context-aware parameter inputs for the selected registered strategy."""
    if strategy_name in {"momentum", "macd_momentum"}:
        fast = st.number_input("Lookback / Fast Window", 2, 120, 20, key=f"{key_prefix}_lookback")
        rebal = st.number_input("Rebalance Bars", 1, 60, 5, key=f"{key_prefix}_rebal")
        return {"lookback": int(fast), "rebalance_freq": int(rebal)} if strategy_name == "momentum" else {}
    if strategy_name in {"mean_reversion", "mean_reversion_signal"}:
        win = st.number_input("Mean Window", 5, 120, 20, key=f"{key_prefix}_mr_win")
        return {"window": int(win)}
    if strategy_name in {"breakout", "breakout_signal"}:
        win = st.number_input("Channel Window", 5, 120, 20, key=f"{key_prefix}_brk_win")
        return {"window": int(win)}
    return {}


def _style_fig(fig: go.Figure, title: str, log_y: bool = False) -> go.Figure:
    fig.update_layout(
        title=title,
        template=PLOT_TEMPLATE,
        paper_bgcolor=SURFACE_BG,
        plot_bgcolor=PLOT_BG,
        margin={"l": 40, "r": 20, "t": 45, "b": 35},
        hovermode="x unified",
    )
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def render_overview(db_path: str) -> None:
    st.header("Overview")
    st.caption("India Quantitative Research Workbench · NSE / BSE · Simulation Only (Live Trading Blocked)")
    _render_origin_badge("PLATFORM TELEMETRY · LOCAL SQLITE STATE")

    overview = get_registry_overview(db_path=db_path, limit=25)
    paper = get_paper_trading_snapshot()
    counts = overview["counts"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recorded Experiments", f"{counts['total']}")
    c2.metric("Completed Runs", f"{counts['completed']}")
    c3.metric("Paper Equity (INR)", f"₹{paper['total_equity']:,.2f}")
    c4.metric("India Cost Schedule", f"v{COST_MODEL_VERSION}")

    st.info(
        "Research Boundary: Backtesting, portfolio analytics, and paper trading are strictly simulated. "
        "Synthetic (`mock`) data never substitutes silently for real market data and is always labelled explicitly."
    )

    exps = overview["experiments"]
    if exps:
        rows = [
            {
                "ID": e.experiment_id,
                "Name": e.name,
                "Strategy": e.strategy,
                "Status": e.status,
                "Provider": e.data_provider,
                "Cost Version": e.cost_model_version,
                "Total Return": f"{(e.metrics.get('total_return') or 0.0) * 100:.2f}%",
                "Sharpe": f"{e.metrics.get('sharpe_ratio') or 0.0:.2f}",
                "Max DD": f"{(e.metrics.get('max_drawdown') or 0.0) * 100:.2f}%",
                "Reproducible": e.reproducibility_status,
            }
            for e in exps[:10]
        ]
        st.subheader("Recent Experiments")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.write("No experiments recorded yet. Run a backtest in Backtesting Lab to populate the immutable registry.")


def render_data_workbench() -> None:
    st.header("Data Workbench")
    _render_origin_badge("HISTORICAL VS SYNTHETIC DATA VALIDATION")

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        raw_syms = st.text_input("NSE / BSE Symbols", ", ".join(DEFAULT_NSE_UNIVERSE), key="dw_syms")
    with col2:
        provider = st.selectbox("Provider", ["mock", "bhavcopy", "parquet", "yfinance"], key="dw_prov")
    with col3:
        start_dt = st.date_input("Start Date", date.today() - timedelta(days=365), key="dw_start")
    with col4:
        end_dt = st.date_input("End Date", date.today(), key="dw_end")

    if st.button("Load & Validate Universe", type="primary", key="dw_load"):
        try:
            loaded = load_and_validate_universe(_parse_symbols(raw_syms), start_dt, end_dt, provider=provider)
            st.session_state["loaded_universe"] = loaded
        except Exception as exc:
            st.error(f"Data ingestion failed: {exc}")
            return

    loaded_dw: dict[str, Any] | None = st.session_state.get("loaded_universe")
    if not loaded_dw:
        st.info("Select a provider and symbols, then click **Load & Validate Universe**.")
        return

    _render_origin_badge(loaded_dw["origin_badge"])
    st.code(f"Universe Fingerprint (SHA-256): {loaded_dw['universe_fingerprint']}", language="text")

    st.subheader("Provenance & Validation Summary")
    st.dataframe(pd.DataFrame(loaded_dw["provenance"]), width="stretch", hide_index=True)

    data: dict[str, pd.DataFrame] = loaded_dw["data"]
    if data:
        selected_sym = st.selectbox("Inspect Symbol", list(data.keys()), key="dw_inspect")
        df = data[selected_sym]
        if not df.empty:
            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=df.index,
                    open=df["open"],
                    high=df["high"],
                    low=df["low"],
                    close=df["close"],
                    name=selected_sym,
                )
            )
            st.plotly_chart(_style_fig(fig, f"{selected_sym} OHLC History"), width="stretch")

        checks = loaded_dw["validation_reports"].get(selected_sym, {}).get("checks", [])
        if checks:
            st.subheader(f"Validation Checks: {selected_sym}")
            st.dataframe(pd.DataFrame(checks), width="stretch", hide_index=True)


def render_strategy_studio() -> None:
    st.header("Strategy Studio")
    _render_origin_badge("SIGNAL RESEARCH · BAR-SYNCHRONIZED GENERATION")

    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        strategy_name = st.selectbox("Strategy Registry", sorted(STRATEGY_REGISTRY.keys()), key="ss_strat")
        raw_syms = st.text_input("Universe", ", ".join(DEFAULT_NSE_UNIVERSE[:3]), key="ss_syms")
    with c2:
        provider = st.selectbox("Data Source", ["mock", "bhavcopy", "parquet", "yfinance"], key="ss_prov")
        params = _strategy_param_controls(strategy_name, key_prefix="ss")
    with c3:
        start_dt = st.date_input("Start Date", date.today() - timedelta(days=240), key="ss_start")
        end_dt = st.date_input("End Date", date.today(), key="ss_end")

    if st.button("Compute Strategy Signals", type="primary", key="ss_run"):
        try:
            preview = run_strategy_preview(
                strategy_name,
                params,
                _parse_symbols(raw_syms),
                start_dt,
                end_dt,
                provider=provider,
            )
            st.session_state["strategy_preview"] = preview
        except Exception as exc:
            st.error(f"Signal computation failed: {exc}")
            return

    preview_data: dict[str, Any] | None = st.session_state.get("strategy_preview")
    if preview_data and not preview_data["signals"].empty:
        _render_origin_badge(preview_data["origin_badge"])
        fig = px.line(preview_data["signals"], title="Generated Strategy Signals Over Time")
        st.plotly_chart(_style_fig(fig, "Historical Strategy Signals"), width="stretch")
        st.dataframe(preview_data["signals"].tail(20), width="stretch")


def render_backtesting_lab(tracker: ExperimentTracker) -> None:
    st.header("Backtesting Lab")
    _render_origin_badge(DATA_ORIGIN_BADGES["simulated_backtest"])

    replay_cfg = st.session_state.pop("replay_config", None)
    default_syms = ", ".join(replay_cfg.get("symbols", DEFAULT_NSE_UNIVERSE)) if replay_cfg else ", ".join(DEFAULT_NSE_UNIVERSE)

    c1, c2, c3 = st.columns(3)
    with c1:
        run_name = st.text_input("Run Name", value=f"research_{date.today().isoformat()}", key="bt_name")
        strategy_name = st.selectbox("Strategy", sorted(STRATEGY_REGISTRY.keys()), key="bt_strat")
        raw_syms = st.text_input("NSE / BSE Universe", default_syms, key="bt_syms")
        provider = st.selectbox("Provider", ["mock", "bhavcopy", "parquet", "yfinance"], key="bt_prov")
    with c2:
        start_dt = st.date_input("Start Date", date.today() - timedelta(days=365), key="bt_start")
        end_dt = st.date_input("End Date", date.today(), key="bt_end")
        initial_capital = st.number_input("Initial Capital (INR)", 50_000.0, 100_000_000.0, 1_000_000.0, step=50_000.0, key="bt_cap")
        execution_timing_choice = st.selectbox("Execution Timing", ["next_open", "same_close"], key="bt_timing")
        execution_timing: Literal["next_open", "same_close"] = (
            "next_open" if execution_timing_choice == "next_open" else "same_close"
        )
    with c3:
        construction_name = st.selectbox("Portfolio Construction", [m.value for m in ConstructionMethod], key="bt_constr")
        long_only = st.checkbox("Long-Only Cash Portfolio", value=True, key="bt_long_only")
        max_pos = st.slider("Max Single Position Weight", 0.05, 1.0, 0.25, 0.05, key="bt_max_pos")
        use_indian_costs = st.checkbox(f"India Statutory Cost Stack (v{COST_MODEL_VERSION})", value=True, key="bt_india_cost")
        commission_bps = st.slider("Flat Commission (bps, when India stack off)", 0.0, 50.0, 2.0, 0.5, disabled=use_indian_costs, key="bt_comm")
        spread_bps = st.slider("Bid-Ask Spread (bps)", 0.0, 30.0, 2.0, 0.5, key="bt_spread")
        slippage_bps = st.slider("Slippage (bps)", 0.0, 50.0, 3.0, 0.5, key="bt_slip")

    params = _strategy_param_controls(strategy_name, key_prefix="bt")

    if st.button("Execute Tracked Backtest", type="primary", key="bt_run"):
        try:
            exp, results = execute_tracked_backtest(
                tracker,
                run_name=run_name,
                strategy_name=strategy_name,
                strategy_params=params,
                symbols=_parse_symbols(raw_syms),
                start_date=start_dt,
                end_date=end_dt,
                provider=provider,
                initial_capital=float(initial_capital),
                execution_timing=execution_timing,
                use_indian_costs=use_indian_costs,
                commission_bps=float(commission_bps),
                spread_bps=float(spread_bps),
                slippage_bps=float(slippage_bps),
                construction_method=ConstructionMethod(construction_name),
                long_only=long_only,
                max_position=float(max_pos),
            )
            st.session_state["last_backtest"] = (exp, results)
            st.success(f"Experiment `{exp.experiment_id}` recorded immutably.")
        except Exception as exc:
            st.error(f"Backtest failed: {exc}")
            return

    latest = st.session_state.get("last_backtest")
    if not latest:
        return

    exp, results = latest
    equity: pd.Series = results["equity_curve"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ending Equity (INR)", f"₹{float(equity.iloc[-1]):,.2f}")
    m2.metric("Total Return", f"{(exp.metrics.get('total_return') or 0.0) * 100:.2f}%")
    m3.metric("Sharpe Ratio", f"{exp.metrics.get('sharpe_ratio') or 0.0:.2f}")
    m4.metric("Max Drawdown", f"{(exp.metrics.get('max_drawdown') or 0.0) * 100:.2f}%")

    log_y = st.checkbox("Log Equity Scale", value=False, key="bt_log_y")
    eq_fig = go.Figure()
    eq_fig.add_trace(go.Scatter(x=equity.index, y=equity.values, mode="lines", name="Simulated Equity", line={"color": ACCENT_BLUE}))
    st.plotly_chart(_style_fig(eq_fig, f"Equity Curve ({exp.strategy} · {execution_timing})", log_y=log_y), width="stretch")

    fills = results.get("fills", [])
    if fills:
        st.subheader("Executed Fill Ledger")
        fill_rows = [
            {
                "Timestamp": f.timestamp,
                "Symbol": f.symbol,
                "Side": f.side.value,
                "Qty": round(f.quantity, 4),
                "Price (INR)": round(f.price, 2),
                "Costs (INR)": round(f.commission, 2),
            }
            for f in fills[:100]
        ]
        st.dataframe(pd.DataFrame(fill_rows), width="stretch", hide_index=True)


def render_portfolio_lab() -> None:
    st.header("Portfolio Lab")
    _render_origin_badge("CONVEX & RISK-PARITY PORTFOLIO CONSTRUCTION")

    loaded_pl: dict[str, Any] | None = st.session_state.get("loaded_universe")
    if not loaded_pl:
        loaded_pl = load_and_validate_universe(DEFAULT_NSE_UNIVERSE, date.today() - timedelta(days=365), date.today(), provider="mock")
        st.info("Showing illustrative `mock` NSE universe. Load custom history in Data Workbench to replace.")

    c1, c2, c3 = st.columns(3)
    with c1:
        method_val = st.selectbox("Optimization Method", [m.value for m in ConstructionMethod], key="pl_method")
    with c2:
        long_only = st.checkbox("Long-Only", value=True, key="pl_long_only")
        max_wt = st.slider("Max Weight per Asset", 0.1, 1.0, 0.4, 0.05, key="pl_max_wt")
    with c3:
        max_gross = st.slider("Max Gross Exposure", 0.5, 2.0, 1.0, 0.1, key="pl_max_gross")

    constraints = PortfolioConstraints(
        long_only=long_only,
        max_position=float(max_wt),
        max_gross_exposure=1.0 if long_only else float(max_gross),
        max_net_exposure=1.0 if long_only else 0.5,
    )
    try:
        opt = optimize_universe_portfolio(loaded_pl["data"], ConstructionMethod(method_val), constraints)
    except Exception as exc:
        st.error(f"Optimization failed: {exc}")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exp. Annual Return", f"{opt['expected_annual_return'] * 100:.2f}%")
    k2.metric("Exp. Annual Vol", f"{opt['expected_annual_vol'] * 100:.2f}%")
    k3.metric("Concentration (HHI)", f"{opt['concentration_hhi']:.3f}")
    k4.metric("Effective N", f"{opt['effective_n']:.2f}")

    w_df = pd.DataFrame({"Symbol": opt["weights"].index, "Weight": opt["weights"].values, "Risk Contribution": opt["risk_contributions"].values})
    st.plotly_chart(_style_fig(px.bar(w_df, x="Symbol", y=["Weight", "Risk Contribution"], barmode="group"), "Portfolio Weights vs Risk Contribution"), width="stretch")

    corr_fig = px.imshow(opt["correlation"], text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(_style_fig(corr_fig, "Asset Return Correlation Matrix"), width="stretch")


def render_risk_analytics() -> None:
    st.header("Risk Analytics")
    latest = st.session_state.get("last_backtest")
    if not latest:
        st.info("Run a backtest in Backtesting Lab first to inspect simulated portfolio risk attribution and drawdowns.")
        return

    exp, results = latest
    _render_origin_badge(DATA_ORIGIN_BADGES["simulated_backtest"])

    report = compute_portfolio_risk_report(
        results["equity_curve"],
        results["returns"],
        positions=results.get("final_positions", {}),
        prices=results.get("final_prices", {}),
        asset_returns=results.get("asset_returns"),
    )
    rm = report["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VaR (95% 1d)", f"{rm.var_95 * 100:.2f}%")
    c2.metric("CVaR (95% 1d)", f"{rm.cvar_95 * 100:.2f}%")
    c3.metric("Annual Volatility", f"{rm.volatility * 100:.2f}%")
    c4.metric("Calmar Ratio", f"{rm.calmar_ratio:.2f}")

    dd = report["drawdown_series"]
    dd_fig = go.Figure(go.Scatter(x=dd.index, y=dd.values * 100.0, fill="tozeroy", name="Drawdown %", line={"color": "#ef4444"}))
    st.plotly_chart(_style_fig(dd_fig, f"Drawdown Trajectory ({exp.name})"), width="stretch")

    rcol1, rcol2 = st.columns(2)
    with rcol1:
        rs = report["rolling_sharpe"]
        st.plotly_chart(_style_fig(go.Figure(go.Scatter(x=rs.index, y=rs.values, name="Rolling Sharpe")), "21-Bar Rolling Sharpe"), width="stretch")
    with rcol2:
        rv = report["rolling_vol"] * 100.0
        st.plotly_chart(_style_fig(go.Figure(go.Scatter(x=rv.index, y=rv.values, name="Rolling Vol %")), "21-Bar Annualized Volatility (%)"), width="stretch")

    st.subheader("Historical Stress Scenarios (Hypothetical Shocks)")
    st.dataframe(report["stress_tests"], width="stretch", hide_index=True)

    fa = report["factor_attribution"]
    if fa:
        st.subheader("Statistical Factor Risk Attribution")
        weight_src = "Actual Ending Position Weights" if fa["used_actual_weights"] else "Fallback Equal Weights (flat portfolio)"
        st.caption(f"Weight basis: {weight_src} · Systematic: {fa['systematic_risk_pct'] * 100:.1f}% · Idiosyncratic: {fa['idiosyncratic_risk_pct'] * 100:.1f}%")
        st.json(fa["factor_risk_contributions"])


def render_paper_trading() -> None:
    st.header("Paper Trading")
    _render_origin_badge(DATA_ORIGIN_BADGES["simulated_paper"])
    st.warning("Simulated Environment Only — Real-money live broker routing is disabled at engine construction.")

    db_path = st.text_input("Paper State SQLite Path", "data/paper/state.db", key="pt_db")
    if st.button("Run Single Simulated Paper Cycle (Mock Feed)", key="pt_cycle"):
        cfg = PaperConfig(state_db_path=db_path, symbols=DEFAULT_NSE_UNIVERSE[:3], initial_capital=100_000.0)
        engine = PaperEngine(cfg)
        engine.set_strategy(create_strategy("buy_and_hold", symbols=cfg.symbols))
        asyncio.run(engine.run_cycle())
        engine._checkpoint()
        st.success("Completed 1 simulated paper-trading cycle.")

    snap = get_paper_trading_snapshot(db_path=db_path)
    c1, c2, c3 = st.columns(3)
    c1.metric("Virtual Cash (INR)", f"₹{snap['cash']:,.2f}")
    c2.metric("Positions Value (INR)", f"₹{snap['positions_value']:,.2f}")
    c3.metric("Total Equity (INR)", f"₹{snap['total_equity']:,.2f}")

    st.subheader("Virtual Positions")
    st.dataframe(pd.DataFrame(snap["positions"]), width="stretch", hide_index=True)

    oc1, oc2 = st.columns(2)
    with oc1:
        st.subheader("Simulated Orders")
        st.dataframe(pd.DataFrame(snap["orders"]), width="stretch", hide_index=True)
    with oc2:
        st.subheader("Simulated Fills")
        st.dataframe(pd.DataFrame(snap["fills"]), width="stretch", hide_index=True)


def render_experiment_registry(tracker: ExperimentTracker) -> None:
    st.header("Experiment Registry")
    _render_origin_badge("IMMUTABLE APPEND-ONLY RESEARCH AUDIT LOG")

    f1, f2 = st.columns(2)
    with f1:
        strat_filter = st.selectbox("Filter Strategy", ["All", *sorted(STRATEGY_REGISTRY.keys())], key="er_strat")
    with f2:
        status_filter = st.selectbox("Filter Status", ["All", "completed", "failed", "running"], key="er_status")

    exps = tracker.list_experiments(
        strategy=None if strat_filter == "All" else strat_filter,
        status=None if status_filter == "All" else status_filter,
        limit=100,
    )
    if not exps:
        st.info("No matching experiments found.")
        return

    ids = [e.experiment_id for e in exps]
    selected_ids = st.multiselect("Compare Experiments Side-by-Side", ids, default=ids[: min(3, len(ids))], key="er_cmp")
    if selected_ids:
        cmp_rows = tracker.compare_experiments(selected_ids)
        st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

    inspect_id = st.selectbox("Inspect Experiment Details", ids, key="er_inspect")
    exp = tracker.get_experiment(inspect_id)
    if not exp:
        return

    st.json(
        {
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "status": exp.status,
            "strategy": exp.strategy,
            "data_provider": exp.data_provider,
            "data_fingerprint": exp.data_fingerprint,
            "cost_model_version": exp.cost_model_version,
            "git_commit": exp.git_commit,
            "dirty_tree": exp.dirty_tree,
            "reproducibility_status": exp.reproducibility_status,
            "metrics": exp.metrics,
        }
    )

    if st.button("Load Config into Backtesting Lab", key="er_replay"):
        st.session_state["replay_config"] = exp.parameters
        st.info("Parameters staged for replay. Switch to Backtesting Lab.")

    artifacts = tracker.get_artifacts(exp.experiment_id)
    if artifacts:
        st.subheader("Verified Artifacts")
        for idx, art in enumerate(artifacts):
            resolved = safe_resolve_artifact_path(art["path"])
            if resolved:
                st.download_button(
                    label=f"Download {art['type']} ({Path(resolved).name})",
                    data=resolved.read_bytes(),
                    file_name=resolved.name,
                    key=f"dl_{exp.experiment_id}_{idx}",
                )


def main() -> None:
    apply_institutional_theme()
    db_path = st.sidebar.text_input("Experiment Registry DB", "reports/experiments.db", key="cfg_db")
    workspace = st.sidebar.radio("Workspace", WORKSPACES, key="nav_workspace")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Cost Model: Indian Statutory v{COST_MODEL_VERSION}")
    st.sidebar.caption("Scope: NSE / BSE · INR · Simulation Only")

    tracker = ExperimentTracker(db_path=db_path)

    if workspace == WORKSPACES[0]:
        render_overview(db_path)
    elif workspace == WORKSPACES[1]:
        render_data_workbench()
    elif workspace == WORKSPACES[2]:
        render_strategy_studio()
    elif workspace == WORKSPACES[3]:
        render_backtesting_lab(tracker)
    elif workspace == WORKSPACES[4]:
        render_portfolio_lab()
    elif workspace == WORKSPACES[5]:
        render_risk_analytics()
    elif workspace == WORKSPACES[6]:
        render_paper_trading()
    else:
        render_experiment_registry(tracker)


if __name__ == "__main__":
    main()
