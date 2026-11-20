"""Local-first AegisQuant research workspace."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from quant.analytics import (
    calculate_cvar,
    calculate_drawdown,
    calculate_dsr,
    calculate_max_drawdown,
    calculate_sharpe,
    calculate_var,
)
from quant.backtest.engine import BacktestConfig, BacktestEngine
from quant.backtest.execution import ExecutionConfig
from quant.data import download_data
from quant.portfolio.construction import ConstructionMethod, PortfolioConstraints
from quant.research.experiment import ExperimentTracker
from quant.research.run_store import run_tracked_backtest
from quant.risk.factors import StatisticalFactorRiskModel
from quant.strategies import STRATEGY_REGISTRY, create_strategy


@st.cache_data(ttl=600)
def load_data(symbols: tuple[str, ...], start: str, end: str, provider: str) -> dict[str, pd.DataFrame]:
    """Streamlit-cached loader. The cache key uses tuples since lists are unhashable."""
    return download_data(list(symbols), start_date=start, end_date=end, provider=provider)


def render_equity_curve(equity: pd.Series):
    """Render interactive cumulative equity curve with log scale toggle."""
    import plotly.graph_objects as go

    fig = go.Figure(go.Scatter(
        x=equity.index,
        y=equity.values,
        mode="lines",
        name="Equity",
        line={"color": "#1f77b4", "width": 2},
    ))
    fig.update_layout(
        title="Portfolio Cumulative Equity",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (â‚¹)",
        template="plotly_white",
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_drawdown(equity: pd.Series):
    """Render peak-to-trough underwater area chart."""
    import plotly.graph_objects as go

    dd = calculate_drawdown(equity) * 100.0
    fig = go.Figure(go.Scatter(
        x=dd.index,
        y=dd.values,
        mode="lines",
        name="Drawdown",
        fill="tozeroy",
        fillcolor="rgba(220, 53, 69, 0.15)",
        line={"color": "#dc3545", "width": 1.5},
    ))
    fig.update_layout(
        title="Peak-to-Trough Drawdown (%)",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_white",
        height=320,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_returns_distribution(returns: pd.Series):
    """Render daily returns histogram with empirical mean and standard deviation."""
    import plotly.express as px

    fig = px.histogram(
        returns * 100.0,
        nbins=50,
        labels={"value": "Daily Return (%)"},
        title="Daily Returns Distribution",
        template="plotly_white",
        color_discrete_sequence=["#17a2b8"],
    )
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    fig.add_vline(
        x=float(returns.mean() * 100.0),
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {returns.mean() * 100.0:.3f}%",
    )
    fig.update_layout(yaxis_title="Frequency", height=320)
    st.plotly_chart(fig, use_container_width=True)


def render_monte_carlo_cone(returns: pd.Series, current_equity: float, days_forward: int = 60, n_sims: int = 100):
    """Render Monte Carlo forward projection fan chart with confidence cones."""
    import plotly.graph_objects as go

    if len(returns) < 5 or current_equity <= 0:
        st.info("Insufficient return history for Monte Carlo projection.")
        return

    mu = float(returns.mean())
    sigma = float(returns.std())
    rng = np.random.default_rng(42)

    daily_shocks = rng.normal(mu, sigma, size=(n_sims, days_forward))
    cum_paths = np.cumprod(1.0 + daily_shocks, axis=1) * current_equity
    start_col = np.full((n_sims, 1), current_equity)
    paths = np.hstack([start_col, cum_paths])

    p5 = np.percentile(paths, 5, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p95 = np.percentile(paths, 95, axis=0)

    steps = list(range(days_forward + 1))

    fig = go.Figure()

    # 5% to 95% outer cone
    fig.add_trace(go.Scatter(
        x=steps + steps[::-1],
        y=list(p95) + list(p5[::-1]),
        fill='toself',
        fillcolor='rgba(0, 123, 255, 0.1)',
        line={'color': 'rgba(255,255,255,0)'},
        name='5th - 95th Percentile',
    ))

    # 25% to 75% inner cone
    fig.add_trace(go.Scatter(
        x=steps + steps[::-1],
        y=list(p75) + list(p25[::-1]),
        fill='toself',
        fillcolor='rgba(0, 123, 255, 0.25)',
        line={'color': 'rgba(255,255,255,0)'},
        name='25th - 75th Percentile',
    ))

    # Median path
    fig.add_trace(go.Scatter(
        x=steps,
        y=p50,
        mode='lines',
        line={'color': '#0056b3', 'width': 2.5},
        name='Median Projection',
    ))

    fig.update_layout(
        title=f"Monte Carlo Forward Equity Projections ({days_forward} Trading Days)",
        xaxis_title="Future Trading Days",
        yaxis_title="Projected Portfolio Value (â‚¹)",
        template="plotly_white",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_factor_attribution(data: dict[str, pd.DataFrame]):
    """Render systematic vs idiosyncratic risk decomposition and factor exposures."""
    import plotly.express as px
    import plotly.graph_objects as go

    closes = pd.DataFrame({s: df["close"] for s, df in data.items()}).dropna()
    if closes.empty or closes.shape[1] < 2:
        st.info("At least 2 assets required for factor risk decomposition.")
        return

    returns_df = closes.pct_change().dropna()
    if len(returns_df) < 20:
        st.info("Insufficient history for factor risk model fit (requires >= 20 periods).")
        return

    n = returns_df.shape[1]
    weights = pd.Series(1.0 / n, index=returns_df.columns)

    model = StatisticalFactorRiskModel(n_factors=min(3, n))
    model.fit(returns_df)
    res = model.decompose_risk(weights)

    col1, col2 = st.columns(2)
    with col1:
        fig_donut = go.Figure(data=[go.Pie(
            labels=["Systematic Risk", "Idiosyncratic Risk"],
            values=[res.systematic_risk_pct, res.idiosyncratic_risk_pct],
            hole=0.45,
            marker_colors=["#0d6efd", "#fd7e14"],
        )])
        fig_donut.update_layout(
            title="Portfolio Variance Decomposition (%)",
            height=340,
            template="plotly_white",
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        exp_df = res.portfolio_factor_exposures.reset_index()
        exp_df.columns = ["Factor", "Beta Exposure"]
        fig_bar = px.bar(
            exp_df,
            x="Factor",
            y="Beta Exposure",
            title="Portfolio Factor Exposures",
            template="plotly_white",
            color="Beta Exposure",
            color_continuous_scale="Blues",
        )
        fig_bar.update_layout(height=340)
        st.plotly_chart(fig_bar, use_container_width=True)

    pcfr_df = pd.DataFrame({
        "Factor Exposure": res.portfolio_factor_exposures,
        "Marginal Contribution": res.marginal_factor_risks,
        "Percentage Risk Contribution (%)": res.factor_risk_contributions,
    })
    st.dataframe(pcfr_df.round(4), use_container_width=True)


def main():
    st.set_page_config(page_title="AegisQuant Research", layout="wide")
    st.markdown(
        """
        <style>
        :root { --aegis-ink: #12243a; --aegis-muted: #65758b; --aegis-accent: #087e8b; }
        .stApp { background: #f5f7fa; color: var(--aegis-ink); }
        [data-testid="stHeader"] { background: rgba(245, 247, 250, 0.92); }
        [data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e1e7ef; border-radius: 12px;
            padding: 16px 18px; box-shadow: 0 2px 8px rgba(18, 36, 58, 0.035);
        }
        [data-testid="stMetricLabel"] { color: var(--aegis-muted); }
        [data-testid="stTabs"] button[aria-selected="true"] { color: var(--aegis-accent); }
        .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
            border-radius: 8px; font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("AegisQuant")
    st.caption("Research, backtest, and compare strategies across Indian markets.")
    tracker = ExperimentTracker()
    replay_config = st.session_state.pop("replay_config", None)
    if replay_config:
        replay_methods = {
            ConstructionMethod.EQUAL_WEIGHT.value: "Equal Weight",
            ConstructionMethod.INVERSE_VOLATILITY.value: "Inverse Volatility",
            ConstructionMethod.VOLATILITY_TARGETING.value: "Volatility Targeting",
            ConstructionMethod.HIERARCHICAL_RISK_PARITY.value: "Hierarchical Risk Parity",
            ConstructionMethod.RISK_PARITY.value: "Risk Parity",
            ConstructionMethod.MINIMUM_VARIANCE.value: "Minimum Variance",
            ConstructionMethod.MAXIMUM_SHARPE.value: "Maximum Sharpe",
            ConstructionMethod.MAXIMUM_DIVERSIFICATION.value: "Maximum Diversification",
            ConstructionMethod.MEAN_CVAR.value: "Mean-CVaR",
        }
        st.session_state["universe"] = replay_config.get("symbols", [])
        st.session_state["start_date"] = date.fromisoformat(replay_config["start_date"])
        st.session_state["end_date"] = date.fromisoformat(replay_config["end_date"])
        st.session_state["data_provider"] = replay_config.get("provider", "mock")
        st.session_state["strategy"] = replay_config.get("strategy", "buy_and_hold")
        st.session_state["construction"] = replay_methods.get(
            replay_config.get("construction_method"), "Equal Weight",
        )
        st.session_state["capital"] = replay_config.get("initial_capital", 100_000.0)
        st.session_state["position_bound"] = replay_config.get("max_position", 0.5)
        st.session_state["commission"] = replay_config.get("commission_bps", 1.0)
        st.session_state["slippage"] = replay_config.get("slippage_bps", 1.0)
        st.session_state["borrow_fee"] = replay_config.get("borrow_fee_bps", 25.0)
    research_tab, history_tab = st.tabs(["New backtest", "Run history"])

    with research_tab:
        with st.form("research_run"):
            st.subheader("Market data")
            default_symbols = ["NIFTYBEES.NS", "BANKBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS", "LIQUIDBEES.NS"]
            symbols = st.multiselect("Universe", default_symbols, default=default_symbols[:3], key="universe")
            today = datetime.today().date()
            col_start, col_end, col_provider = st.columns(3)
            with col_start:
                start = st.date_input("Start date", today - timedelta(days=365 * 2), key="start_date")
            with col_end:
                end = st.date_input("End date", today, key="end_date")
            with col_provider:
                provider = st.selectbox("Data provider", ["mock", "parquet", "yfinance"], key="data_provider")

            st.subheader("Strategy and portfolio")
            col_strategy, col_method = st.columns(2)
            method_map = {
                "Equal Weight": ConstructionMethod.EQUAL_WEIGHT,
                "Inverse Volatility": ConstructionMethod.INVERSE_VOLATILITY,
                "Volatility Targeting": ConstructionMethod.VOLATILITY_TARGETING,
                "Hierarchical Risk Parity": ConstructionMethod.HIERARCHICAL_RISK_PARITY,
                "Risk Parity": ConstructionMethod.RISK_PARITY,
                "Minimum Variance": ConstructionMethod.MINIMUM_VARIANCE,
                "Maximum Sharpe": ConstructionMethod.MAXIMUM_SHARPE,
                "Maximum Diversification": ConstructionMethod.MAXIMUM_DIVERSIFICATION,
                "Mean-CVaR": ConstructionMethod.MEAN_CVAR,
            }
            with col_strategy:
                strategy_name = st.selectbox("Strategy", sorted(STRATEGY_REGISTRY), key="strategy")
            with col_method:
                chosen_method_name = st.selectbox("Portfolio construction", list(method_map), key="construction")
            col_capital, col_bound = st.columns(2)
            with col_capital:
                initial_capital = st.number_input(
                    "Starting capital (â‚¹)", min_value=10_000.0, max_value=100_000_000.0,
                    value=100_000.0, step=10_000.0, key="capital",
                )
            with col_bound:
                max_pos = st.slider("Maximum position weight", 0.10, 1.00, 0.50, 0.05, key="position_bound")

            with st.expander("Execution costs"):
                col_commission, col_slippage, col_borrow = st.columns(3)
                with col_commission:
                    commission_bps = st.number_input("Commission (bps)", 0.0, 50.0, 1.0, 0.5, key="commission")
                with col_slippage:
                    slippage_bps = st.number_input("Slippage (bps)", 0.0, 50.0, 1.0, 0.5, key="slippage")
                with col_borrow:
                    borrow_bps = st.number_input("Short borrow fee (bps)", 0.0, 500.0, 25.0, 5.0, key="borrow_fee")

            run_btn = st.form_submit_button("Run backtest", type="primary", use_container_width=True)

        if run_btn:
            if not symbols:
                st.warning("Choose at least one symbol.")
            elif start >= end:
                st.warning("The start date must be earlier than the end date.")
            else:
                chosen_method = method_map[chosen_method_name]
                config = {
                    "symbols": symbols,
                    "start_date": start,
                    "end_date": end,
                    "provider": provider,
                    "strategy": strategy_name,
                    "construction_method": chosen_method,
                    "initial_capital": initial_capital,
                    "max_position": max_pos,
                    "commission_bps": commission_bps,
                    "slippage_bps": slippage_bps,
                    "borrow_fee_bps": borrow_bps,
                }

                def execute_backtest():
                    data = load_data(tuple(symbols), start.isoformat(), end.isoformat(), provider)
                    if not data:
                        raise ValueError("The selected provider returned no market data.")
                    strategy = create_strategy(strategy_name)
                    bt_config = BacktestConfig(
                        initial_capital=initial_capital,
                        construction_method=chosen_method,
                        portfolio_constraints=PortfolioConstraints(
                            max_position=max_pos,
                            max_gross_exposure=1.0,
                            long_only=True,
                        ),
                        execution=ExecutionConfig(
                            commission_bps=commission_bps,
                            slippage_bps=slippage_bps,
                        ),
                        borrow_fee_bps=borrow_bps,
                    )
                    results = BacktestEngine(bt_config).run(data, strategy)
                    results["source_data"] = data
                    return results

                with st.spinner("Loading market data and running the backtestâ€¦"):
                    try:
                        experiment, results = run_tracked_backtest(
                            tracker,
                            name=f"{strategy_name} Â· {start} to {end}",
                            strategy=strategy_name,
                            dataset=f"{provider}: {', '.join(symbols)}",
                            symbols=symbols,
                            start_date=start,
                            end_date=end,
                            config=config,
                            run=execute_backtest,
                        )
                        st.session_state["latest_experiment_id"] = experiment.experiment_id
                        st.session_state["latest_results"] = results
                        st.success(f"Run {experiment.experiment_id} completed and saved.")
                    except Exception as exc:
                        st.error(f"Backtest failed and was recorded in run history: {exc}")

        results = st.session_state.get("latest_results")
        experiment_id = st.session_state.get("latest_experiment_id")
        if results and experiment_id:
            experiment = tracker.get_experiment(experiment_id)
            if experiment is not None and experiment.status == "completed":
                equity = results["equity_curve"]
                portfolio_returns = results["returns"]
                fills = results.get("fills", [])
                st.divider()
                st.subheader(f"Run summary Â· {experiment_id}")
                st.caption(f"{experiment.strategy} Â· {experiment.dataset} Â· {experiment.start_date.date()} to {experiment.end_date.date()}")
                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                kpi1.metric("Final equity", f"â‚¹{equity.iloc[-1]:,.2f}")
                kpi2.metric("Total return", f"{experiment.metrics['total_return']:+.2%}")
                kpi3.metric("Sharpe ratio", f"{calculate_sharpe(portfolio_returns):.2f}")
                kpi4.metric("Maximum drawdown", f"{calculate_max_drawdown(equity):.2%}")

                tab_eq, tab_dd, tab_dist, tab_risk, tab_mc, tab_factor, tab_trades = st.tabs([
                    "Performance", "Drawdown", "Returns", "Risk", "Projection", "Factor risk", "Trades",
                ])
                with tab_eq:
                    render_equity_curve(equity)
                with tab_dd:
                    render_drawdown(equity)
                with tab_dist:
                    render_returns_distribution(portfolio_returns)
                with tab_risk:
                    rcol1, rcol2, rcol3, rcol4 = st.columns(4)
                    rcol1.metric("Daily VaR (95%)", f"{calculate_var(portfolio_returns) * 100.0:.2f}%")
                    rcol2.metric("Daily CVaR (95%)", f"{calculate_cvar(portfolio_returns) * 100.0:.2f}%")
                    rcol3.metric("Annualized volatility", f"{portfolio_returns.std() * np.sqrt(252) * 100.0:.2f}%")
                    rcol4.metric("Deflated Sharpe probability", f"{calculate_dsr(portfolio_returns, n_trials=len(STRATEGY_REGISTRY)).dsr:.1%}")
                    st.dataframe(portfolio_returns.describe().to_frame("Daily returns"), use_container_width=True)
                with tab_mc:
                    render_monte_carlo_cone(portfolio_returns, float(equity.iloc[-1]))
                with tab_factor:
                    render_factor_attribution(results["source_data"])
                with tab_trades:
                    st.write(f"Portfolio construction: **{experiment.config['construction_method']}**")
                    st.write(f"Fills: **{len(fills)}**")
                    artifacts = tracker.get_artifacts(experiment_id)
                    fills_artifact = next((a for a in artifacts if a["artifact_type"] == "fills"), None)
                    if fills_artifact and Path(fills_artifact["artifact_path"]).exists():
                        st.download_button(
                            "Download fills CSV",
                            Path(fills_artifact["artifact_path"]).read_bytes(),
                            file_name=f"{experiment_id}_fills.csv",
                            mime="text/csv",
                        )
                    if fills:
                        st.dataframe(pd.DataFrame([{
                            "Timestamp": f.timestamp,
                            "Symbol": f.symbol,
                            "Side": f.side.value if hasattr(f.side, "value") else str(f.side),
                            "Quantity": f.quantity,
                            "Price": f.price,
                            "Commission": f.commission,
                            "Notional value": f.value,
                        } for f in fills]), use_container_width=True)
                    else:
                        st.info("No fills were generated in this run.")

    with history_tab:
        st.subheader("Saved research runs")
        experiments = tracker.list_experiments(limit=500)
        if not experiments:
            st.info("Completed and failed runs will appear here for review and comparison.")
        else:
            rows = [{
                "Run ID": exp.experiment_id,
                "Created": exp.created_at,
                "Status": exp.status,
                "Strategy": exp.strategy,
                "Dataset": exp.dataset,
                "Return": exp.metrics.get("total_return"),
                "Sharpe": exp.metrics.get("sharpe_ratio"),
                "Max drawdown": exp.metrics.get("max_drawdown"),
                "Trades": exp.metrics.get("num_trades"),
                "Notes": exp.notes,
            } for exp in experiments]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            completed_ids = [exp.experiment_id for exp in experiments if exp.status == "completed"]
            selected = st.multiselect("Compare completed runs", completed_ids, max_selections=6)
            if selected:
                compare_rows = []
                for exp in experiments:
                    if exp.experiment_id in selected:
                        compare_rows.append({
                            "Run ID": exp.experiment_id,
                            "Strategy": exp.strategy,
                            "Construction": exp.config.get("construction_method"),
                            "Total return": exp.metrics.get("total_return"),
                            "Sharpe ratio": exp.metrics.get("sharpe_ratio"),
                            "Sortino ratio": exp.metrics.get("sortino_ratio"),
                            "Max drawdown": exp.metrics.get("max_drawdown"),
                            "Trades": exp.metrics.get("num_trades"),
                        })
                st.subheader("Run comparison")
                st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)
                export = pd.DataFrame(compare_rows).to_csv(index=False)
                st.download_button("Export comparison CSV", export, "run_comparison.csv", "text/csv")

            selected_run = st.selectbox("Inspect a saved run", ["None", *[e.experiment_id for e in experiments]])
            if selected_run != "None":
                saved = tracker.get_experiment(selected_run)
                if saved is not None:
                    with st.expander(f"Configuration and artifacts - {saved.experiment_id}"):
                        st.json(saved.config)
                        if saved.status == "completed" and st.button(
                            "Run again with this configuration",
                            key=f"replay_{saved.experiment_id}",
                        ):
                            st.session_state["replay_config"] = saved.config
                            st.rerun()
                        artifacts = tracker.get_artifacts(saved.experiment_id)
                        for artifact in artifacts:
                            path = Path(artifact["artifact_path"])
                            if path.exists():
                                st.download_button(
                                    f"Download {artifact['artifact_type']}",
                                    path.read_bytes(),
                                    file_name=path.name,
                                    key=f"artifact_{saved.experiment_id}_{artifact['artifact_type']}",
                                )


if __name__ == "__main__":
    main()
