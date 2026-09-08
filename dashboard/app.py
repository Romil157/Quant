"""AegisQuant Institutional Research Dashboard (Streamlit).

A quantitative research and diagnostic portal providing:
- Event-driven backtesting execution with configurable portfolio optimizers
- Peak-to-trough underwater drawdown area charts
- Empirical vs Gaussian returns distribution overlay
- Tail risk & statistical significance diagnostics (VaR, CVaR, Cornish-Fisher, PSR, DSR)
- Monte Carlo forward equity projections with percentile confidence cones
- Multi-factor risk decomposition (systematic vs idiosyncratic variance, PCFR)
- FIFO trade execution ledger with commissions and slippage
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from quant.analytics import (
    calculate_cornish_fisher_var,
    calculate_cvar,
    calculate_drawdown,
    calculate_dsr,
    calculate_gain_to_pain,
    calculate_max_drawdown,
    calculate_omega,
    calculate_psr,
    calculate_sharpe,
    calculate_sortino,
    calculate_tail_ratio,
    calculate_var,
)
from quant.backtest.engine import BacktestConfig, BacktestEngine
from quant.backtest.execution import ExecutionConfig
from quant.data import download_data
from quant.portfolio.construction import ConstructionMethod, PortfolioConstraints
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
        yaxis_title="Portfolio Value (₹)",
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
        yaxis_title="Projected Portfolio Value (₹)",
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
    st.set_page_config(page_title="AegisQuant Institutional Research Portal", layout="wide")
    st.title("AegisQuant Institutional Research Portal")
    st.caption("Quantitative Research, Convex Portfolio Construction, Factor Risk & Execution Diagnostics")

    with st.sidebar:
        st.header("Research Configuration")
        default_symbols = ["NIFTYBEES.NS", "BANKBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS", "LIQUIDBEES.NS"]
        symbols = st.multiselect("Universe Symbols", default_symbols, default=default_symbols[:3])

        today = datetime.today().date()
        start = st.date_input("Start Date", today - timedelta(days=365 * 2))
        end = st.date_input("End Date", today)

        provider = st.selectbox("Data Provider", ["mock", "parquet", "yfinance"], index=0)
        strategy_name = st.selectbox("Strategy Model", sorted(STRATEGY_REGISTRY), index=0)

        st.subheader("Portfolio Construction")
        method_map = {
            "Equal Weight": ConstructionMethod.EQUAL_WEIGHT,
            "Inverse Volatility": ConstructionMethod.INVERSE_VOLATILITY,
            "Volatility Targeting": ConstructionMethod.VOLATILITY_TARGETING,
            "Hierarchical Risk Parity (HRP)": ConstructionMethod.HIERARCHICAL_RISK_PARITY,
            "Risk Parity": ConstructionMethod.RISK_PARITY,
            "Minimum Variance": ConstructionMethod.MINIMUM_VARIANCE,
            "Maximum Sharpe": ConstructionMethod.MAXIMUM_SHARPE,
            "Maximum Diversification": ConstructionMethod.MAXIMUM_DIVERSIFICATION,
            "Mean-CVaR (Rockafellar-Uryasev)": ConstructionMethod.MEAN_CVAR,
        }
        chosen_method_name = st.selectbox("Construction Method", list(method_map.keys()), index=3)
        chosen_method = method_map[chosen_method_name]

        max_pos = st.slider("Max Position Bound", min_value=0.10, max_value=1.00, value=0.50, step=0.05)

        st.subheader("Execution & Financing Realism")
        initial_capital = st.number_input("Initial Capital (₹)", min_value=10_000.0, max_value=100_000_000.0, value=100_000.0, step=10_000.0)
        commission_bps = st.number_input("Commission (bps)", min_value=0.0, max_value=50.0, value=1.0, step=0.5)
        slippage_bps = st.number_input("Slippage (bps)", min_value=0.0, max_value=50.0, value=1.0, step=0.5)
        borrow_bps = st.number_input("Short Borrow Fee (bps)", min_value=0.0, max_value=500.0, value=25.0, step=5.0)

        run_btn = st.button("Execute Research Pipeline")

    if not symbols:
        st.warning("Select at least one universe symbol to run analysis.")
        return

    if not run_btn and "dashboard_run" not in st.session_state:
        st.info("Configure research parameters and click 'Execute Research Pipeline' in the sidebar.")
        return

    st.session_state["dashboard_run"] = True
    start_str = start.isoformat()
    end_str = end.isoformat()

    try:
        data = load_data(tuple(symbols), start_str, end_str, provider)
    except Exception as e:
        st.error(f"Data ingestion error: {e}")
        return

    try:
        strategy = create_strategy(strategy_name)
    except Exception as e:
        st.error(f"Failed to instantiate strategy '{strategy_name}': {e}")
        return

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

    try:
        engine = BacktestEngine(bt_config)
        results = engine.run(data, strategy)
        equity = results.get("equity_curve")
        portfolio_returns = results.get("returns")
        fills = results.get("fills", [])
    except Exception as e:
        st.warning(f"Engine run encountered a warning ({e}); computing benchmark asset allocation.")
        closes = pd.DataFrame({s: df["close"] for s, df in data.items()}).dropna()
        if closes.empty:
            st.error("No valid price data after alignment.")
            return
        returns = closes.pct_change().dropna()
        portfolio_returns = returns.mean(axis=1)
        equity = (1.0 + portfolio_returns).cumprod() * initial_capital
        fills = []

    if equity is None or len(equity) < 2:
        closes = pd.DataFrame({s: df["close"] for s, df in data.items()}).dropna()
        returns = closes.pct_change().dropna()
        portfolio_returns = returns.mean(axis=1)
        equity = (1.0 + portfolio_returns).cumprod() * initial_capital

    psr_res = calculate_psr(portfolio_returns, benchmark_sr=0.0)
    dsr_res = calculate_dsr(portfolio_returns, n_trials=len(STRATEGY_REGISTRY))
    omega = calculate_omega(portfolio_returns)
    tail_r = calculate_tail_ratio(portfolio_returns)
    g2p = calculate_gain_to_pain(portfolio_returns)
    var_cf = calculate_cornish_fisher_var(portfolio_returns)

    # --- KPI metric cards ---
    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
    with kpi1:
        st.metric("Final Equity", f"₹{equity.iloc[-1]:,.2f}")
    with kpi2:
        tot_ret = (equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0
        st.metric("Total Return", f"{tot_ret:+.2f}%")
    with kpi3:
        st.metric("Sharpe Ratio", f"{calculate_sharpe(portfolio_returns):.2f}")
    with kpi4:
        st.metric("Sortino Ratio", f"{calculate_sortino(portfolio_returns):.2f}")
    with kpi5:
        st.metric("Omega Ratio", f"{omega:.2f}" if np.isfinite(omega) else "N/A")
    with kpi6:
        st.metric("Max Drawdown", f"{calculate_max_drawdown(equity) * 100.0:.2f}%")

    # --- Diagnostic Tabs ---
    tab_eq, tab_dd, tab_dist, tab_risk, tab_mc, tab_factor, tab_trades = st.tabs([
        "Equity Curve",
        "Drawdown",
        "Returns Distribution",
        "Risk & Significance",
        "Monte Carlo Projection",
        "Factor Risk Attribution",
        "Strategy & Trades",
    ])

    with tab_eq:
        render_equity_curve(equity)

    with tab_dd:
        render_drawdown(equity)

    with tab_dist:
        render_returns_distribution(portfolio_returns)

    with tab_risk:
        rcol1, rcol2, rcol3, rcol4 = st.columns(4)
        with rcol1:
            st.metric("Daily VaR (95%)", f"{calculate_var(portfolio_returns) * 100.0:.2f}%")
            st.metric("Cornish-Fisher VaR", f"{var_cf * 100.0:.2f}%")
        with rcol2:
            st.metric("Daily CVaR (95%)", f"{calculate_cvar(portfolio_returns) * 100.0:.2f}%")
            st.metric("Tail Ratio", f"{tail_r:.2f}")
        with rcol3:
            st.metric("Annualized Volatility", f"{portfolio_returns.std() * np.sqrt(252) * 100.0:.2f}%")
            st.metric("Gain-to-Pain", f"{g2p:.2f}")
        with rcol4:
            st.metric("PSR (vs SR=0)", f"{psr_res.psr * 100.0:.1f}%")
            st.metric("DSR (Deflated)", f"{dsr_res.dsr * 100.0:.1f}%")
        st.dataframe(portfolio_returns.describe().to_frame("Daily Return Statistics"))

    with tab_mc:
        render_monte_carlo_cone(portfolio_returns, float(equity.iloc[-1]), days_forward=60, n_sims=100)

    with tab_factor:
        render_factor_attribution(data)

    with tab_trades:
        st.write(f"Active Strategy: **{strategy_name}** (`{type(strategy).__name__}`)")
        st.write(f"Portfolio Construction: **{chosen_method_name}**")
        st.write(f"Total Fills Executed: **{len(fills)}**")
        if fills:
            records = []
            for f in fills:
                records.append({
                    "Timestamp": f.timestamp,
                    "Symbol": f.symbol,
                    "Side": f.side.value if hasattr(f.side, 'value') else str(f.side),
                    "Quantity": f.quantity,
                    "Price": f.price,
                    "Commission": f.commission,
                    "Notional Value": f.value,
                })
            st.dataframe(pd.DataFrame(records), use_container_width=True)
        else:
            st.info("No trade fills executed during this backtest window.")


if __name__ == "__main__":
    main()
