"""Tests for Almgren-Chriss optimal execution and financing/borrow accrual."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.engine import BacktestConfig, BacktestEngine, Strategy
from quant.backtest.execution import AlmgrenChrissExecutor, ExecutionConfig
from quant.portfolio.construction import ConstructionMethod, PortfolioConstraints


class FixedShortStrategy(Strategy):
    """Strategy that takes an immediate 50% short position in SPY."""

    def __init__(self):
        self.fired = False

    def generate_signals(self, data: pd.DataFrame, current_time) -> pd.Series:
        if not self.fired:
            self.fired = True
            return pd.Series({"SPY": -1.0})
        return pd.Series({"SPY": -1.0})


def test_almgren_chriss_trajectory_twap_limit():
    """Verify that zero risk aversion produces exact linear TWAP liquidation."""
    executor = AlmgrenChrissExecutor(
        total_shares=1000.0,
        time_horizon=1.0,
        n_steps=10,
        sigma=0.02,
        eta=1e-4,
        risk_aversion=0.0,  # Risk-neutral
    )

    df = executor.calculate_trajectory()

    assert len(df) == 11
    assert np.isclose(df["shares_remaining"].iloc[0], 1000.0)
    assert np.isclose(df["shares_remaining"].iloc[-1], 0.0)

    # Every child slice should be exactly 100 shares
    trades = df["shares_traded"].iloc[1:]
    assert np.allclose(trades, 100.0, atol=1e-3)
    assert np.isclose(trades.sum(), 1000.0)


def test_almgren_chriss_risk_averse_front_loading():
    """Verify that high risk aversion front-loads liquidation to reduce inventory risk."""
    twap_exec = AlmgrenChrissExecutor(
        total_shares=1000.0,
        time_horizon=1.0,
        n_steps=10,
        risk_aversion=0.0,
    )
    twap_df = twap_exec.calculate_trajectory()

    risk_exec = AlmgrenChrissExecutor(
        total_shares=1000.0,
        time_horizon=1.0,
        n_steps=10,
        sigma=0.03,
        eta=1e-4,
        risk_aversion=1e-3,  # Risk-averse
    )
    risk_df = risk_exec.calculate_trajectory()

    # First slice of risk-averse executor should be greater than TWAP slice
    assert risk_df["shares_traded"].iloc[1] > twap_df["shares_traded"].iloc[1]

    # Inventory at midpoint should be lower than TWAP midpoint inventory
    mid = 5
    assert risk_df["shares_remaining"].iloc[mid] < twap_df["shares_remaining"].iloc[mid]
    assert np.isclose(risk_df["shares_traded"].iloc[1:].sum(), 1000.0, atol=1e-3)


def test_short_borrow_fee_accrual():
    """Verify that holding short positions incurs daily borrow fees."""
    days = 20
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    data = {
        "SPY": pd.DataFrame({
            "open": [100.0] * days,
            "high": [101.0] * days,
            "low": [99.0] * days,
            "close": [100.0] * days,
            "volume": [1_000_000] * days,
        }, index=dates)
    }

    # 1. Backtest with 0 borrow fee
    config_free = BacktestConfig(
        initial_capital=100_000,
        borrow_fee_bps=0.0,
        construction_method=ConstructionMethod.EQUAL_WEIGHT,
        portfolio_constraints=PortfolioConstraints(long_only=False, max_position=1.0),
        execution=ExecutionConfig(commission_bps=0.0, spread_bps=0.0, slippage_bps=0.0),
    )
    engine_free = BacktestEngine(config_free)
    results_free = engine_free.run(data, FixedShortStrategy())

    # 2. Backtest with 500 bps (5%) annual borrow fee
    config_borrow = BacktestConfig(
        initial_capital=100_000,
        borrow_fee_bps=500.0,
        construction_method=ConstructionMethod.EQUAL_WEIGHT,
        portfolio_constraints=PortfolioConstraints(long_only=False, max_position=1.0),
        execution=ExecutionConfig(commission_bps=0.0, spread_bps=0.0, slippage_bps=0.0),
    )
    engine_borrow = BacktestEngine(config_borrow)
    results_borrow = engine_borrow.run(data, FixedShortStrategy())

    # The run with borrow fee must have strictly lower final equity
    assert results_borrow["final_equity"] < results_free["final_equity"]
    cost_diff = results_free["final_equity"] - results_borrow["final_equity"]
    assert cost_diff > 0.0


def test_cash_interest_credit():
    """Verify uninvested cash earns daily interest when configured."""
    days = 20
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    data = {
        "SPY": pd.DataFrame({
            "open": [100.0] * days,
            "high": [101.0] * days,
            "low": [99.0] * days,
            "close": [100.0] * days,
            "volume": [1_000_000] * days,
        }, index=dates)
    }

    class IdleStrategy(Strategy):
        def generate_signals(self, data: pd.DataFrame, current_time) -> pd.Series:
            return pd.Series(dtype=float)

    config = BacktestConfig(
        initial_capital=100_000,
        cash_interest_bps=500.0,  # 5% annual interest on cash
    )
    engine = BacktestEngine(config)
    results = engine.run(data, IdleStrategy())

    # Final equity should be greater than initial capital due to interest yield
    assert results["final_equity"] > 100_000.0
