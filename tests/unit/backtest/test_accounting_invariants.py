"""Regression tests for Stage 2 backtest accounting and pricing invariants."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from quant.backtest.engine import BacktestConfig, BacktestEngine, Strategy
from quant.backtest.execution import ExecutionConfig
from quant.data.providers.base import SymbolNotFoundError
from quant.data.providers.bhavcopy import NSEBhavcopyProvider
from quant.portfolio.construction import PortfolioConstraints


class _BuyEveryBarStrategy(Strategy):
    """Requests 100% allocation on a single symbol every bar."""

    def __init__(self, symbol: str):
        self.symbol = symbol

    def generate_signals(self, data: pd.DataFrame, current_time: datetime) -> pd.Series:
        return pd.Series({self.symbol: 1.0})


class _ToggleStrategy(Strategy):
    """Buys on bar 1, holds bar 2, sells to flat on bar 3."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bar = 0

    def generate_signals(self, data: pd.DataFrame, current_time: datetime) -> pd.Series:
        self.bar += 1
        if self.bar <= 2:
            return pd.Series({self.symbol: 1.0})
        return pd.Series({self.symbol: 0.0})


def test_bid_ask_updates_every_bar_not_frozen_at_bar0() -> None:
    """Verify OHLCV-only bars recompute bid/ask on every bar instead of freezing bar-0 quotes."""
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    closes = [100.0, 120.0, 140.0, 160.0, 200.0]
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [100_000] * 5,
        },
        index=dates,
    )

    # Default next_open: bar 2 signal (140.0) fills at bar 3 open (160.0)
    engine = BacktestEngine(
        BacktestConfig(
            initial_capital=100_000.0,
            execution_timing="next_open",
            execution=ExecutionConfig(
                use_indian_costs=False,
                commission_bps=0.0,
                spread_bps=0.0,
                slippage_bps=0.0,
            ),
        )
    )
    engine.run({"NIFTYBEES.NS": df}, _ToggleStrategy("NIFTYBEES.NS"))

    sell_fills = [f for f in engine.fills if f.side.value == "sell"]
    assert len(sell_fills) == 1
    assert sell_fills[0].price == pytest.approx(160.0, rel=1e-6)
    assert sell_fills[0].timestamp == dates[3].to_pydatetime()
    assert engine.current_bid["NIFTYBEES.NS"] == pytest.approx(200.0)
    assert engine.current_ask["NIFTYBEES.NS"] == pytest.approx(200.0)

    # Explicit same_close fills at bar 2 close (140.0), still never frozen at bar 0 (100.0)
    engine_sc = BacktestEngine(
        BacktestConfig(
            initial_capital=100_000.0,
            execution_timing="same_close",
            execution=ExecutionConfig(
                use_indian_costs=False,
                commission_bps=0.0,
                spread_bps=0.0,
                slippage_bps=0.0,
            ),
        )
    )
    engine_sc.run({"NIFTYBEES.NS": df}, _ToggleStrategy("NIFTYBEES.NS"))
    sell_fills_sc = [f for f in engine_sc.fills if f.side.value == "sell"]
    assert len(sell_fills_sc) == 1
    assert sell_fills_sc[0].price == pytest.approx(140.0, rel=1e-6)


def test_post_fill_mark_to_market_and_cash_only_invariants() -> None:
    """Verify Equity == Cash + MTM Holdings on every bar and cash stays >= 0 when unlevered."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    closes = np.linspace(100.0, 118.0, 10)
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": [1_000_000] * 10,
        },
        index=dates,
    )

    config = BacktestConfig(
        initial_capital=100_000.0,
        portfolio_constraints=PortfolioConstraints(
            max_position=1.0,
            max_gross_exposure=1.0,
            max_net_exposure=1.0,
            long_only=True,
        ),
        execution=ExecutionConfig(use_indian_costs=True, spread_bps=1.0, slippage_bps=1.0),
    )
    engine = BacktestEngine(config)
    results = engine.run({"NIFTYBEES.NS": df}, _BuyEveryBarStrategy("NIFTYBEES.NS"))

    # Bar 0 equity must stay close to initial_capital (~99,850 after costs), never negative!
    assert results["equity_curve"].iloc[0] > 99_000.0
    assert results["returns"].min() > -0.10

    # Accounting invariant on every bar snapshot
    for acct in engine.account_history:
        mtm = sum(p.market_value for p in acct.positions.values())
        assert acct.total_value == pytest.approx(acct.cash + mtm, abs=1e-6)
        assert acct.cash >= -1e-6
        for pos in acct.positions.values():
            assert pos.quantity >= 0.0


def test_trades_ledger_and_account_pnl_populated() -> None:
    """Closing a position records a Trade entry and populates Account daily/total PnL."""
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    closes = [100.0, 105.0, 110.0, 112.0, 115.0]
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [100_000] * 5,
        },
        index=dates,
    )

    engine = BacktestEngine(
        BacktestConfig(
            initial_capital=100_000.0,
            execution=ExecutionConfig(
                use_indian_costs=False,
                commission_bps=0.0,
                spread_bps=0.0,
                slippage_bps=0.0,
            ),
        )
    )
    engine.run({"RELIANCE.NS": df}, _ToggleStrategy("RELIANCE.NS"))

    assert len(engine.trades) == 1
    assert engine.trades[0].symbol == "RELIANCE.NS"
    assert engine.trades[0].pnl > 0.0
    assert engine.account_history[-1].total_pnl == pytest.approx(
        engine.account_history[-1].total_value - 100_000.0, abs=1e-6
    )


def test_bhavcopy_defaults_fail_closed() -> None:
    """Verify NSEBhavcopyProvider does not silently fabricate mock data by default."""
    provider = NSEBhavcopyProvider(data_root="nonexistent_bhavcopy_dir_12345")
    assert provider.auto_generate_mock is False
    with pytest.raises(SymbolNotFoundError):
        provider.get_historical_data(
            "RELIANCE.NS",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 10),
        )


def test_next_open_no_same_bar_lookahead_and_limit_bounds() -> None:
    """Signals at bar t close fill at bar t+1 open, and limit fills respect limit price."""
    from quant.backtest.execution import ExecutionSimulator
    from quant.backtest.types import Order, OrderSide, OrderType

    dates = pd.date_range("2024-02-01", periods=3, freq="B")
    df = pd.DataFrame(
        {
            "open": [100.0, 110.0, 120.0],
            "high": [102.0, 112.0, 122.0],
            "low": [99.0, 109.0, 119.0],
            "close": [101.0, 111.0, 121.0],
            "volume": [100_000] * 3,
        },
        index=dates,
    )
    engine = BacktestEngine(
        BacktestConfig(
            initial_capital=100_000.0,
            execution=ExecutionConfig(
                use_indian_costs=False, commission_bps=0.0, spread_bps=0.0, slippage_bps=0.0
            ),
        )
    )
    engine.run({"TCS.NS": df}, _ToggleStrategy("TCS.NS"))
    buy_fill = next(f for f in engine.fills if f.side == OrderSide.BUY)
    # Bar 0 signal fills at bar 1 open (110.0), not bar 0 close (101.0)
    assert buy_fill.price == pytest.approx(110.0)
    assert buy_fill.timestamp == dates[1].to_pydatetime()

    # Limit order must never breach limit_price despite slippage
    sim = ExecutionSimulator(
        ExecutionConfig(use_indian_costs=False, slippage_bps=50.0, spread_bps=0.0)
    )
    buy_lim = Order(
        symbol="TCS.NS", side=OrderSide.BUY, quantity=10, order_type=OrderType.LIMIT, limit_price=100.2
    )
    fill = sim.simulate_fill(buy_lim, market_price=100.0, bid=99.9, ask=100.1)
    assert fill is not None
    assert fill.price <= 100.2 + 1e-9
