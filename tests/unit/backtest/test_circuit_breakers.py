"""Unit tests for exchange circuit breaker price bands and delivery microstructure features."""
from __future__ import annotations

import pandas as pd

from quant.backtest.execution import AlmgrenChrissExecutor, ExecutionConfig, ExecutionSimulator
from quant.backtest.types import Order, OrderSide, OrderType
from quant.features.microstructure import delivery_conviction_signal, delivery_percentage


def test_circuit_breaker_halts_at_price_bands():
    """Verify that buy orders at upper circuit and sell orders at lower circuit are halted."""
    config = ExecutionConfig(
        circuit_breaker_band_pct=0.10,  # 10% price band
        spread_bps=0.0,
        slippage_bps=0.0,
    )
    sim = ExecutionSimulator(config)
    prev_close = 100.0

    # Normal order inside price band (105.0) -> executes
    buy_normal = Order(symbol="TCS.NS", side=OrderSide.BUY, quantity=10, order_type=OrderType.MARKET)
    fill_normal = sim.simulate_fill(buy_normal, market_price=105.0, prev_close=prev_close)
    assert fill_normal is not None
    assert fill_normal.price == 105.0

    # Buy order locked at upper circuit (110.0) -> halted / no sellers
    buy_upper = Order(symbol="TCS.NS", side=OrderSide.BUY, quantity=10, order_type=OrderType.MARKET)
    fill_upper = sim.simulate_fill(buy_upper, market_price=110.0, prev_close=prev_close)
    assert fill_upper is None

    # Buy order above upper circuit gap (112.0) -> halted
    buy_gap = Order(symbol="TCS.NS", side=OrderSide.BUY, quantity=10, order_type=OrderType.MARKET)
    fill_gap = sim.simulate_fill(buy_gap, market_price=112.0, prev_close=prev_close)
    assert fill_gap is None

    # Sell order locked at lower circuit (90.0) -> halted / no buyers
    sell_lower = Order(symbol="TCS.NS", side=OrderSide.SELL, quantity=10, order_type=OrderType.MARKET)
    fill_lower = sim.simulate_fill(sell_lower, market_price=90.0, prev_close=prev_close)
    assert fill_lower is None

    # Sell order below lower circuit gap (88.0) -> halted
    sell_gap = Order(symbol="TCS.NS", side=OrderSide.SELL, quantity=10, order_type=OrderType.MARKET)
    fill_sell_gap = sim.simulate_fill(sell_gap, market_price=88.0, prev_close=prev_close)
    assert fill_sell_gap is None


def test_custom_stock_circuit_bands():
    """Verify stock-specific circuit band lookup (e.g. 5% vs 20%)."""
    config = ExecutionConfig(
        circuit_breaker_band_pct=0.20,  # default 20%
        circuit_bands={"SMALLCAP.NS": 0.05},  # 5% band for smallcap
    )
    sim = ExecutionSimulator(config)
    prev_close = 200.0

    # 6% move for SMALLCAP.NS exceeds its 5% band -> halted
    buy_small = Order(symbol="SMALLCAP.NS", side=OrderSide.BUY, quantity=10, order_type=OrderType.MARKET)
    fill_small = sim.simulate_fill(buy_small, market_price=212.0, prev_close=prev_close)
    assert fill_small is None

    # 6% move for NIFTY.NS is within default 20% band -> executes
    buy_index = Order(symbol="NIFTY.NS", side=OrderSide.BUY, quantity=10, order_type=OrderType.MARKET)
    fill_index = sim.simulate_fill(buy_index, market_price=212.0, prev_close=prev_close)
    assert fill_index is not None


def test_delivery_percentage_and_conviction_signal():
    """Verify calculation of delivery percentage and conviction signal."""
    deliv_vol = pd.Series([20000.0, 50000.0, 80000.0, 40000.0])
    total_vol = pd.Series([100000.0, 100000.0, 100000.0, 100000.0])

    deliv_pct = delivery_percentage(deliv_vol, total_vol)
    assert list(deliv_pct) == [0.20, 0.50, 0.80, 0.40]

    # Conviction signal relative to rolling baseline
    conviction = delivery_conviction_signal(deliv_pct, baseline_window=3)
    assert len(conviction) == 4
    # The 0.80 bar is higher than preceding bars, so signal must be positive
    assert conviction.iloc[2] > 0.0


def test_almgren_chriss_nse_adv_calibration():
    """Verify Almgren-Chriss parameter calibration against NSE ADV data."""
    adv = 2_000_000.0  # 2M shares daily volume typical for NSE large-caps
    executor = AlmgrenChrissExecutor.calibrate_from_adv(
        total_shares=50_000.0,
        adv=adv,
        annual_volatility=0.22,
        time_horizon=1.0,
        n_steps=5,
    )

    assert executor.eta > 0
    assert executor.gamma > 0
    trajectory = executor.calculate_trajectory()
    assert len(trajectory) == 6
    assert trajectory.iloc[0]["shares_remaining"] == 50000.0
    assert trajectory.iloc[-1]["shares_remaining"] == 0.0
