"""Tests for Indian statutory + brokerage trade cost model."""
from __future__ import annotations

from datetime import date, datetime

import pytest

from quant.backtest.execution import ExecutionConfig, ExecutionSimulator
from quant.backtest.india_costs import (
    DEFAULT_STT_SCHEDULES,
    IndianCostConfig,
    IndianTradeCostModel,
    OrderSide,
    STTRateSchedule,
    TradeType,
)
from quant.backtest.types import Order, OrderType


def test_stt_schedule_selection():
    """Verify pre- and post-Budget 2026 STT rate schedule selection."""
    assert len(DEFAULT_STT_SCHEDULES) >= 2
    assert all(isinstance(s, STTRateSchedule) for s in DEFAULT_STT_SCHEDULES)

    model = IndianTradeCostModel()

    # Pre-2026 trade date
    sched_2024 = model._stt_schedule_for(date(2024, 6, 15))
    assert sched_2024.futures_sell_pct == 0.0002
    assert sched_2024.options_premium_sell_pct == 0.0010

    # Post-Budget 2026 trade date
    sched_2026 = model._stt_schedule_for(date(2026, 4, 15))
    assert sched_2026.futures_sell_pct == 0.0005
    assert sched_2026.options_premium_sell_pct == 0.0015

    # Out-of-range date before inception
    with pytest.raises(ValueError, match="No STT schedule covers"):
        model._stt_schedule_for(date(1990, 1, 1))


def test_equity_delivery_buy_cost_breakdown():
    """Verify equity delivery BUY statutory cost lines."""
    model = IndianTradeCostModel()
    qty = 100.0
    price = 2500.0
    turnover = qty * price  # 250,000.0

    breakdown = model.compute(
        trade_type=TradeType.EQUITY_DELIVERY,
        side=OrderSide.BUY,
        quantity=qty,
        price=price,
        trade_date=date(2024, 5, 10),
        symbol="RELIANCE.NS",
    )

    expected_stt = round(turnover * 0.001)  # 250.0
    expected_stamp = turnover * 0.00015     # 37.5
    expected_exch = turnover * 0.0000297    # 7.425
    expected_sebi = turnover * 0.0000010    # 0.25
    expected_brokerage = 0.0               # Free for delivery
    expected_gst = expected_exch * 0.18    # 1.3365
    expected_dp = 0.0                      # No DP charge on BUY

    assert breakdown.stt == expected_stt
    assert abs(breakdown.stamp_duty - expected_stamp) < 1e-4
    assert abs(breakdown.exchange_txn_charge - expected_exch) < 1e-4
    assert abs(breakdown.sebi_turnover_fee - expected_sebi) < 1e-4
    assert breakdown.brokerage == expected_brokerage
    assert abs(breakdown.gst - expected_gst) < 1e-4
    assert breakdown.dp_charge == expected_dp

    expected_total = (
        expected_stt
        + expected_stamp
        + expected_exch
        + expected_sebi
        + expected_brokerage
        + expected_gst
        + expected_dp
    )
    assert abs(breakdown.total - expected_total) < 1e-4


def test_equity_delivery_sell_cost_breakdown_and_dp_gating():
    """Verify equity delivery SELL costs including once-per-scrip DP charge."""
    model = IndianTradeCostModel()
    qty = 100.0
    price = 2600.0
    turnover = qty * price  # 260,000.0

    # First sell of the day for scrip: DP charge applies
    b_first = model.compute(
        trade_type=TradeType.EQUITY_DELIVERY,
        side=OrderSide.SELL,
        quantity=qty,
        price=price,
        trade_date=date(2024, 5, 10),
        symbol="RELIANCE.NS",
        is_last_sell_of_day_for_scrip=True,
    )
    assert b_first.dp_charge == 15.0
    assert b_first.stamp_duty == 0.0  # Stamp duty is buy-side only
    assert b_first.stt == round(turnover * 0.001)

    # Subsequent sell of the day for same scrip: DP charge gated out
    b_second = model.compute(
        trade_type=TradeType.EQUITY_DELIVERY,
        side=OrderSide.SELL,
        quantity=qty,
        price=price,
        trade_date=date(2024, 5, 10),
        symbol="RELIANCE.NS",
        is_last_sell_of_day_for_scrip=False,
    )
    assert b_second.dp_charge == 0.0
    assert b_first.total - b_second.total == 15.0


def test_equity_intraday_costs():
    """Verify intraday equity costs: buy has stamp duty, sell has STT, ₹20 brokerage."""
    model = IndianTradeCostModel()
    qty = 50.0
    price = 1000.0

    # Intraday BUY
    b_buy = model.compute(
        trade_type=TradeType.EQUITY_INTRADAY,
        side=OrderSide.BUY,
        quantity=qty,
        price=price,
        trade_date=date(2024, 5, 10),
        symbol="TCS.NS",
    )
    assert b_buy.stt == 0.0
    assert b_buy.stamp_duty > 0.0
    assert b_buy.brokerage == 20.0
    assert b_buy.dp_charge == 0.0

    # Intraday SELL
    b_sell = model.compute(
        trade_type=TradeType.EQUITY_INTRADAY,
        side=OrderSide.SELL,
        quantity=qty,
        price=price,
        trade_date=date(2024, 5, 10),
        symbol="TCS.NS",
    )
    assert b_sell.stt > 0.0
    assert b_sell.stamp_duty == 0.0
    assert b_sell.brokerage == 20.0
    assert b_sell.dp_charge == 0.0


def test_fo_lot_size_enforcement():
    """Verify that F&O orders enforce lot sizes when configured."""
    config = IndianCostConfig(lot_sizes={"NIFTY": 50, "BANKNIFTY": 15})
    model = IndianTradeCostModel(config)

    # Valid lot size
    breakdown = model.compute(
        trade_type=TradeType.FUTURES,
        side=OrderSide.BUY,
        quantity=100.0,
        price=22000.0,
        trade_date=date(2024, 5, 10),
        symbol="NIFTY",
    )
    assert breakdown.total > 0.0

    # Invalid non-multiple quantity
    with pytest.raises(ValueError, match="not a multiple of exchange lot size"):
        model.compute(
            trade_type=TradeType.FUTURES,
            side=OrderSide.BUY,
            quantity=75.0,
            price=22000.0,
            trade_date=date(2024, 5, 10),
            symbol="NIFTY",
        )


def test_execution_simulator_indian_costs_wiring():
    """Verify ExecutionSimulator wires IndianTradeCostModel into Fill records."""
    exec_cfg = ExecutionConfig(
        use_indian_costs=True,
        spread_bps=0.0,
        slippage_bps=0.0,
    )
    sim = ExecutionSimulator(exec_cfg)

    order = Order(
        symbol="INFY.NS",
        side=OrderSide.BUY,
        quantity=100.0,
        order_type=OrderType.MARKET,
        timestamp=datetime(2024, 6, 1, 10, 0),
    )

    fill = sim.simulate_fill(
        order=order,
        market_price=1500.0,
        timestamp=datetime(2024, 6, 1, 10, 0),
    )

    assert fill is not None
    assert fill.cost_breakdown is not None
    assert fill.commission == fill.cost_breakdown.total
    assert fill.cost_breakdown.stt == round(100.0 * 1500.0 * 0.001)
    assert fill.cost_breakdown.brokerage == 0.0  # delivery free
