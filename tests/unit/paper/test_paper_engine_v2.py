"""Stage 10 tests for simulated paper trading, live-order guardrails, and persistence."""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from quant.backtest.engine import Strategy
from quant.backtest.types import Order, OrderSide, OrderType
from quant.brokers import LiveTradingProhibitedError, SimulatedPaperBroker
from quant.brokers.alpaca import AlpacaAdapter
from quant.paper.engine import PaperConfig, PaperEngine, create_paper_engine_from_yaml


class _SwitchSignalStrategy(Strategy):
    """Strategy that holds RELIANCE.NS on cycle 1 and rotates to TCS.NS on cycle 2."""

    def __init__(self) -> None:
        self.step = 0

    def generate_signals(self, data: pd.DataFrame, timestamp: datetime) -> pd.Series:
        self.step += 1
        if self.step == 1:
            return pd.Series({"RELIANCE.NS": 1.0, "TCS.NS": 0.0})
        return pd.Series({"RELIANCE.NS": 0.0, "TCS.NS": 1.0})

    def update_positions(self, positions: dict) -> None:
        return None


def test_simulated_paper_broker_guards_live_and_reconciles() -> None:
    """SimulatedPaperBroker blocks live trading and reconciles cash/holdings cleanly."""
    with pytest.raises(LiveTradingProhibitedError):
        SimulatedPaperBroker(live=True)

    async def _run() -> None:
        broker = SimulatedPaperBroker(initial_cash=100_000.0)
        assert await broker.connect() is True

        buy_order = Order(
            order_id="sim-1",
            symbol="RELIANCE.NS",
            side=OrderSide.BUY,
            quantity=10.0,
            order_type=OrderType.MARKET,
            limit_price=2500.0,
        )
        filled = await broker.submit_order(buy_order)
        assert filled.order_id == "sim-1"
        acc = await broker.get_account()
        assert acc["currency"] == "INR"
        assert acc["is_simulated"] is True
        assert acc["cash"] == pytest.approx(75_000.0)
        assert acc["portfolio_value"] == pytest.approx(100_000.0)
        positions = await broker.get_positions()
        assert positions["RELIANCE.NS"].quantity == pytest.approx(10.0)

        # Closing long restores cash cleanly
        sell_order = Order(
            order_id="sim-2",
            symbol="RELIANCE.NS",
            side=OrderSide.SELL,
            quantity=10.0,
            order_type=OrderType.MARKET,
            limit_price=2500.0,
        )
        await broker.submit_order(sell_order)
        acc_after = await broker.get_account()
        assert acc_after["cash"] == pytest.approx(100_000.0)
        assert "RELIANCE.NS" not in await broker.get_positions()
        await broker.disconnect()

    asyncio.run(_run())


def test_alpaca_live_mode_strictly_blocked() -> None:
    """Legacy AlpacaAdapter blocks paper=False live initialization."""
    with pytest.raises(LiveTradingProhibitedError):
        AlpacaAdapter(paper=False)


def test_paper_config_preserves_indian_execution_settings() -> None:
    """PaperConfig.from_dict preserves Indian statutory cost and circuit fields."""
    cfg = PaperConfig.from_dict(
        {
            "broker": "simulated",
            "initial_capital": 250_000,
            "enforce_market_hours": True,
            "use_nse_calendar": True,
            "execution": {
                "use_indian_costs": True,
                "market_impact_bps": 3.5,
                "min_commission": 20.0,
                "circuit_breaker_band_pct": 0.10,
                "circuit_bands": {"INFY.NS": 0.05},
            },
        }
    )
    assert cfg.enforce_market_hours is True
    assert cfg.use_nse_calendar is True
    assert cfg.execution.use_indian_costs is True
    assert cfg.execution.market_impact_bps == pytest.approx(3.5)
    assert cfg.execution.min_commission == pytest.approx(20.0)
    assert cfg.execution.circuit_breaker_band_pct == pytest.approx(0.10)
    assert cfg.execution.circuit_bands == {"INFY.NS": 0.05}


def test_create_paper_engine_from_yaml_blocks_live_trading(tmp_path: Path) -> None:
    """YAML configs attempting to enable live_trading must fail closed."""
    bad_yaml = tmp_path / "live_attempt.yaml"
    bad_yaml.write_text("live_trading:\n  enabled: true\npaper_trading:\n  broker: simulated\n", encoding="utf-8")
    with pytest.raises(LiveTradingProhibitedError):
        create_paper_engine_from_yaml(str(bad_yaml))

    with pytest.raises(LiveTradingProhibitedError):
        PaperEngine(PaperConfig(broker="zerodha_live"))


def test_paper_engine_persists_orders_fills_and_liquidates_dropped_symbol(tmp_path: Path) -> None:
    """PaperEngine records orders/fills in SQLite and liquidates positions omitted by strategy."""
    db_path = tmp_path / "paper.db"
    cfg = PaperConfig(
        initial_capital=500_000.0,
        symbols=["RELIANCE.NS", "TCS.NS"],
        state_db_path=str(db_path),
        max_position_pct=1.0,
        max_gross_exposure=1.0,
        max_net_exposure=1.0,
        checkpoint_interval=1,
    )
    engine = PaperEngine(cfg)
    engine.set_strategy(_SwitchSignalStrategy())

    asyncio.run(engine.run_cycle())
    orders_1 = engine.state.get_orders()
    fills_1 = engine.state.get_fills()
    assert len(orders_1) >= 1
    assert len(fills_1) >= 1
    assert "RELIANCE.NS" in engine.portfolio.positions
    assert engine.portfolio.cash >= 0.0

    # Cycle 2 sets RELIANCE.NS weight to 0 -> must liquidate RELIANCE.NS before buying TCS.NS
    asyncio.run(engine.run_cycle())
    assert "RELIANCE.NS" not in engine.portfolio.positions or engine.portfolio.positions["RELIANCE.NS"].quantity == pytest.approx(0.0)
    assert engine.portfolio.cash >= 0.0


def test_paper_engine_market_hours_and_pre_trade_cash_guard(tmp_path: Path) -> None:
    """IST market-hours check rejects NSE holidays and pre-trade risk blocks shorting/unfunded buys."""
    cfg = PaperConfig(
        initial_capital=10_000.0,
        symbols=["RELIANCE.NS"],
        state_db_path=str(tmp_path / "guard.db"),
        enforce_market_hours=True,
        use_nse_calendar=True,
    )
    engine = PaperEngine(cfg)
    # 2025-01-26 Sunday (and Republic Day) 11:00 IST -> closed
    assert engine.is_within_market_hours(datetime(2025, 1, 26, 11, 0)) is False
    # 2025-01-27 Monday 11:00 IST -> open
    assert engine.is_within_market_hours(datetime(2025, 1, 27, 11, 0)) is True
    # 2025-01-27 Monday 16:00 IST -> closed
    assert engine.is_within_market_hours(datetime(2025, 1, 27, 16, 0)) is False

    # Short sell rejected under long_only
    assert engine._check_pre_trade_risk("RELIANCE.NS", 1.0, 2500.0, OrderSide.SELL) is False
    # Oversized buy exceeding cash rejected
    assert engine._check_pre_trade_risk("RELIANCE.NS", 10.0, 2500.0, OrderSide.BUY) is False
