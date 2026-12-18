"""Simulated-only Indian paper trading broker adapter."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from quant.backtest.types import Order, OrderSide, OrderStatus, Position
from quant.brokers.base import BrokerAdapter, LiveTradingProhibitedError


class SimulatedPaperBroker(BrokerAdapter):
    """Strictly simulated paper-trading broker adapter for NSE/BSE research."""

    def __init__(self, initial_cash: float = 100_000.0, *, live: bool = False) -> None:
        if live:
            raise LiveTradingProhibitedError(
                "Live order routing is strictly prohibited in AegisQuant V2."
            )
        self.is_simulated = True
        self._connected = False
        self._cash = float(initial_cash)
        self._positions: dict[str, Position] = {}
        self._orders: dict[str, Order] = {}

    async def connect(self) -> bool:
        self._connected = True
        return True

    async def disconnect(self) -> None:
        self._connected = False

    async def submit_order(self, order: Order) -> Order:
        order.status = OrderStatus.FILLED
        order.filled_quantity = order.quantity
        order.avg_fill_price = order.limit_price or 100.0
        self._orders[order.order_id or ""] = order

        symbol = order.symbol
        pos = self._positions.get(symbol, Position(symbol=symbol))
        notional = order.quantity * order.avg_fill_price
        if order.side == OrderSide.BUY:
            new_qty = pos.quantity + order.quantity
            pos.avg_price = (
                (pos.quantity * pos.avg_price + notional) / new_qty if new_qty > 0 else 0.0
            )
            pos.quantity = new_qty
            self._cash -= notional
        else:
            sell_qty = min(pos.quantity, order.quantity)
            pos.quantity = max(0.0, pos.quantity - sell_qty)
            self._cash += sell_qty * order.avg_fill_price
        pos.market_value = pos.quantity * order.avg_fill_price
        self._positions[symbol] = pos
        return order

    async def cancel_order(self, order_id: str) -> bool:
        if order_id in self._orders:
            self._orders[order_id].status = OrderStatus.CANCELLED
            return True
        return False

    async def get_positions(self) -> dict[str, Position]:
        return {k: v for k, v in self._positions.items() if v.quantity > 0}

    async def get_account(self) -> dict[str, Any]:
        pos_val = sum(p.quantity * p.avg_price for p in self._positions.values())
        return {
            "account_id": "paper_nse_simulated",
            "currency": "INR",
            "is_simulated": True,
            "cash": self._cash,
            "portfolio_value": self._cash + pos_val,
            "buying_power": self._cash,
            "status": "SIMULATED",
        }

    async def stream_quotes(self, symbols: list[str]) -> Any:
        for s in symbols:
            yield {
                "symbol": s,
                "bid": 100.0,
                "ask": 100.02,
                "timestamp": datetime.now(UTC).isoformat(),
            }
