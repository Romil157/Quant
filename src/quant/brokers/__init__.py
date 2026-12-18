"""Broker adapter interfaces (strictly simulated paper-trading backends)."""
from quant.brokers.base import BrokerAdapter, LiveTradingProhibitedError
from quant.brokers.simulated import SimulatedPaperBroker

__all__ = [
    "BrokerAdapter",
    "LiveTradingProhibitedError",
    "SimulatedPaperBroker",
]
