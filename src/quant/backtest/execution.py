"""Execution simulator with transaction cost modeling."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from quant.backtest.india_costs import (
    IndianCostConfig,
    IndianTradeCostModel,
    TradeCostBreakdown,
    TradeType,
)
from quant.backtest.types import Fill, Order, OrderSide, OrderType


@dataclass
class ExecutionConfig:
    """Execution cost configuration."""
    commission_bps: float = 2.0      # Legacy commission in basis points (used if use_indian_costs=False)
    spread_bps: float = 1.0          # Bid-ask spread in basis points
    slippage_bps: float = 2.0        # Slippage in basis points
    market_impact_bps: float = 0.0   # Market impact in basis points (per 1% ADV)
    min_commission: float = 0.0      # Minimum commission per trade
    fill_probability: float = 1.0    # Probability of fill for limit orders (0-1)
    partial_fill_prob: float = 0.0   # Probability of partial fill
    use_indian_costs: bool = True    # Active Indian statutory + brokerage cost stack
    indian_cost_config: IndianCostConfig | None = None
    cost_model: IndianTradeCostModel | None = None
    circuit_breaker_band_pct: float | None = 0.20  # Price band limit (e.g. 0.02, 0.05, 0.10, 0.20)
    circuit_bands: dict[str, float] = field(default_factory=dict)


class ExecutionSimulator:
    """Simulates order execution with realistic costs and statutory Indian charges."""

    def __init__(self, config: ExecutionConfig):
        self.config = config
        self.rng = np.random.default_rng(42)
        if self.config.cost_model is not None:
            self.cost_model: IndianTradeCostModel | None = self.config.cost_model
        elif self.config.use_indian_costs:
            self.cost_model = IndianTradeCostModel(self.config.indian_cost_config)
        else:
            self.cost_model = None

    def simulate_fill(
        self,
        order: Order,
        market_price: float,
        bid: float | None = None,
        ask: float | None = None,
        volume: float = 0.0,
        adv: float = 0.0,
        timestamp: datetime | None = None,
        prev_close: float | None = None,
        is_last_sell_of_day_for_scrip: bool = True,
    ) -> Fill | None:
        """
        Simulate order fill with transaction costs and exchange rules.

        Args:
            order: Order to fill
            market_price: Current market price (mid)
            bid: Current bid price
            ask: Current ask price
            volume: Current bar volume
            adv: Average daily volume for market impact
            timestamp: Simulation timestamp for the fill
            prev_close: Previous bar closing price for circuit breaker checks
            is_last_sell_of_day_for_scrip: Gating flag for DP charge on delivery sell

        Returns:
            Fill if order executes, None otherwise
        """
        # Circuit breaker check: halt fill if price hits or breaches price bands
        if prev_close is not None and prev_close > 0:
            band = self.config.circuit_bands.get(order.symbol, self.config.circuit_breaker_band_pct)
            if band is not None and band > 0:
                upper_circuit = prev_close * (1.0 + band)
                lower_circuit = prev_close * (1.0 - band)
                eps = 1e-7
                if order.side == OrderSide.BUY and market_price >= (upper_circuit - eps):
                    # Locked at upper circuit; no sellers available
                    return None
                if order.side == OrderSide.SELL and market_price <= (lower_circuit + eps):
                    # Locked at lower circuit; no buyers available
                    return None

        # Determine fill probability
        if order.order_type == OrderType.LIMIT:
            if self.rng.random() > self.config.fill_probability:
                return None

            # Check if limit price is reached
            if (
                order.side == OrderSide.BUY
                and order.limit_price is not None
                and ask is not None
                and order.limit_price < ask
            ):
                return None
            if (
                order.side == OrderSide.SELL
                and order.limit_price is not None
                and bid is not None
                and order.limit_price > bid
            ):
                return None

        # Determine execution price
        if order.order_type == OrderType.MARKET:
            exec_price = self._get_market_execution_price(order, market_price, bid, ask)
            exec_price = self._apply_slippage(exec_price, order.side)
            exec_price = self._apply_market_impact(exec_price, order.side, order.remaining_quantity, adv)
        else:
            # Limit order fills at limit price (or better) and must never breach limit_price
            exec_price = order.limit_price or market_price
            if order.side == OrderSide.BUY:
                exec_price = min(exec_price, ask or market_price)
                exec_price = self._apply_slippage(exec_price, order.side)
                exec_price = self._apply_market_impact(exec_price, order.side, order.remaining_quantity, adv)
                if order.limit_price is not None:
                    exec_price = min(exec_price, order.limit_price)
            else:
                exec_price = max(exec_price, bid or market_price)
                exec_price = self._apply_slippage(exec_price, order.side)
                exec_price = self._apply_market_impact(exec_price, order.side, order.remaining_quantity, adv)
                if order.limit_price is not None:
                    exec_price = max(exec_price, order.limit_price)

        # Re-check circuit breaker on final executed price
        if prev_close is not None and prev_close > 0:
            band = self.config.circuit_bands.get(order.symbol, self.config.circuit_breaker_band_pct)
            if band is not None and band > 0:
                upper_circuit = prev_close * (1.0 + band)
                lower_circuit = prev_close * (1.0 - band)
                eps = 1e-7
                if order.side == OrderSide.BUY and exec_price >= (upper_circuit - eps):
                    return None
                if order.side == OrderSide.SELL and exec_price <= (lower_circuit + eps):
                    return None

        # Determine fill quantity (against remaining_quantity for partial fills)
        target_qty = order.remaining_quantity if order.remaining_quantity > 0 else order.quantity
        fill_qty = target_qty
        if self.rng.random() < self.config.partial_fill_prob:
            fill_qty = target_qty * self.rng.uniform(0.1, 0.9)

        fill_time = timestamp or order.timestamp or datetime.now()

        # Calculate costs: Indian statutory + brokerage or legacy bps commission
        cost_breakdown: TradeCostBreakdown | None = None
        trade_type = getattr(order, "trade_type", TradeType.EQUITY_DELIVERY)

        if self.cost_model is not None:
            trade_d = fill_time.date() if isinstance(fill_time, datetime) else date.today()
            order_side = OrderSide.BUY if order.side in (OrderSide.BUY, "buy") else OrderSide.SELL
            is_exercise = getattr(order, "is_option_exercise", False)

            cost_breakdown = self.cost_model.compute(
                trade_type=trade_type,
                side=order_side,
                quantity=fill_qty,
                price=exec_price,
                trade_date=trade_d,
                symbol=order.symbol,
                is_option_exercise=is_exercise,
                is_last_sell_of_day_for_scrip=is_last_sell_of_day_for_scrip,
            )
            commission = cost_breakdown.total
        else:
            commission = self._calculate_commission(fill_qty, exec_price)

        return Fill(
            order_id=order.order_id or "",
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            price=exec_price,
            timestamp=fill_time,
            commission=commission,
            cost_breakdown=cost_breakdown,
            trade_type=trade_type,
        )

    def _get_market_execution_price(
        self,
        order: Order,
        mid: float,
        bid: float | None,
        ask: float | None,
    ) -> float:
        """Get execution price for market order."""
        if order.side == OrderSide.BUY:
            return ask if ask is not None else mid * (1 + self.config.spread_bps / 20000)
        else:
            return bid if bid is not None else mid * (1 - self.config.spread_bps / 20000)

    def _apply_slippage(self, price: float, side: OrderSide) -> float:
        """Apply slippage to execution price."""
        slippage = price * self.config.slippage_bps / 10000
        if side == OrderSide.BUY:
            return price + slippage
        else:
            return price - slippage

    def _apply_market_impact(
        self,
        price: float,
        side: OrderSide,
        quantity: float,
        adv: float,
    ) -> float:
        """Apply market impact based on order size relative to ADV."""
        if adv <= 0 or self.config.market_impact_bps <= 0:
            return price

        participation = quantity / adv
        impact = price * self.config.market_impact_bps / 10000 * participation

        if side == OrderSide.BUY:
            return price + impact
        else:
            return price - impact

    def _calculate_commission(self, quantity: float, price: float) -> float:
        """Calculate commission."""
        notional = quantity * price
        commission = notional * self.config.commission_bps / 10000
        return max(commission, self.config.min_commission)


class AlmgrenChrissExecutor:
    """Optimal multi-period execution trajectory scheduler (Almgren & Chriss 2000).

    Balances temporary and permanent market impact costs against inventory variance risk.
    """

    def __init__(
        self,
        total_shares: float,
        time_horizon: float = 1.0,
        n_steps: int = 10,
        sigma: float = 0.02,
        eta: float = 1e-4,
        gamma: float = 1e-5,
        risk_aversion: float = 1e-5,
    ):
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if time_horizon <= 0:
            raise ValueError("time_horizon must be strictly positive")

        self.total_shares = float(total_shares)
        self.time_horizon = float(time_horizon)
        self.n_steps = int(n_steps)
        self.sigma = float(sigma)
        self.eta = float(max(1e-9, eta))
        self.gamma = float(gamma)
        self.risk_aversion = float(risk_aversion)
        self.tau = self.time_horizon / self.n_steps

    @classmethod
    def calibrate_from_adv(
        cls,
        total_shares: float,
        adv: float,
        annual_volatility: float = 0.20,
        time_horizon: float = 1.0,
        n_steps: int = 10,
        risk_aversion: float = 1e-5,
    ) -> AlmgrenChrissExecutor:
        """
        Calibrate eta and gamma impact coefficients from empirical NSE ADV data.

        Recalibrates market impact parameters against Indian equity liquidity profiles:
        - daily_sigma = annual_volatility / sqrt(252)
        - eta ~ (0.10 * daily_sigma) / (0.01 * adv)
        - gamma ~ (0.05 * daily_sigma) / adv
        """
        daily_sigma = float(annual_volatility / np.sqrt(252.0))
        safe_adv = max(10_000.0, float(adv))
        eta = float((0.10 * daily_sigma) / (0.01 * safe_adv))
        gamma = float((0.05 * daily_sigma) / safe_adv)
        return cls(
            total_shares=total_shares,
            time_horizon=time_horizon,
            n_steps=n_steps,
            sigma=daily_sigma,
            eta=eta,
            gamma=gamma,
            risk_aversion=risk_aversion,
        )

    def calculate_trajectory(self) -> pd.DataFrame:
        """Calculate the optimal inventory holding path and trading schedule.

        Returns:
            DataFrame with columns:
            - step: Step index (0 to N)
            - time: Elapsed time
            - shares_remaining: Inventory remaining at beginning of step
            - shares_traded: Slices to trade during step
            - fraction_remaining: Percent of initial position remaining
        """
        x0 = self.total_shares
        t_total = self.time_horizon
        n = self.n_steps
        tau = self.tau

        # Half-life parameter kappa:
        # arccosh(tau^2 * lambda * sigma^2 / (2 * eta) + 1) / tau
        arg = (tau ** 2 * self.risk_aversion * (self.sigma ** 2)) / (2.0 * self.eta) + 1.0
        kappa = float(np.arccosh(max(1.0, arg)) / tau)

        steps = list(range(n + 1))
        times = [j * tau for j in steps]
        holdings: list[float] = []

        for j in steps:
            t_j = j * tau
            if abs(kappa) < 1e-8:
                # Linear TWAP when risk aversion is zero
                x_j = x0 * (1.0 - t_j / t_total)
            else:
                sinh_denom = float(np.sinh(kappa * t_total))
                if abs(sinh_denom) < 1e-12 or np.isinf(sinh_denom):
                    x_j = x0 * float(np.exp(-kappa * t_j)) if j < n else 0.0
                else:
                    x_j = x0 * float(np.sinh(kappa * (t_total - t_j)) / sinh_denom)
            holdings.append(x_j)

        # Force exact boundary condition at final horizon
        holdings[-1] = 0.0

        # Child trade slices: n_j = x_{j-1} - x_j
        trades = [0.0]
        for j in range(1, n + 1):
            trade_size = holdings[j - 1] - holdings[j]
            trades.append(trade_size)

        fractions = [h / x0 if abs(x0) > 0 else 0.0 for h in holdings]

        return pd.DataFrame({
            "step": steps,
            "time": times,
            "shares_remaining": holdings,
            "shares_traded": trades,
            "fraction_remaining": fractions,
        })

