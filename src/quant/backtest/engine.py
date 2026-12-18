"""Event-driven backtesting engine."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd

from quant.backtest.execution import ExecutionConfig, ExecutionSimulator
from quant.backtest.india_costs import TradeType
from quant.backtest.types import (
    Account,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Portfolio,
    Trade,
)
from quant.data.calendar import NSEHolidayCalendar, is_trading_day
from quant.portfolio.construction import (
    ConstructionMethod,
    PortfolioConstraints,
    black_litterman,
    equal_weight,
    hierarchical_risk_parity,
    inverse_volatility,
    maximum_diversification,
    maximum_sharpe,
    mean_cvar_portfolio,
    mean_variance,
    minimum_variance,
    risk_parity,
    volatility_targeting,
)


@dataclass
class BacktestConfig:
    """Backtest configuration."""
    initial_capital: float = 1_000_000
    start_date: str | None = None
    end_date: str | None = None
    timeframe: str = "1d"

    # Execution
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    execution_timing: Literal["next_open", "same_close"] = "next_open"

    # Portfolio
    construction_method: ConstructionMethod = ConstructionMethod.EQUAL_WEIGHT
    portfolio_constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)

    # Risk
    max_drawdown: float = 0.20
    max_drawdown_action: str = "reduce_exposure"

    # Benchmark
    benchmark_symbols: list[str] = field(default_factory=list)

    # Financing and Carry
    borrow_fee_bps: float = 0.0
    cash_interest_bps: float = 0.0
    margin_interest_bps: float = 0.0
    lot_size: int = 1
    min_order_notional: float = 0.0

    # Exchange calendar
    use_nse_calendar: bool = False
    nse_calendar: NSEHolidayCalendar | None = None


class Strategy:
    """Base strategy class."""

    def generate_signals(
        self,
        data: pd.DataFrame,
        current_time: datetime,
    ) -> pd.Series:
        """
        Generate signals for current bar.

        Returns:
            Series with symbol as index and signal strength (-1 to 1) as values
        """
        raise NotImplementedError


class BacktestEngine:
    """Event-driven backtesting engine."""

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.execution = ExecutionSimulator(config.execution)

        # State
        self.portfolio = Portfolio(cash=config.initial_capital, initial_capital=config.initial_capital)
        self.current_time: datetime | None = None
        self.current_open: dict[str, float] = {}
        self.current_prices: dict[str, float] = {}
        self.current_bid: dict[str, float] = {}
        self.current_ask: dict[str, float] = {}
        # Price and volume history for volatility/covariance/impact calculations
        self.price_history: dict[str, list[float]] = {}
        self.current_volume: dict[str, float] = {}
        self.volume_history: dict[str, list[float]] = {}

        # History & pending queue
        self.orders: list[Order] = []
        self.pending_orders: list[Order] = []
        self.fills: list[Fill] = []
        self.account_history: list[Account] = []
        self.trades: list[Trade] = []
        self.daily_returns: list[float] = []
        self.equity_curve: list[float] = []

        # Risk
        self.peak_equity = config.initial_capital
        self.max_drawdown_hit = False
        self.insolvency_hit = False
        self._risk_reduced_this_bar = False

        # Strategy & validation tracking
        self.strategy: Strategy | None = None
        self.target_weights_history: list[dict[str, float]] = []

        # Indian statutory DP charge tracking (per scrip per sell day)
        self._delivery_scrips_sold_today: set[str] = set()
        self._current_trade_date: date | None = None
        self._entry_times: dict[str, datetime] = {}

    def set_strategy(self, strategy: Strategy) -> None:
        self.strategy = strategy

    def run(
        self,
        data: dict[str, pd.DataFrame],
        strategy: Strategy | None = None,
    ) -> dict:
        """
        Run backtest on provided data.

        Args:
            data: Dict of symbol -> DataFrame with OHLCV data
            strategy: Optional strategy (uses self.strategy if not provided)

        Returns:
            Dict with backtest results
        """
        if strategy:
            self.set_strategy(strategy)

        if not self.strategy:
            raise ValueError("No strategy set")

        # Align data to common timeline
        aligned_data = self._align_data(data)

        # Restrict to NSE trading days when the exchange calendar is enabled.
        # This skips statutory NSE holidays and keeps Muhurat (Diwali) trading
        # sessions as valid trading days, matching the India-native session model.
        if self.config.use_nse_calendar:
            cal = self.config.nse_calendar or NSEHolidayCalendar()
            trading_mask = aligned_data.index.to_series().apply(
                lambda ts: is_trading_day(ts, cal)
            )
            aligned_data = aligned_data.loc[trading_mask]
            if aligned_data.empty:
                raise ValueError(
                    "No NSE trading days remain in the requested range after "
                    "applying the exchange calendar. Check start/end dates."
                )

        # Run simulation bar by bar
        if self.config.execution_timing not in ("next_open", "same_close"):
            raise ValueError(
                f"Invalid execution_timing {self.config.execution_timing!r}; expected 'next_open' or 'same_close'"
            )

        for timestamp_raw, bar_data in aligned_data.iterrows():
            ts: datetime = timestamp_raw if isinstance(timestamp_raw, datetime) else pd.Timestamp(timestamp_raw).to_pydatetime()
            self.current_time = ts
            self._risk_reduced_this_bar = False
            bar_d = ts.date()
            if self._current_trade_date != bar_d:
                self._current_trade_date = bar_d
                self._delivery_scrips_sold_today.clear()
            self._update_market_data(bar_data)

            # Execute orders queued from prior bars at this bar's open (no same-bar close look-ahead)
            if self.pending_orders:
                self._execute_pending_orders(ts)

            # Mark to market
            self.portfolio.mark_to_market(self.current_prices)

            # Risk checks
            self._check_risk_limits()
            self.portfolio.mark_to_market(self.current_prices)

            # Synchronize current open positions with strategy
            if hasattr(self.strategy, "update_positions"):
                active_pos_map = {s: p.quantity for s, p in self.portfolio.positions.items() if p.quantity != 0}
                self.strategy.update_positions(active_pos_map)

            # Generate signals - convert Series to DataFrame for strategy
            bar_df = bar_data.to_frame().T
            bar_df.index = [ts]
            signals = self.strategy.generate_signals(bar_df, ts)

            # Portfolio construction
            target_weights = self._construct_portfolio(signals)
            if len(target_weights) > 0:
                self.target_weights_history.append(target_weights.to_dict())

            # Rebalance unless risk-limit reduction fired on this bar
            if not self._risk_reduced_this_bar:
                self._rebalance(target_weights)
            self.portfolio.mark_to_market(self.current_prices)

            # Record state
            self._record_state()

        # Finalize & validate
        results = self._generate_results()
        self._validate_results(results)
        return results

    def _align_data(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Align multi-symbol data to common timeline using union of dates."""
        all_indices = [df.index for df in data.values() if len(df) > 0]
        if not all_indices:
            return pd.DataFrame()

        base_index = all_indices[0]
        for idx in all_indices[1:]:
            base_index = base_index.union(idx)
        base_index = base_index.sort_values()

        # Reindex all to base index: forward-fill prices, but fill missing volume with 0.0
        aligned = {}
        for symbol, df in data.items():
            reindexed = df.reindex(base_index)
            price_cols = [c for c in reindexed.columns if c != "volume"]
            if price_cols:
                reindexed[price_cols] = reindexed[price_cols].ffill()
            if "volume" in reindexed.columns:
                reindexed["volume"] = reindexed["volume"].fillna(0.0)
            aligned[symbol] = reindexed

        # Create multi-index DataFrame with (symbol, field) columns
        return pd.concat(aligned, axis=1)

    def _update_market_data(self, bar_data: pd.Series) -> None:
        """Update current market prices from bar data (row) on every bar."""
        bar_bids: dict[str, float] = {}
        bar_asks: dict[str, float] = {}

        for col in bar_data.index:
            if isinstance(col, tuple):
                symbol, field = col
            else:
                continue

            val = bar_data[col]
            if pd.isna(val):
                continue

            if field == "open":
                self.current_open[symbol] = float(val)
            elif field == "close":
                self.current_prices[symbol] = float(val)
            elif field == "volume":
                self.current_volume[symbol] = float(val)
            elif field == "bid":
                bar_bids[symbol] = float(val)
            elif field == "ask":
                bar_asks[symbol] = float(val)

        # Recompute bid/ask on EVERY bar using explicit bar quotes or execution spread_bps.
        half_spread = max(0.0, self.config.execution.spread_bps) / 20000.0
        for symbol, close_px in self.current_prices.items():
            self.current_bid[symbol] = bar_bids.get(symbol, close_px * (1.0 - half_spread))
            self.current_ask[symbol] = bar_asks.get(symbol, close_px * (1.0 + half_spread))

        # Update price and volume history for volatility/covariance/impact calculations
        for symbol, price in self.current_prices.items():
            if symbol not in self.price_history:
                self.price_history[symbol] = []
            self.price_history[symbol].append(price)

        for symbol, vol in self.current_volume.items():
            if symbol not in self.volume_history:
                self.volume_history[symbol] = []
            self.volume_history[symbol].append(vol)

    def _check_risk_limits(self) -> None:
        """Check and enforce risk limits."""
        current_equity = self.portfolio.total_value

        # Update peak
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
            # Recovered to a new peak -> re-arm the drawdown tripwire.
            self.max_drawdown_hit = False

        # Check drawdown
        if self.peak_equity <= 0:
            return
        drawdown = (self.peak_equity - current_equity) / self.peak_equity
        if drawdown > self.config.max_drawdown:
            if self.config.max_drawdown_action == "reduce_exposure" and not self.max_drawdown_hit:
                self._risk_reduced_this_bar = True
                # Reduce every open position by half once per drawdown episode.
                for symbol, pos in list(self.portfolio.positions.items()):
                    if pos.quantity == 0:
                        continue
                    price = self.current_prices.get(symbol)
                    if not price or price <= 0:
                        continue
                    reduce_qty = abs(pos.quantity) / 2.0
                    if reduce_qty <= 0:
                        continue
                    side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
                    order = Order(
                        symbol=symbol,
                        side=side,
                        quantity=reduce_qty,
                        order_type=OrderType.MARKET,
                        timestamp=self.current_time,
                        signal_timestamp=self.current_time,
                    )
                    if self.config.execution_timing == "next_open":
                        self._queue_order(order)
                    else:
                        self._submit_order(order)
            self.max_drawdown_hit = True

    def _get_rolling_expected_returns(self, symbols: list[str], window: int = 60) -> pd.Series:
        """Calculate rolling expected returns for each symbol from price history."""
        expected_returns: dict[str, float] = {}
        for symbol in symbols:
            if symbol in self.price_history and len(self.price_history[symbol]) > 1:
                prices = pd.Series(self.price_history[symbol])
                returns = prices.pct_change().dropna()
                if len(returns) > 0:
                    exp_ret = returns.iloc[-window:].mean()
                    expected_returns[symbol] = exp_ret if not np.isnan(exp_ret) else 0.0
                else:
                    expected_returns[symbol] = 0.0
            else:
                expected_returns[symbol] = 0.0
        return pd.Series(expected_returns, index=symbols)

    def _get_rolling_covariance(self, symbols: list[str], window: int = 60) -> pd.DataFrame:
        """Calculate rolling covariance matrix for symbols from price history with shrinkage."""
        return_dict = {}
        for symbol in symbols:
            if symbol in self.price_history and len(self.price_history[symbol]) > 1:
                prices = pd.Series(self.price_history[symbol])
                returns = prices.pct_change().dropna()
                if len(returns) > 0:
                    return_dict[symbol] = returns

        return_matrix = pd.DataFrame(return_dict)

        if len(return_matrix) < 2 or len(return_matrix.columns) < len(symbols):
            # Compute individual variances where possible
            variances = []
            for s in symbols:
                if s in return_matrix and len(return_matrix[s]) > 1:
                    v = float(np.var(return_matrix[s].to_numpy(dtype=float), ddof=1))
                    variances.append(v if v > 1e-8 and not np.isnan(v) else 0.0004)
                else:
                    variances.append(0.0004)
            return pd.DataFrame(np.diag(variances), index=symbols, columns=symbols)

        # Use available history up to window
        recent_returns = return_matrix.iloc[-window:]
        cov_df = recent_returns.cov().reindex(index=symbols, columns=symbols).fillna(0.0)
        cov_val = np.asarray(cov_df.to_numpy(), dtype=float)
        diag_var = np.diag(np.diag(cov_val))
        for i in range(len(symbols)):
            if diag_var[i, i] <= 1e-8 or np.isnan(diag_var[i, i]):
                diag_var[i, i] = 0.0004
                cov_val[i, i] = 0.0004

        shrinkage = 0.15 if len(recent_returns) < window else 0.01
        shrunk_cov = (1.0 - shrinkage) * cov_val + shrinkage * diag_var
        return pd.DataFrame(shrunk_cov, index=symbols, columns=symbols)

    def _construct_portfolio(self, signals: pd.Series) -> pd.Series:
        """Construct target portfolio from signals."""
        # Filter active signals
        active_signals = signals[signals != 0]

        if len(active_signals) == 0:
            closing_symbols = [
                s for s in signals.index
                if signals[s] == 0 and self.portfolio.positions.get(s) and self.portfolio.positions[s].quantity != 0
            ]
            if closing_symbols:
                return pd.Series(0.0, index=closing_symbols)
            return pd.Series(dtype=float)

        symbols = list(active_signals.index)

        # Map construction method
        method = self.config.construction_method
        constraints = self.config.portfolio_constraints

        # Preserve signal directions when long_only=False across optimizer methods
        signs = np.sign(active_signals)

        if method == ConstructionMethod.EQUAL_WEIGHT:
            return equal_weight(active_signals, constraints)

        elif method == ConstructionMethod.INVERSE_VOLATILITY:
            volatilities = {}
            for symbol in symbols:
                if symbol in self.price_history and len(self.price_history[symbol]) > 1:
                    prices = pd.Series(self.price_history[symbol])
                    returns = prices.pct_change().dropna()
                    if len(returns) > 1:
                        vol = returns.iloc[-20:].std()
                        volatilities[symbol] = vol if not np.isnan(vol) and vol > 1e-6 else 0.02
                    else:
                        volatilities[symbol] = 0.02
                else:
                    volatilities[symbol] = 0.02
            vol_series = pd.Series(volatilities, index=symbols)
            return inverse_volatility(active_signals, vol_series, constraints)

        elif method == ConstructionMethod.VOLATILITY_TARGETING:
            volatilities = {}
            for symbol in symbols:
                if symbol in self.price_history and len(self.price_history[symbol]) > 1:
                    prices = pd.Series(self.price_history[symbol])
                    returns = prices.pct_change().dropna()
                    if len(returns) > 1:
                        vol = returns.iloc[-20:].std()
                        volatilities[symbol] = vol if not np.isnan(vol) and vol > 1e-6 else 0.02
                    else:
                        volatilities[symbol] = 0.02
                else:
                    volatilities[symbol] = 0.02
            vol_series = pd.Series(volatilities, index=symbols)
            target = constraints.target_volatility or 0.15
            return volatility_targeting(active_signals, vol_series, target, constraints)

        elif method == ConstructionMethod.RISK_PARITY:
            cov_df = self._get_rolling_covariance(symbols, window=60)
            w = risk_parity(cov_df, constraints)
            return w if constraints.long_only else (w * signs)

        elif method == ConstructionMethod.MINIMUM_VARIANCE:
            cov_df = self._get_rolling_covariance(symbols, window=60)
            w = minimum_variance(cov_df, constraints)
            return w if constraints.long_only else (w * signs)

        elif method == ConstructionMethod.MEAN_VARIANCE:
            expected_returns = self._get_rolling_expected_returns(symbols, window=60)
            cov_df = self._get_rolling_covariance(symbols, window=60)
            risk_aversion = getattr(constraints, 'risk_aversion', 1.0)
            if not constraints.long_only:
                expected_returns = expected_returns.abs() * signs
            return mean_variance(expected_returns, cov_df, risk_aversion, constraints)

        elif method == ConstructionMethod.MAXIMUM_SHARPE:
            expected_returns = self._get_rolling_expected_returns(symbols, window=60)
            cov_df = self._get_rolling_covariance(symbols, window=60)
            risk_free_rate = getattr(constraints, 'risk_free_rate', 0.0)
            if not constraints.long_only:
                expected_returns = expected_returns.abs() * signs
            return maximum_sharpe(expected_returns, cov_df, risk_free_rate, constraints)

        elif method == ConstructionMethod.HIERARCHICAL_RISK_PARITY:
            cov_df = self._get_rolling_covariance(symbols, window=60)
            w = hierarchical_risk_parity(cov_df, constraints)
            return w if constraints.long_only else (w * signs)

        elif method == ConstructionMethod.MAXIMUM_DIVERSIFICATION:
            cov_df = self._get_rolling_covariance(symbols, window=60)
            w = maximum_diversification(cov_df, constraints)
            return w if constraints.long_only else (w * signs)

        elif method == ConstructionMethod.MEAN_CVAR:
            returns_dict: dict[str, pd.Series] = {}
            for s in symbols:
                if s in self.price_history and len(self.price_history[s]) > 1:
                    returns_dict[s] = pd.Series(self.price_history[s]).pct_change().dropna().iloc[-60:]
            returns_df = pd.DataFrame(returns_dict).dropna()
            if len(returns_df) >= 10:
                alpha = getattr(constraints, 'confidence_level', 0.95)
                target_ret = getattr(constraints, 'target_return', None)
                w = mean_cvar_portfolio(returns_df, alpha=alpha, target_return=target_ret, constraints=constraints)
                return w if constraints.long_only else (w * signs)
            cov_df = self._get_rolling_covariance(symbols, window=60)
            w = minimum_variance(cov_df, constraints)
            return w if constraints.long_only else (w * signs)

        elif method == ConstructionMethod.BLACK_LITTERMAN:
            cov_df = self._get_rolling_covariance(symbols, window=60)
            mkt_w = pd.Series(1.0 / len(symbols), index=symbols)
            p_mat = np.eye(len(symbols))
            exp_ret = self._get_rolling_expected_returns(symbols, window=60)
            if not constraints.long_only:
                exp_ret = exp_ret.abs() * signs
            q_vec = exp_ret.to_numpy()
            return black_litterman(cov_df, mkt_w, p_mat, q_vec, constraints=constraints)

        else:
            # Default to equal weight
            return equal_weight(active_signals, constraints)

    def _is_cash_only(self) -> bool:
        """Return True when portfolio cannot borrow cash or short-sell."""
        return (
            self.config.portfolio_constraints.long_only
            and self.config.portfolio_constraints.max_gross_exposure <= 1.0 + 1e-9
            and self.config.margin_interest_bps <= 0.0
        )

    def _estimate_buy_cost_rate(self) -> float:
        """Conservative fractional transaction cost buffer for buy sizing."""
        exec_cfg = self.config.execution
        slip_spread = (max(0.0, exec_cfg.spread_bps) / 20000.0) + (max(0.0, exec_cfg.slippage_bps) / 10000.0)
        if exec_cfg.use_indian_costs:
            # Delivery STT (0.1%) + Stamp (0.015%) + NSE/SEBI/GST (~0.005%) + buffer
            return 0.00125 + slip_spread
        return (max(0.0, exec_cfg.commission_bps) / 10000.0) + slip_spread

    def _rebalance(self, target_weights: pd.Series) -> None:
        """Rebalance portfolio to target weights, liquidating any dropped open positions."""
        if len(target_weights) == 0:
            return

        self.portfolio.mark_to_market(self.current_prices)
        current_value = self.portfolio.total_value
        long_only = self.config.portfolio_constraints.long_only

        # Union of target weights and currently held non-zero positions
        all_symbols = set(target_weights.index) | {s for s, p in self.portfolio.positions.items() if p.quantity != 0}

        # Guard against negative/zero equity (insolvency): liquidate rather than flipping weights negative.
        if current_value <= 0.0:
            self.insolvency_hit = True
            self.max_drawdown_hit = True
            for symbol_raw in sorted(all_symbols, key=str):
                symbol = str(symbol_raw)
                pos = self.portfolio.get_position(symbol)
                if pos.quantity != 0:
                    side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
                    self._submit_order(
                        Order(
                            symbol=symbol,
                            side=side,
                            quantity=abs(pos.quantity),
                            order_type=OrderType.MARKET,
                            timestamp=self.current_time,
                        )
                    )
            return

        sells: list[Order] = []
        buys: list[Order] = []

        for symbol_raw in sorted(all_symbols, key=str):
            symbol = str(symbol_raw)
            target_weight: float = float(target_weights.get(symbol_raw, 0.0))
            if long_only:
                target_weight = max(0.0, target_weight)
            target_value = current_value * target_weight
            current_pos = self.portfolio.get_position(symbol)
            current_value_pos = current_pos.market_value

            diff = target_value - current_value_pos

            if abs(diff) > current_value * 0.001:  # 10 bps threshold
                price = self.current_prices.get(symbol, 0.0)
                if price > 0:
                    if self.config.min_order_notional > 0 and abs(diff) < self.config.min_order_notional:
                        continue
                    qty = diff / price
                    if self.config.lot_size > 1:
                        qty = int(qty / self.config.lot_size) * self.config.lot_size

                    if long_only and qty < 0:
                        # Never sell more than held quantity in a long-only portfolio.
                        max_sellable = max(0.0, current_pos.quantity)
                        if abs(qty) > max_sellable:
                            qty = -max_sellable
                            if self.config.lot_size > 1:
                                qty = -float(int(max_sellable // self.config.lot_size) * self.config.lot_size)

                    if qty != 0:
                        side = OrderSide.BUY if qty > 0 else OrderSide.SELL
                        order = Order(
                            symbol=symbol,
                            side=side,
                            quantity=abs(qty),
                            order_type=OrderType.MARKET,
                            timestamp=self.current_time,
                        )
                        if side == OrderSide.SELL:
                            sells.append(order)
                        else:
                            buys.append(order)

        # Execute sells first to release cash, then buys (or queue for next_open)
        if self.config.execution_timing == "next_open":
            # Supersede any unexecuted rebalance orders only when new rebalance orders are issued
            if sells or buys:
                self._cancel_pending_orders()
                for order in sells + buys:
                    order.signal_timestamp = self.current_time
                    self._queue_order(order)
            return

        for order in sells:
            order.signal_timestamp = self.current_time
            self._submit_order(order)

        # Enforce cash-only buying power cap on buys so cash never unintentionally goes negative.
        if buys and self._is_cash_only():
            buys = self._scale_buys_to_cash(buys, self.current_prices)

        for order in buys:
            order.signal_timestamp = self.current_time
            self._submit_order(order)

    def _queue_order(self, order: Order) -> None:
        """Queue an order created at bar t for execution on a subsequent bar."""
        order.status = OrderStatus.PENDING
        order.submitted_timestamp = self.current_time
        self.orders.append(order)
        self.pending_orders.append(order)

    def _cancel_pending_orders(self) -> None:
        """Cancel unfilled queued orders when superseded by a newer rebalance."""
        for pending in self.pending_orders:
            if pending.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED):
                pending.status = OrderStatus.CANCELLED
        self.pending_orders.clear()

    def _scale_buys_to_cash(self, buys: list[Order], ref_prices: dict[str, float]) -> list[Order]:
        """Scale buy quantities proportionally so notional + estimated costs fit available cash."""
        available_cash = max(0.0, self.portfolio.cash)
        fee_rate = self._estimate_buy_cost_rate()
        fixed_buffer = max(0.0, self.config.execution.min_commission) * len(buys)
        if self.config.execution.use_indian_costs:
            fixed_buffer += 25.0 * len(buys)
        usable_cash = max(0.0, available_cash - fixed_buffer)
        total_buy_cost_est = sum(
            o.remaining_quantity * ref_prices.get(o.symbol, 0.0) * (1.0 + fee_rate)
            for o in buys
        )
        if total_buy_cost_est > usable_cash and total_buy_cost_est > 0:
            scale = usable_cash / total_buy_cost_est
            scaled_buys: list[Order] = []
            for o in buys:
                new_qty = o.remaining_quantity * scale
                if self.config.lot_size > 1:
                    new_qty = float(int(new_qty // self.config.lot_size) * self.config.lot_size)
                if new_qty > 0:
                    o.quantity = o.filled_quantity + new_qty
                    scaled_buys.append(o)
                else:
                    o.status = OrderStatus.CANCELLED
            return scaled_buys
        return buys

    def _execute_pending_orders(self, ts: datetime) -> None:
        """Execute queued orders from prior bars at the current bar's open price."""
        queued = self.pending_orders
        self.pending_orders = []
        sells = [o for o in queued if o.side == OrderSide.SELL]
        buys = [o for o in queued if o.side == OrderSide.BUY]

        half_spread = max(0.0, self.config.execution.spread_bps) / 20000.0
        exec_prices: dict[str, float] = {}
        for sym in {o.symbol for o in queued}:
            op = self.current_open.get(sym, self.current_prices.get(sym, 0.0))
            if op > 0:
                exec_prices[sym] = op

        for order in sells:
            px = exec_prices.get(order.symbol)
            self._submit_order(
                order,
                append_order=False,
                override_price=px,
                override_bid=(px * (1.0 - half_spread)) if px is not None else None,
                override_ask=(px * (1.0 + half_spread)) if px is not None else None,
                override_timestamp=ts,
            )

        if buys and self._is_cash_only():
            buys = self._scale_buys_to_cash(buys, exec_prices)

        for order in buys:
            px = exec_prices.get(order.symbol)
            self._submit_order(
                order,
                append_order=False,
                override_price=px,
                override_bid=(px * (1.0 - half_spread)) if px is not None else None,
                override_ask=(px * (1.0 + half_spread)) if px is not None else None,
                override_timestamp=ts,
            )

    def _submit_order(
        self,
        order: Order,
        *,
        append_order: bool = True,
        override_price: float | None = None,
        override_bid: float | None = None,
        override_ask: float | None = None,
        override_timestamp: datetime | None = None,
    ) -> None:
        """Submit order for execution."""
        order.status = OrderStatus.SUBMITTED
        if order.submitted_timestamp is None:
            order.submitted_timestamp = override_timestamp or self.current_time
        if append_order:
            self.orders.append(order)

        # Simulate fill
        price = override_price if override_price is not None else self.current_prices.get(order.symbol)
        bid = override_bid if override_bid is not None else self.current_bid.get(order.symbol)
        ask = override_ask if override_ask is not None else self.current_ask.get(order.symbol)

        if price is None:
            order.status = OrderStatus.REJECTED
            return

        vol = self.current_volume.get(order.symbol, 0.0)
        vol_hist = self.volume_history.get(order.symbol, [])
        adv = float(np.mean(vol_hist[-20:])) if len(vol_hist) >= 1 else vol

        # DP charge gating applies only if a delivery sell fill actually succeeds
        trade_type = getattr(order, "trade_type", TradeType.EQUITY_DELIVERY)
        eligible_for_dp = (
            order.side == OrderSide.SELL
            and trade_type == TradeType.EQUITY_DELIVERY
            and order.symbol not in self._delivery_scrips_sold_today
        )

        # Previous close price for exchange circuit breaker detection
        prev_close = None
        if order.symbol in self.price_history and len(self.price_history[order.symbol]) > 1:
            prev_close = self.price_history[order.symbol][-2]

        exec_ts = override_timestamp or self.current_time
        fill = self.execution.simulate_fill(
            order,
            price,
            bid,
            ask,
            volume=vol,
            adv=adv,
            timestamp=exec_ts,
            prev_close=prev_close,
            is_last_sell_of_day_for_scrip=eligible_for_dp,
        )

        if fill:
            # Guard cash-only BUY fills against unexpected negative cash from price slippage/costs.
            if (
                fill.side == OrderSide.BUY
                and self._is_cash_only()
                and (fill.value + fill.commission) > self.portfolio.cash + 1e-6
            ):
                order.status = OrderStatus.REJECTED
                return
            if eligible_for_dp:
                self._delivery_scrips_sold_today.add(order.symbol)
            self._process_fill(fill, order)
        else:
            order.status = OrderStatus.REJECTED

    def _process_fill(self, fill: Fill, order: Order) -> None:
        """Process fill, update portfolio, and record completed trades."""
        prev_filled = order.filled_quantity
        new_filled = prev_filled + fill.quantity
        if new_filled > 0:
            order.avg_fill_price = (
                (order.avg_fill_price * prev_filled) + (fill.price * fill.quantity)
            ) / new_filled
        order.filled_quantity = new_filled
        order.commission += fill.commission

        if order.remaining_quantity > 1e-9:
            order.status = OrderStatus.PARTIAL
            if self.config.execution_timing == "next_open" and order not in self.pending_orders:
                self.pending_orders.append(order)
        else:
            order.status = OrderStatus.FILLED

        self.fills.append(fill)

        pos_before = self.portfolio.get_position(fill.symbol)
        prev_qty = pos_before.quantity
        prev_avg = pos_before.avg_price

        qty = fill.quantity if fill.side == OrderSide.BUY else -fill.quantity
        if fill.side == OrderSide.BUY:
            self.portfolio.cash -= fill.value + fill.commission
        else:
            self.portfolio.cash += fill.value - fill.commission
        self.portfolio.update_position(fill.symbol, qty, fill.price)

        # Track entry time and emit Trade ledger entry on position reduction/close
        if prev_qty == 0 and qty != 0:
            self._entry_times[fill.symbol] = fill.timestamp
        elif prev_qty != 0 and ((prev_qty > 0 and qty < 0) or (prev_qty < 0 and qty > 0)):
            closed_qty = min(abs(prev_qty), abs(qty))
            entry_time = self._entry_times.get(fill.symbol, fill.timestamp)
            holding_days = max(0.0, (fill.timestamp - entry_time).total_seconds() / 86400.0)
            if prev_qty > 0:
                gross_pnl = closed_qty * (fill.price - prev_avg)
                trade_side = OrderSide.BUY
            else:
                gross_pnl = closed_qty * (prev_avg - fill.price)
                trade_side = OrderSide.SELL
            net_pnl = gross_pnl - fill.commission
            denom = closed_qty * prev_avg
            ret_pct = (net_pnl / denom) if denom > 0 else 0.0
            self.trades.append(
                Trade(
                    symbol=fill.symbol,
                    entry_time=entry_time,
                    exit_time=fill.timestamp,
                    side=trade_side,
                    quantity=closed_qty,
                    entry_price=prev_avg,
                    exit_price=fill.price,
                    pnl=net_pnl,
                    commission=fill.commission,
                    return_pct=ret_pct,
                    holding_period=holding_days,
                )
            )
            if self.portfolio.get_position(fill.symbol).quantity == 0:
                self._entry_times.pop(fill.symbol, None)
            elif abs(qty) > abs(prev_qty):
                self._entry_times[fill.symbol] = fill.timestamp

    def _record_state(self) -> None:
        """Record current portfolio state with daily carry and financing accruals."""
        self.portfolio.mark_to_market(self.current_prices)

        # Daily short borrow fee deduction
        if self.config.borrow_fee_bps > 0:
            short_market_value = sum(
                abs(pos.market_value)
                for pos in self.portfolio.positions.values()
                if pos.quantity < 0
            )
            if short_market_value > 0:
                daily_borrow_cost = short_market_value * (self.config.borrow_fee_bps / 10000.0) / 252.0
                self.portfolio.cash -= daily_borrow_cost

        # Daily cash interest credit / debit
        if self.config.cash_interest_bps > 0 and self.portfolio.cash > 0:
            daily_interest = self.portfolio.cash * (self.config.cash_interest_bps / 10000.0) / 252.0
            self.portfolio.cash += daily_interest
        elif self.config.margin_interest_bps > 0 and self.portfolio.cash < 0:
            daily_margin_cost = abs(self.portfolio.cash) * (self.config.margin_interest_bps / 10000.0) / 252.0
            self.portfolio.cash -= daily_margin_cost

        equity = self.portfolio.total_value
        prev_equity = self.equity_curve[-1] if self.equity_curve else self.config.initial_capital
        self.equity_curve.append(equity)

        # Daily return (guarded against zero/non-positive prior equity)
        daily_pnl = equity - prev_equity
        if len(self.equity_curve) > 1:
            ret = (equity / prev_equity) - 1.0 if prev_equity > 0 else 0.0
            self.daily_returns.append(ret)

        # Account snapshot (snapshot Position objects so later bars do not mutate history)
        account = Account(
            timestamp=self.current_time or datetime.now(),
            cash=self.portfolio.cash,
            positions={s: replace(p) for s, p in self.portfolio.positions.items()},
            total_value=equity,
            gross_exposure=self.portfolio.gross_exposure,
            net_exposure=self.portfolio.net_exposure,
            daily_pnl=daily_pnl,
            total_pnl=equity - self.config.initial_capital,
        )
        self.account_history.append(account)

    def _validate_results(self, results: dict) -> None:
        """Strategy validation layer: assert weights sum to 1, no NaNs, and check degradation."""
        # 1. Check equity curve and returns for NaNs / Infs
        equity = results.get("equity_curve", pd.Series(dtype=float))
        if len(equity) > 0 and (equity.isna().any() or np.isinf(equity).any()):
            raise ValueError("Strategy validation error: equity curve contains NaN or Inf values")

        returns = results.get("returns", pd.Series(dtype=float))
        if len(returns) > 0 and (returns.isna().any() or np.isinf(returns).any()):
            raise ValueError("Strategy validation error: returns contain NaN or Inf values")

        # 2. Check target weights history
        if self.target_weights_history:
            for idx, w_dict in enumerate(self.target_weights_history):
                if not w_dict:
                    continue
                w_series = pd.Series(w_dict)
                if w_series.isna().any() or np.isinf(w_series).any():
                    raise ValueError(f"Strategy validation error: target weights at step {idx} contain NaN or Inf")
                if self.config.portfolio_constraints.long_only:
                    w_sum = w_series.sum()
                    if abs(w_sum - 1.0) > 1e-3 and abs(w_sum) > 1e-4:
                        raise ValueError(f"Strategy validation error: target weights at step {idx} sum to {w_sum:.4f} (expected ~1.0)")
                else:
                    gross = w_series.abs().sum()
                    if gross > self.config.portfolio_constraints.max_gross_exposure + 1e-3:
                        raise ValueError(f"Strategy validation error: target gross exposure at step {idx} is {gross:.4f} (exceeds max {self.config.portfolio_constraints.max_gross_exposure})")

    def _generate_results(self) -> dict:
        """Generate backtest results."""
        returns = pd.Series(self.daily_returns)
        equity = pd.Series(self.equity_curve)

        return {
            'equity_curve': equity,
            'returns': returns,
            'orders': self.orders,
            'fills': self.fills,
            'trades': self.trades,
            'account_history': self.account_history,
            'final_equity': equity.iloc[-1] if len(equity) > 0 else self.config.initial_capital,
            'total_return': (equity.iloc[-1] / self.config.initial_capital - 1) if len(equity) > 0 else 0,
            'max_drawdown_hit': self.max_drawdown_hit,
            'insolvency_hit': self.insolvency_hit,
            'execution_timing': self.config.execution_timing,
            'target_weights_history': self.target_weights_history,
        }

