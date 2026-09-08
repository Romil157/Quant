"""
src/quant/backtest/india_costs.py

Indian statutory + brokerage cost model for equity delivery, intraday,
futures, and options trades. Replaces the single commission abstraction
in execution.py with a composable, trade-type-aware stack.

All rates are configurable so historical backtests spanning a rate change
(e.g., the April 2026 STT revision) apply the correct rate for each trade's
date, not today's rate retroactively.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum


class TradeType(StrEnum):
    EQUITY_DELIVERY = "equity_delivery"
    EQUITY_INTRADAY = "equity_intraday"
    FUTURES = "futures"
    OPTIONS = "options"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class STTRateSchedule:
    """
    STT rates are statutory and have changed over time (most recently the
    April 2026 Budget revision). Store as an effective-dated schedule so a
    backtest correctly applies the rate that was live on the trade date,
    rather than a single hardcoded constant.
    """
    effective_from: date
    equity_delivery_buy_pct: float = 0.001      # 0.1%
    equity_delivery_sell_pct: float = 0.001     # 0.1%
    equity_intraday_sell_pct: float = 0.00025   # 0.025% (sell side only)
    futures_sell_pct: float = 0.0005            # 0.05% (post 1-Apr-2026)
    options_premium_sell_pct: float = 0.0015    # 0.15% (post 1-Apr-2026)
    options_premium_exercise_pct: float = 0.0015


# Ship at least two schedules out of the box: pre- and post-Budget 2026.
# Callers select by trade date; default to the latest if the date is after
# every schedule's effective_from.
DEFAULT_STT_SCHEDULES: list[STTRateSchedule] = [
    STTRateSchedule(
        effective_from=date(2004, 10, 1),  # STT Act inception, pre-2026 rates
        futures_sell_pct=0.0002,            # 0.02%
        options_premium_sell_pct=0.001,     # 0.10%
        options_premium_exercise_pct=0.00125,  # 0.125%
    ),
    STTRateSchedule(
        effective_from=date(2026, 4, 1),   # Budget 2026-27 revision
        futures_sell_pct=0.0005,
        options_premium_sell_pct=0.0015,
        options_premium_exercise_pct=0.0015,
    ),
]


@dataclass(frozen=True)
class IndianCostConfig:
    """
    Everything else in the stack: stamp duty, exchange charges, SEBI fees,
    GST, DP charges, and brokerage. These don't change as often as STT but
    are still exposed as config, not constants, since exchange/SEBI fee
    bps and brokerage plans do get revised.
    """
    # Stamp duty - buy-side only, centrally standardized post-2020 amendment.
    stamp_duty_equity_delivery_buy_pct: float = 0.00015   # 0.015%
    stamp_duty_equity_intraday_buy_pct: float = 0.00003   # 0.003%
    stamp_duty_futures_buy_pct: float = 0.00002           # 0.002%
    stamp_duty_options_buy_pct: float = 0.00003           # 0.003%

    # Exchange transaction charges - differ by exchange and segment.
    nse_txn_charge_equity_pct: float = 0.0000297
    nse_txn_charge_futures_pct: float = 0.0000173
    nse_txn_charge_options_pct: float = 0.0003503  # on premium

    # SEBI turnover fee - flat, tiny, applies to all segments.
    sebi_turnover_fee_pct: float = 0.0000010

    # GST - applies to (brokerage + exchange transaction charges) only.
    # NOT applied to STT or stamp duty.
    gst_pct: float = 0.18

    # DP (Depository Participant) charges - flat per scrip per SELL day,
    # delivery holdings only. No US equivalent; new cost line.
    dp_charge_per_scrip_per_day: float = 15.0  # typical CDSL/NSDL + broker pass-through

    # Brokerage - Indian discount-broker convention: often flat-fee or free
    # for delivery, flat-fee for intraday/F&O. Kept as the same
    # flat/pct/tiered abstraction the platform already has.
    brokerage_flat_per_order: float = 20.0
    brokerage_pct_of_turnover: float = 0.0
    brokerage_free_for_delivery: bool = True

    # Lot size lookup - static table, refreshed periodically since NSE
    # revises F&O lot sizes. Empty dict = no enforcement (equity trades).
    # Do NOT invent placeholder lot sizes - populating this is a data task
    # (NSE publishes F&O lot size circulars), leave empty until sourced.
    lot_sizes: dict[str, int] = field(default_factory=dict)

    stt_schedules: list[STTRateSchedule] = field(
        default_factory=lambda: DEFAULT_STT_SCHEDULES
    )


@dataclass(frozen=True)
class TradeCostBreakdown:
    """
    Full statutory + brokerage line-item breakdown for a single trade -
    mirrors what a real Indian broker contract note shows. Surfaced in
    trade reports for audit-trail transparency.
    """
    stt: float
    stamp_duty: float
    exchange_txn_charge: float
    sebi_turnover_fee: float
    brokerage: float
    gst: float
    dp_charge: float

    @property
    def total(self) -> float:
        return (
            self.stt
            + self.stamp_duty
            + self.exchange_txn_charge
            + self.sebi_turnover_fee
            + self.brokerage
            + self.gst
            + self.dp_charge
        )


class IndianTradeCostModel:
    """
    Drop-in replacement for the current commission-schedule abstraction in
    execution.py. Computes the full Indian statutory + brokerage cost stack
    for a single fill, trade-type-aware.
    """

    def __init__(self, config: IndianCostConfig | None = None) -> None:
        self.config = config or IndianCostConfig()

    def _stt_schedule_for(self, trade_date: date) -> STTRateSchedule:
        applicable = [
            s for s in self.config.stt_schedules if s.effective_from <= trade_date
        ]
        if not applicable:
            raise ValueError(f"No STT schedule covers trade_date={trade_date}")
        return max(applicable, key=lambda s: s.effective_from)

    def compute(
        self,
        *,
        trade_type: TradeType,
        side: OrderSide,
        quantity: float,
        price: float,
        trade_date: date,
        symbol: str,
        is_option_exercise: bool = False,
        is_last_sell_of_day_for_scrip: bool = True,
    ) -> TradeCostBreakdown:
        """
        Compute the full cost breakdown for one fill.

        For options, `price` is expected to be the premium per unit, not
        the strike or underlying spot.

        `is_last_sell_of_day_for_scrip` gates DP charge application - DP
        charges are per scrip per day, not per fill, so the execution
        engine should only pass True once per scrip per day even if a
        position is sold across multiple fills.
        """
        turnover = quantity * price
        stt_sched = self._stt_schedule_for(trade_date)

        # Lot size enforcement for F&O - hard constraint, not a rounding
        # convenience. Raise rather than silently round, since silently
        # rounding order size changes backtest fill economics.
        if trade_type in (TradeType.FUTURES, TradeType.OPTIONS):
            lot = self.config.lot_sizes.get(symbol)
            if lot and quantity % lot != 0:
                raise ValueError(
                    f"{symbol} order quantity {quantity} is not a multiple "
                    f"of exchange lot size {lot}"
                )

        # --- STT ---
        stt = 0.0
        if trade_type is TradeType.EQUITY_DELIVERY:
            rate = (
                stt_sched.equity_delivery_buy_pct
                if side is OrderSide.BUY
                else stt_sched.equity_delivery_sell_pct
            )
            stt = turnover * rate
        elif trade_type is TradeType.EQUITY_INTRADAY:
            if side is OrderSide.SELL:
                stt = turnover * stt_sched.equity_intraday_sell_pct
        elif trade_type is TradeType.FUTURES:
            if side is OrderSide.SELL:
                stt = turnover * stt_sched.futures_sell_pct
        elif trade_type is TradeType.OPTIONS:
            if side is OrderSide.SELL:
                stt = turnover * stt_sched.options_premium_sell_pct
            if is_option_exercise:
                stt = turnover * stt_sched.options_premium_exercise_pct
        stt = self._round_to_nearest_rupee(stt)

        # --- Stamp duty (buy-side only) ---
        stamp_duty = 0.0
        if side is OrderSide.BUY:
            stamp_rate = {
                TradeType.EQUITY_DELIVERY: self.config.stamp_duty_equity_delivery_buy_pct,
                TradeType.EQUITY_INTRADAY: self.config.stamp_duty_equity_intraday_buy_pct,
                TradeType.FUTURES: self.config.stamp_duty_futures_buy_pct,
                TradeType.OPTIONS: self.config.stamp_duty_options_buy_pct,
            }[trade_type]
            stamp_duty = turnover * stamp_rate

        # --- Exchange transaction charges ---
        exch_rate = {
            TradeType.EQUITY_DELIVERY: self.config.nse_txn_charge_equity_pct,
            TradeType.EQUITY_INTRADAY: self.config.nse_txn_charge_equity_pct,
            TradeType.FUTURES: self.config.nse_txn_charge_futures_pct,
            TradeType.OPTIONS: self.config.nse_txn_charge_options_pct,
        }[trade_type]
        exchange_txn_charge = turnover * exch_rate

        # --- SEBI turnover fee ---
        sebi_fee = turnover * self.config.sebi_turnover_fee_pct

        # --- Brokerage ---
        if trade_type is TradeType.EQUITY_DELIVERY and self.config.brokerage_free_for_delivery:
            brokerage = 0.0
        else:
            brokerage = self.config.brokerage_flat_per_order + (
                turnover * self.config.brokerage_pct_of_turnover
            )

        # --- GST (on brokerage + exchange txn charge only) ---
        gst = (brokerage + exchange_txn_charge) * self.config.gst_pct

        # --- DP charges (sell, delivery holdings, once per scrip per day) ---
        dp_charge = 0.0
        if (
            trade_type is TradeType.EQUITY_DELIVERY
            and side is OrderSide.SELL
            and is_last_sell_of_day_for_scrip
        ):
            dp_charge = self.config.dp_charge_per_scrip_per_day

        return TradeCostBreakdown(
            stt=stt,
            stamp_duty=stamp_duty,
            exchange_txn_charge=exchange_txn_charge,
            sebi_turnover_fee=sebi_fee,
            brokerage=brokerage,
            gst=gst,
            dp_charge=dp_charge,
        )

    @staticmethod
    def _round_to_nearest_rupee(amount: float) -> float:
        """STT rounds to nearest rupee; paise >= 50 rounds up."""
        whole, paise = divmod(round(amount * 100), 100)
        return float(whole + (1 if paise >= 50 else 0))
