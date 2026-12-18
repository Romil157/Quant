"""
src/quant/backtest/india_costs.py

Centralized, versioned, effective-dated Indian statutory + brokerage cost model
for NSE and BSE equity delivery, equity intraday, futures, and options trades.

Primary regulatory sources:
- Securities Transaction Tax (STT): Finance Act 2004, Finance Act 2023,
  Finance (No. 2) Act 2024 (w.e.f. 2024-10-01), Finance Act 2026 (w.e.f. 2026-04-01).
- Stamp Duty: Indian Stamp Act amendments effective 2020-07-01.
- Exchange Transaction Charges: SEBI "True to Label" Circular
  SEBI/HO/MRD/TPD-1/P/CIR/2024/92 (w.e.f. 2024-10-01) & NSE/BSE schedules.
- SEBI Turnover Fee: SEBI (Payment of Fees) Regulations (₹10 per crore).
- GST: 18% on (Brokerage + Exchange Transaction Charges + SEBI Fee + DP Charges).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

COST_MODEL_VERSION = "2026.2.0"


class TradeType(StrEnum):
    EQUITY_DELIVERY = "equity_delivery"
    EQUITY_INTRADAY = "equity_intraday"
    FUTURES = "futures"
    OPTIONS = "options"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Exchange(StrEnum):
    NSE = "NSE"
    BSE = "BSE"


@dataclass(frozen=True)
class StatutoryRateMetadata:
    """Audit metadata for a statutory or regulatory charge schedule entry."""

    charge_name: str
    segment: str
    applicability: str
    calculation_base: str
    rate: float
    effective_from: date
    effective_to: date | None
    source: str
    circular: str
    verified_date: date
    verified: bool
    rounding_convention: str


STATUTORY_RATE_METADATA: tuple[StatutoryRateMetadata, ...] = (
    StatutoryRateMetadata(
        charge_name="STT",
        segment="equity_delivery",
        applicability="BUY & SELL",
        calculation_base="Turnover",
        rate=0.001,
        effective_from=date(2004, 10, 1),
        effective_to=None,
        source="Income Tax Department / Finance Act",
        circular="Finance (No. 2) Act 2004",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee (paise >= 50 rounds up)",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="equity_intraday",
        applicability="SELL only",
        calculation_base="Turnover",
        rate=0.00025,
        effective_from=date(2004, 10, 1),
        effective_to=None,
        source="Income Tax Department / Finance Act",
        circular="Finance Act",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee (paise >= 50 rounds up)",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="futures",
        applicability="SELL only",
        calculation_base="Turnover",
        rate=0.000125,
        effective_from=date(2023, 4, 1),
        effective_to=date(2024, 9, 30),
        source="Income Tax Department / Finance Act 2023",
        circular="Finance Act 2023",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="futures",
        applicability="SELL only",
        calculation_base="Turnover",
        rate=0.0002,
        effective_from=date(2024, 10, 1),
        effective_to=date(2026, 3, 31),
        source="Income Tax Department / Finance (No. 2) Act 2024",
        circular="Finance (No. 2) Act 2024",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="futures",
        applicability="SELL only",
        calculation_base="Turnover",
        rate=0.0005,
        effective_from=date(2026, 4, 1),
        effective_to=None,
        source="Income Tax Department / Finance Act 2026",
        circular="Union Budget 2026-27 / Finance Act 2026",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="options",
        applicability="SELL only (on premium)",
        calculation_base="Premium Turnover",
        rate=0.000625,
        effective_from=date(2023, 4, 1),
        effective_to=date(2024, 9, 30),
        source="Income Tax Department / Finance Act 2023",
        circular="Finance Act 2023",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="options",
        applicability="SELL only (on premium)",
        calculation_base="Premium Turnover",
        rate=0.0010,
        effective_from=date(2024, 10, 1),
        effective_to=date(2026, 3, 31),
        source="Income Tax Department / Finance (No. 2) Act 2024",
        circular="Finance (No. 2) Act 2024",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee",
    ),
    StatutoryRateMetadata(
        charge_name="STT",
        segment="options",
        applicability="SELL only (on premium)",
        calculation_base="Premium Turnover",
        rate=0.0015,
        effective_from=date(2026, 4, 1),
        effective_to=None,
        source="Income Tax Department / Finance Act 2026",
        circular="Union Budget 2026-27 / Finance Act 2026",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Nearest rupee",
    ),
    StatutoryRateMetadata(
        charge_name="Stamp Duty",
        segment="equity_delivery / intraday / futures / options",
        applicability="BUY only",
        calculation_base="Turnover (or Premium for options)",
        rate=0.00015,
        effective_from=date(2020, 7, 1),
        effective_to=None,
        source="Indian Stamp Act (Central Amendment 2019)",
        circular="w.e.f. 2020-07-01",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Unrounded / broker contract note convention",
    ),
    StatutoryRateMetadata(
        charge_name="Exchange Transaction Charge (NSE)",
        segment="equity_cash / futures / options",
        applicability="BUY & SELL",
        calculation_base="Turnover (or Premium for options)",
        rate=0.0000297,
        effective_from=date(2024, 10, 1),
        effective_to=None,
        source="NSE / SEBI True-to-Label Circular",
        circular="SEBI/HO/MRD/TPD-1/P/CIR/2024/92",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Exact",
    ),
    StatutoryRateMetadata(
        charge_name="Exchange Transaction Charge (BSE)",
        segment="equity_cash (Group A/B)",
        applicability="BUY & SELL",
        calculation_base="Turnover",
        rate=0.0000375,
        effective_from=date(2024, 10, 1),
        effective_to=date(2026, 12, 31),
        source="BSE Notice / SEBI True-to-Label Circular",
        circular="SEBI/HO/MRD/TPD-1/P/CIR/2024/92",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Exact",
    ),
    StatutoryRateMetadata(
        charge_name="SEBI Turnover Fee",
        segment="all",
        applicability="BUY & SELL",
        calculation_base="Turnover",
        rate=0.0000010,
        effective_from=date(2020, 1, 1),
        effective_to=None,
        source="SEBI (Payment of Fees) Regulations",
        circular="₹10 per crore",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Exact",
    ),
    StatutoryRateMetadata(
        charge_name="GST",
        segment="all",
        applicability="BUY & SELL",
        calculation_base="Brokerage + Exchange Txn + SEBI Fee + DP Charge",
        rate=0.18,
        effective_from=date(2017, 7, 1),
        effective_to=None,
        source="CBIC GST Act",
        circular="18% GST on financial services",
        verified_date=date(2026, 12, 18),
        verified=True,
        rounding_convention="Exact",
    ),
)


@dataclass(frozen=True)
class STTRateSchedule:
    """Effective-dated Securities Transaction Tax (STT) rate schedule."""

    effective_from: date
    equity_delivery_buy_pct: float = 0.001
    equity_delivery_sell_pct: float = 0.001
    equity_intraday_sell_pct: float = 0.00025
    futures_sell_pct: float = 0.0005
    options_premium_sell_pct: float = 0.0015
    options_premium_exercise_pct: float = 0.0015
    source_citation: str = ""
    verified: bool = True


DEFAULT_STT_SCHEDULES: list[STTRateSchedule] = [
    STTRateSchedule(
        effective_from=date(2004, 10, 1),
        futures_sell_pct=0.0001,
        options_premium_sell_pct=0.0005,
        options_premium_exercise_pct=0.00125,
        source_citation="Pre-2023 historical baseline (approximate; pre-2023 F&O revisions unverified)",
        verified=False,
    ),
    STTRateSchedule(
        effective_from=date(2023, 4, 1),
        futures_sell_pct=0.000125,
        options_premium_sell_pct=0.000625,
        options_premium_exercise_pct=0.00125,
        source_citation="Finance Act 2023 (w.e.f. 2023-04-01)",
        verified=True,
    ),
    STTRateSchedule(
        effective_from=date(2024, 10, 1),
        futures_sell_pct=0.0002,
        options_premium_sell_pct=0.0010,
        options_premium_exercise_pct=0.00125,
        source_citation="Finance (No. 2) Act 2024 (w.e.f. 2024-10-01)",
        verified=True,
    ),
    STTRateSchedule(
        effective_from=date(2026, 4, 1),
        futures_sell_pct=0.0005,
        options_premium_sell_pct=0.0015,
        options_premium_exercise_pct=0.0015,
        source_citation="Finance Act 2026 / Union Budget 2026-27 (w.e.f. 2026-04-01)",
        verified=True,
    ),
]


@dataclass(frozen=True)
class ExchangeFeeSchedule:
    """Effective-dated NSE/BSE exchange transaction charge rates."""

    effective_from: date
    nse_equity_pct: float = 0.0000297
    nse_futures_pct: float = 0.0000173
    nse_options_pct: float = 0.0003503
    bse_equity_pct: float = 0.0000375
    bse_futures_pct: float = 0.0
    bse_options_pct: float = 0.0000500
    source_citation: str = ""
    verified: bool = True


DEFAULT_EXCHANGE_FEE_SCHEDULES: list[ExchangeFeeSchedule] = [
    ExchangeFeeSchedule(
        effective_from=date(2018, 1, 1),
        nse_equity_pct=0.0000325,
        nse_futures_pct=0.0000190,
        nse_options_pct=0.0005000,
        bse_equity_pct=0.0000375,
        bse_futures_pct=0.0,
        bse_options_pct=0.0000500,
        source_citation="Pre-Oct-2024 broker-slab approximate schedule (unverified per-broker tier)",
        verified=False,
    ),
    ExchangeFeeSchedule(
        effective_from=date(2024, 10, 1),
        nse_equity_pct=0.0000297,
        nse_futures_pct=0.0000173,
        nse_options_pct=0.0003503,
        bse_equity_pct=0.0000375,
        bse_futures_pct=0.0,
        bse_options_pct=0.0000500,
        source_citation="SEBI/HO/MRD/TPD-1/P/CIR/2024/92 True-to-Label (w.e.f. 2024-10-01)",
        verified=True,
    ),
    ExchangeFeeSchedule(
        effective_from=date(2027, 1, 1),
        nse_equity_pct=0.0000297,
        nse_futures_pct=0.0000173,
        nse_options_pct=0.0003503,
        bse_equity_pct=0.0000300,
        bse_futures_pct=0.0,
        bse_options_pct=0.0000500,
        source_citation="BSE cash revision ₹300/crore (w.e.f. 2027-01-01)",
        verified=True,
    ),
]


@dataclass(frozen=True)
class IndianCostConfig:
    """Configurable Indian statutory, exchange, depository, and brokerage parameters."""

    # Stamp duty - buy-side only, centrally standardized effective 2020-07-01.
    stamp_duty_equity_delivery_buy_pct: float = 0.00015
    stamp_duty_equity_intraday_buy_pct: float = 0.00003
    stamp_duty_futures_buy_pct: float = 0.00002
    stamp_duty_options_buy_pct: float = 0.00003

    # Default exchange charges (post-Oct 2024 NSE fallback if effective-dated lookup bypassed)
    nse_txn_charge_equity_pct: float = 0.0000297
    nse_txn_charge_futures_pct: float = 0.0000173
    nse_txn_charge_options_pct: float = 0.0003503
    bse_txn_charge_equity_pct: float = 0.0000375
    bse_txn_charge_futures_pct: float = 0.0
    bse_txn_charge_options_pct: float = 0.0000500
    use_effective_dated_exchange_fees: bool = True

    # SEBI turnover fee (₹10 per crore)
    sebi_turnover_fee_pct: float = 0.0000010

    # GST (18% on brokerage + exchange txn + SEBI turnover fee + DP charges)
    gst_pct: float = 0.18
    gst_include_sebi_and_dp: bool = True

    # DP charges (per scrip per sell day, delivery holdings only)
    dp_charge_per_scrip_per_day: float = 15.0

    # Brokerage - configurable per broker plan
    brokerage_flat_per_order: float = 20.0
    brokerage_pct_of_turnover: float = 0.0
    brokerage_intraday_cap_pct: float = 0.0003  # Min(₹20, 0.03%) typical discount broker cap
    brokerage_free_for_delivery: bool = True

    # Lot size lookup for F&O
    lot_sizes: dict[str, int] = field(default_factory=dict)

    stt_schedules: list[STTRateSchedule] = field(
        default_factory=lambda: list(DEFAULT_STT_SCHEDULES)
    )
    exchange_fee_schedules: list[ExchangeFeeSchedule] = field(
        default_factory=lambda: list(DEFAULT_EXCHANGE_FEE_SCHEDULES)
    )


@dataclass(frozen=True)
class TradeCostBreakdown:
    """Line-item contract-note breakdown for a single trade."""

    stt: float
    stamp_duty: float
    exchange_txn_charge: float
    sebi_turnover_fee: float
    brokerage: float
    gst: float
    dp_charge: float
    cost_model_version: str = COST_MODEL_VERSION
    schedule_verified: bool = True
    exchange: str = "NSE"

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


def infer_exchange(symbol: str) -> Exchange:
    """Infer Indian exchange from ticker suffix (.BO -> BSE, default NSE)."""
    return Exchange.BSE if symbol.strip().upper().endswith(".BO") else Exchange.NSE


class IndianTradeCostModel:
    """Effective-dated Indian statutory + brokerage cost model for NSE/BSE."""

    def __init__(self, config: IndianCostConfig | None = None) -> None:
        self.config = config or IndianCostConfig()

    def _stt_schedule_for(self, trade_date: date) -> STTRateSchedule:
        applicable = [
            s for s in self.config.stt_schedules if s.effective_from <= trade_date
        ]
        if not applicable:
            raise ValueError(f"No STT schedule covers trade_date={trade_date}")
        return max(applicable, key=lambda s: s.effective_from)

    def _exchange_schedule_for(self, trade_date: date) -> ExchangeFeeSchedule | None:
        if not self.config.use_effective_dated_exchange_fees:
            return None
        applicable = [
            s for s in self.config.exchange_fee_schedules if s.effective_from <= trade_date
        ]
        if not applicable:
            return None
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
        intrinsic_value_per_unit: float | None = None,
        is_last_sell_of_day_for_scrip: bool = True,
        exchange: Exchange | None = None,
    ) -> TradeCostBreakdown:
        """Compute full statutory + brokerage breakdown for one fill."""
        turnover = quantity * price
        stt_sched = self._stt_schedule_for(trade_date)
        exch = exchange or infer_exchange(symbol)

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
                stt += turnover * stt_sched.options_premium_sell_pct
            if is_option_exercise:
                ex_base = (
                    quantity * intrinsic_value_per_unit
                    if intrinsic_value_per_unit is not None
                    else turnover
                )
                stt += ex_base * stt_sched.options_premium_exercise_pct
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

        # --- Exchange transaction charges (NSE vs BSE) ---
        exch_sched = self._exchange_schedule_for(trade_date)
        if exch_sched is not None:
            if exch is Exchange.BSE:
                exch_rate = {
                    TradeType.EQUITY_DELIVERY: exch_sched.bse_equity_pct,
                    TradeType.EQUITY_INTRADAY: exch_sched.bse_equity_pct,
                    TradeType.FUTURES: exch_sched.bse_futures_pct,
                    TradeType.OPTIONS: exch_sched.bse_options_pct,
                }[trade_type]
            else:
                exch_rate = {
                    TradeType.EQUITY_DELIVERY: exch_sched.nse_equity_pct,
                    TradeType.EQUITY_INTRADAY: exch_sched.nse_equity_pct,
                    TradeType.FUTURES: exch_sched.nse_futures_pct,
                    TradeType.OPTIONS: exch_sched.nse_options_pct,
                }[trade_type]
            exch_verified = exch_sched.verified
        else:
            if exch is Exchange.BSE:
                exch_rate = {
                    TradeType.EQUITY_DELIVERY: self.config.bse_txn_charge_equity_pct,
                    TradeType.EQUITY_INTRADAY: self.config.bse_txn_charge_equity_pct,
                    TradeType.FUTURES: self.config.bse_txn_charge_futures_pct,
                    TradeType.OPTIONS: self.config.bse_txn_charge_options_pct,
                }[trade_type]
            else:
                exch_rate = {
                    TradeType.EQUITY_DELIVERY: self.config.nse_txn_charge_equity_pct,
                    TradeType.EQUITY_INTRADAY: self.config.nse_txn_charge_equity_pct,
                    TradeType.FUTURES: self.config.nse_txn_charge_futures_pct,
                    TradeType.OPTIONS: self.config.nse_txn_charge_options_pct,
                }[trade_type]
            exch_verified = True
        exchange_txn_charge = turnover * exch_rate

        # --- SEBI turnover fee ---
        sebi_fee = turnover * self.config.sebi_turnover_fee_pct

        # --- Brokerage ---
        if trade_type is TradeType.EQUITY_DELIVERY and self.config.brokerage_free_for_delivery:
            brokerage = 0.0
        elif trade_type is TradeType.EQUITY_INTRADAY and self.config.brokerage_intraday_cap_pct > 0:
            pct_cap = turnover * self.config.brokerage_intraday_cap_pct
            flat = self.config.brokerage_flat_per_order
            brokerage = min(flat, pct_cap) if flat > 0 else pct_cap
        else:
            brokerage = self.config.brokerage_flat_per_order + (
                turnover * self.config.brokerage_pct_of_turnover
            )

        # --- DP charges (sell, delivery holdings, once per scrip per day) ---
        dp_charge = 0.0
        if (
            trade_type is TradeType.EQUITY_DELIVERY
            and side is OrderSide.SELL
            and is_last_sell_of_day_for_scrip
        ):
            dp_charge = self.config.dp_charge_per_scrip_per_day

        # --- GST (18% on brokerage + exchange txn + SEBI fee + DP charge) ---
        gst_base = brokerage + exchange_txn_charge
        if self.config.gst_include_sebi_and_dp:
            gst_base += sebi_fee + dp_charge
        gst = gst_base * self.config.gst_pct

        return TradeCostBreakdown(
            stt=stt,
            stamp_duty=stamp_duty,
            exchange_txn_charge=exchange_txn_charge,
            sebi_turnover_fee=sebi_fee,
            brokerage=brokerage,
            gst=gst,
            dp_charge=dp_charge,
            cost_model_version=COST_MODEL_VERSION,
            schedule_verified=bool(stt_sched.verified and exch_verified),
            exchange=exch.value,
        )

    @staticmethod
    def _round_to_nearest_rupee(amount: float) -> float:
        """STT rounds to nearest rupee; paise >= 50 rounds up."""
        whole, paise = divmod(round(amount * 100), 100)
        return float(whole + (1 if paise >= 50 else 0))
