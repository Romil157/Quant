"""
src/quant/data/calendar.py

NSE/BSE Indian exchange trading calendar, market hours, Muhurat trading
session exceptions, and T+1/T+2 rolling settlement engine.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday

logger = logging.getLogger(__name__)

# Indian Standard Timezone
NSE_TIMEZONE = "Asia/Kolkata"
IST = ZoneInfo(NSE_TIMEZONE)

# NSE/BSE Cash Market Hours (IST)
NSE_PRE_OPEN_START = time(9, 0)
NSE_PRE_OPEN_END = time(9, 8)
NSE_MARKET_OPEN = time(9, 15)
NSE_MARKET_CLOSE = time(15, 30)

# Muhurat Trading Evening Window (IST)
NSE_MUHURAT_START = time(18, 0)
NSE_MUHURAT_END = time(19, 15)

# Market-wide index circuit breaker thresholds (SEBI circular)
MARKET_WIDE_CIRCUIT_BREAKER_LEVELS = (0.10, 0.15, 0.20)

# Statutory equity settlement cycle: T+1 rolling settlement effective 2023-01-27
NSE_T1_EFFECTIVE_DATE = date(2023, 1, 27)
NSE_EQUITY_SETTLEMENT_DAYS = 1

# Verified circular coverage window
VERIFIED_CALENDAR_START = date(2018, 1, 1)
VERIFIED_CALENDAR_END = date(2026, 12, 31)

# Known Diwali Laxmi Pujan dates for Muhurat Trading sessions (2018-2026)
MUHURAT_TRADING_DATES: set[date] = {
    date(2018, 11, 7),
    date(2019, 10, 27),
    date(2020, 11, 14),
    date(2021, 11, 4),
    date(2022, 10, 24),
    date(2023, 11, 12),
    date(2024, 11, 1),
    date(2025, 10, 21),
    date(2026, 11, 8),
}

# Historical authoritative NSE trading holiday master (excluding Muhurat trading dates)
# Extracted from official NSE annual trading holiday circulars (2018-2026).
NSE_OFFICIAL_HOLIDAYS: dict[date, str] = {
    # 2018
    date(2018, 1, 26): "Republic Day",
    date(2018, 2, 13): "Mahashivratri",
    date(2018, 3, 2): "Holi",
    date(2018, 3, 29): "Mahavir Jayanti",
    date(2018, 3, 30): "Good Friday",
    date(2018, 5, 1): "Maharashtra Day",
    date(2018, 8, 15): "Independence Day",
    date(2018, 8, 22): "Bakri Id",
    date(2018, 9, 13): "Ganesh Chaturthi",
    date(2018, 9, 20): "Moharram",
    date(2018, 10, 2): "Mahatma Gandhi Jayanti",
    date(2018, 10, 18): "Dussehra",
    date(2018, 11, 8): "Diwali Balipratipada",
    date(2018, 11, 23): "Gurunanak Jayanti",
    date(2018, 12, 25): "Christmas",
    # 2019
    date(2019, 3, 4): "Mahashivratri",
    date(2019, 3, 21): "Holi",
    date(2019, 4, 17): "Mahavir Jayanti",
    date(2019, 4, 19): "Good Friday",
    date(2019, 4, 29): "Parliamentary Elections",
    date(2019, 5, 1): "Maharashtra Day",
    date(2019, 6, 5): "Id-Ul-Fitr",
    date(2019, 8, 12): "Bakri Id",
    date(2019, 8, 15): "Independence Day",
    date(2019, 9, 2): "Ganesh Chaturthi",
    date(2019, 9, 10): "Moharram",
    date(2019, 10, 2): "Mahatma Gandhi Jayanti",
    date(2019, 10, 8): "Dussehra",
    date(2019, 10, 21): "Assembly Elections",
    date(2019, 10, 28): "Diwali Balipratipada",
    date(2019, 11, 12): "Gurunanak Jayanti",
    date(2019, 12, 25): "Christmas",
    # 2020
    date(2020, 2, 21): "Mahashivratri",
    date(2020, 3, 10): "Holi",
    date(2020, 4, 2): "Ram Navami",
    date(2020, 4, 6): "Mahavir Jayanti",
    date(2020, 4, 10): "Good Friday",
    date(2020, 4, 14): "Dr. Ambedkar Jayanti",
    date(2020, 5, 1): "Maharashtra Day",
    date(2020, 5, 25): "Id-Ul-Fitr",
    date(2020, 10, 2): "Mahatma Gandhi Jayanti",
    date(2020, 11, 16): "Diwali Balipratipada",
    date(2020, 11, 30): "Gurunanak Jayanti",
    date(2020, 12, 25): "Christmas",
    # 2021
    date(2021, 1, 26): "Republic Day",
    date(2021, 3, 11): "Mahashivratri",
    date(2021, 3, 29): "Holi",
    date(2021, 4, 2): "Good Friday",
    date(2021, 4, 14): "Dr. Ambedkar Jayanti",
    date(2021, 4, 21): "Ram Navami",
    date(2021, 5, 13): "Id-Ul-Fitr",
    date(2021, 7, 21): "Bakri Id",
    date(2021, 8, 19): "Moharram",
    date(2021, 9, 10): "Ganesh Chaturthi",
    date(2021, 10, 15): "Dussehra",
    date(2021, 11, 5): "Diwali Balipratipada",
    date(2021, 11, 19): "Gurunanak Jayanti",
    # 2022
    date(2022, 1, 26): "Republic Day",
    date(2022, 3, 1): "Mahashivratri",
    date(2022, 3, 18): "Holi",
    date(2022, 4, 14): "Dr. Ambedkar Jayanti",
    date(2022, 4, 15): "Good Friday",
    date(2022, 5, 3): "Id-Ul-Fitr",
    date(2022, 8, 9): "Moharram",
    date(2022, 8, 15): "Independence Day",
    date(2022, 8, 31): "Ganesh Chaturthi",
    date(2022, 10, 5): "Dussehra",
    date(2022, 10, 26): "Diwali Balipratipada",
    date(2022, 11, 8): "Gurunanak Jayanti",
    # 2023
    date(2023, 1, 26): "Republic Day",
    date(2023, 3, 7): "Holi",
    date(2023, 3, 30): "Ram Navami",
    date(2023, 4, 4): "Mahavir Jayanti",
    date(2023, 4, 7): "Good Friday",
    date(2023, 4, 14): "Dr. Ambedkar Jayanti",
    date(2023, 5, 1): "Maharashtra Day",
    date(2023, 6, 29): "Bakri Id",
    date(2023, 8, 15): "Independence Day",
    date(2023, 9, 19): "Ganesh Chaturthi",
    date(2023, 10, 2): "Mahatma Gandhi Jayanti",
    date(2023, 10, 24): "Dussehra",
    date(2023, 11, 14): "Diwali Balipratipada",
    date(2023, 11, 27): "Gurunanak Jayanti",
    date(2023, 12, 25): "Christmas",
    # 2024
    date(2024, 1, 22): "Ram Mandir Pran Pratishtha",
    date(2024, 1, 26): "Republic Day",
    date(2024, 3, 8): "Mahashivratri",
    date(2024, 3, 25): "Holi",
    date(2024, 3, 29): "Good Friday",
    date(2024, 4, 11): "Id-Ul-Fitr",
    date(2024, 4, 17): "Ram Navami",
    date(2024, 5, 1): "Maharashtra Day",
    date(2024, 5, 20): "General Elections (Mumbai)",
    date(2024, 6, 17): "Bakri Id",
    date(2024, 7, 17): "Moharram",
    date(2024, 8, 15): "Independence Day",
    date(2024, 10, 2): "Mahatma Gandhi Jayanti",
    date(2024, 11, 15): "Gurunanak Jayanti",
    date(2024, 11, 20): "Maharashtra Assembly Elections",
    date(2024, 12, 25): "Christmas",
    # 2025
    date(2025, 2, 26): "Mahashivratri",
    date(2025, 3, 14): "Holi",
    date(2025, 3, 31): "Id-Ul-Fitr",
    date(2025, 4, 10): "Mahavir Jayanti",
    date(2025, 4, 14): "Dr. Ambedkar Jayanti",
    date(2025, 4, 18): "Good Friday",
    date(2025, 5, 1): "Maharashtra Day",
    date(2025, 6, 7): "Bakri Id",
    date(2025, 8, 15): "Independence Day",
    date(2025, 8, 27): "Ganesh Chaturthi",
    date(2025, 10, 2): "Mahatma Gandhi Jayanti / Dussehra",
    date(2025, 10, 22): "Diwali Balipratipada",
    date(2025, 11, 5): "Prakash Gurpurb",
    date(2025, 12, 25): "Christmas",
    # 2026
    date(2026, 1, 26): "Republic Day",
    date(2026, 2, 16): "Mahashivratri",
    date(2026, 3, 4): "Holi",
    date(2026, 3, 20): "Id-Ul-Fitr",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 14): "Dr. Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 5, 27): "Bakri Id",
    date(2026, 8, 15): "Independence Day",
    date(2026, 9, 14): "Ganesh Chaturthi",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 9): "Diwali Balipratipada",
    date(2026, 11, 24): "Gurunanak Jayanti",
    date(2026, 12, 25): "Christmas",
}


class NSEHolidayCalendar(AbstractHolidayCalendar):
    """
    Pandas-compatible holiday calendar for NSE/BSE India.

    NSE does NOT observe weekend national holidays on adjacent weekdays (unlike US
    exchanges); therefore no `nearest_workday` observance shift is applied.
    """

    # Fixed-date national holidays used ONLY outside the 2018-2026 verified circular range
    rules = [
        Holiday("Republic Day", month=1, day=26),
        Holiday("Dr. Ambedkar Jayanti", month=4, day=14),
        Holiday("Maharashtra Day", month=5, day=1),
        Holiday("Independence Day", month=8, day=15),
        Holiday("Mahatma Gandhi Jayanti", month=10, day=2),
        Holiday("Christmas", month=12, day=25),
    ]

    def holidays(
        self,
        start: date | datetime | pd.Timestamp | None = None,
        end: date | datetime | pd.Timestamp | None = None,
        return_name: bool = False,
    ) -> pd.DatetimeIndex | pd.Series:
        """Return official NSE trading holidays in [start, end] (weekday closures only)."""
        start_dt = pd.to_datetime(start).date() if start is not None else VERIFIED_CALENDAR_START
        end_dt = pd.to_datetime(end).date() if end is not None else VERIFIED_CALENDAR_END

        holiday_map: dict[date, str] = {
            d: name
            for d, name in NSE_OFFICIAL_HOLIDAYS.items()
            if start_dt <= d <= end_dt
        }

        # Outside the verified circular window (2018-2026), append fixed national weekday holidays
        if start_dt < VERIFIED_CALENDAR_START or end_dt > VERIFIED_CALENDAR_END:
            if end_dt > VERIFIED_CALENDAR_END:
                logger.warning(
                    "NSEHolidayCalendar queried beyond verified circular window (%s); "
                    "lunar/variable exchange holidays after 2026 are not populated.",
                    VERIFIED_CALENDAR_END,
                )
            for rule in self.rules:
                try:
                    for dt_ts in rule.dates(pd.Timestamp(start_dt), pd.Timestamp(end_dt)):
                        d = dt_ts.date()
                        if (d < VERIFIED_CALENDAR_START or d > VERIFIED_CALENDAR_END) and d.weekday() < 5:
                            holiday_map.setdefault(d, rule.name)
                except Exception:
                    continue

        active_dates = sorted(
            d
            for d in holiday_map
            if d not in MUHURAT_TRADING_DATES and d.weekday() < 5
        )
        idx = pd.DatetimeIndex([pd.Timestamp(d) for d in active_dates])
        if return_name:
            return pd.Series([holiday_map[d] for d in active_dates], index=idx, name="holiday")
        return idx


def is_muhurat_trading_day(dt: date | datetime | pd.Timestamp) -> bool:
    """Check if a date is an official Muhurat Trading day (Diwali Laxmi Pujan)."""
    check_date = dt.date() if isinstance(dt, (datetime, pd.Timestamp)) else dt
    return check_date in MUHURAT_TRADING_DATES


def is_trading_day(
    dt: date | datetime | pd.Timestamp,
    calendar: NSEHolidayCalendar | None = None,
) -> bool:
    """Check if a date is a valid NSE trading day (weekday non-holiday or Muhurat session)."""
    check_date = dt.date() if isinstance(dt, (datetime, pd.Timestamp)) else dt

    if is_muhurat_trading_day(check_date):
        return True

    if check_date.weekday() >= 5:
        return False

    cal = calendar or NSEHolidayCalendar()
    holidays = set(cal.holidays(start=check_date, end=check_date).date)
    return check_date not in holidays


def is_settlement_day(
    dt: date | datetime | pd.Timestamp,
    calendar: NSEHolidayCalendar | None = None,
) -> bool:
    """Check if a date is a bank/clearing settlement day (excludes weekends, even Sunday Muhurat)."""
    check_date = dt.date() if isinstance(dt, (datetime, pd.Timestamp)) else dt
    if check_date.weekday() >= 5:
        return False
    cal = calendar or NSEHolidayCalendar()
    holidays = set(cal.holidays(start=check_date, end=check_date).date)
    return check_date not in holidays


def get_session_window(dt: date | datetime | pd.Timestamp) -> tuple[time, time] | None:
    """Return IST (open, close) trading window for the date, or None if market is closed."""
    check_date = dt.date() if isinstance(dt, (datetime, pd.Timestamp)) else dt
    if not is_trading_day(check_date):
        return None
    if is_muhurat_trading_day(check_date):
        return (NSE_MUHURAT_START, NSE_MUHURAT_END)
    return (NSE_MARKET_OPEN, NSE_MARKET_CLOSE)


def is_nse_market_open(dt: datetime | pd.Timestamp) -> bool:
    """Return True if timestamp falls inside regular NSE or Muhurat trading hours (IST)."""
    ts = pd.Timestamp(dt)
    ts = ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)
    window = get_session_window(ts.date())
    if window is None:
        return False
    open_t, close_t = window
    return bool(open_t <= ts.time() <= close_t)


def get_settlement_date(
    trade_date: date | datetime | pd.Timestamp,
    lag_days: int | None = None,
    calendar: NSEHolidayCalendar | None = None,
) -> date:
    """Calculate T+N settlement date (T+1 effective 2023-01-27, T+2 prior)."""
    current = trade_date.date() if isinstance(trade_date, (datetime, pd.Timestamp)) else trade_date
    effective_lag = (
        lag_days
        if lag_days is not None
        else (1 if current >= NSE_T1_EFFECTIVE_DATE else 2)
    )
    cal = calendar or NSEHolidayCalendar()

    settled_days = 0
    while settled_days < effective_lag:
        current += timedelta(days=1)
        if is_settlement_day(current, cal):
            settled_days += 1

    return current
