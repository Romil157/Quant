"""
src/quant/data/calendar.py

NSE/BSE Indian exchange trading calendar, market hours, Muhurat trading
session exceptions, and T+1 settlement cycle engine.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    nearest_workday,
)

# Indian Standard Timezone
NSE_TIMEZONE = "Asia/Kolkata"

# NSE Cash Market Hours (IST)
NSE_PRE_OPEN_START = time(9, 0)
NSE_PRE_OPEN_END = time(9, 8)
NSE_MARKET_OPEN = time(9, 15)
NSE_MARKET_CLOSE = time(15, 30)

# Muhurat Trading Evening Window (IST)
NSE_MUHURAT_START = time(18, 0)
NSE_MUHURAT_END = time(19, 15)

# Statutory settlement lag for Indian equities (T+1 rolling settlement since Jan 2023)
NSE_EQUITY_SETTLEMENT_DAYS = 1

# Known Diwali Laxmi Pujan dates for Muhurat Trading sessions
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
# Extracted from official NSE annual trading holiday circulars.
NSE_OFFICIAL_HOLIDAYS: set[date] = {
    # 2018
    date(2018, 1, 26), date(2018, 2, 13), date(2018, 3, 2), date(2018, 3, 29),
    date(2018, 3, 30), date(2018, 5, 1), date(2018, 8, 15), date(2018, 8, 22),
    date(2018, 9, 13), date(2018, 9, 20), date(2018, 10, 2), date(2018, 10, 18),
    date(2018, 11, 8), date(2018, 11, 23), date(2018, 12, 25),
    # 2019
    date(2019, 3, 4), date(2019, 3, 21), date(2019, 4, 17), date(2019, 4, 19),
    date(2019, 4, 29), date(2019, 5, 1), date(2019, 6, 5), date(2019, 8, 12),
    date(2019, 8, 15), date(2019, 9, 2), date(2019, 9, 10), date(2019, 10, 2),
    date(2019, 10, 8), date(2019, 10, 21), date(2019, 10, 28), date(2019, 11, 12),
    date(2019, 12, 25),
    # 2020
    date(2020, 2, 21), date(2020, 3, 10), date(2020, 4, 2), date(2020, 4, 6),
    date(2020, 4, 10), date(2020, 4, 14), date(2020, 5, 1), date(2020, 5, 25),
    date(2020, 10, 2), date(2020, 11, 16), date(2020, 11, 30), date(2020, 12, 25),
    # 2021
    date(2021, 1, 26), date(2021, 3, 11), date(2021, 3, 29), date(2021, 4, 2),
    date(2021, 4, 14), date(2021, 4, 21), date(2021, 5, 13), date(2021, 7, 21),
    date(2021, 8, 19), date(2021, 9, 10), date(2021, 10, 15), date(2021, 11, 5),
    date(2021, 11, 19),
    # 2022
    date(2022, 1, 26), date(2022, 3, 1), date(2022, 3, 18), date(2022, 4, 14),
    date(2022, 4, 15), date(2022, 5, 3), date(2022, 8, 9), date(2022, 8, 15),
    date(2022, 8, 31), date(2022, 10, 5), date(2022, 10, 26), date(2022, 11, 8),
    # 2023
    date(2023, 1, 26), date(2023, 3, 7), date(2023, 3, 30), date(2023, 4, 4),
    date(2023, 4, 7), date(2023, 4, 14), date(2023, 5, 1), date(2023, 6, 29),
    date(2023, 8, 15), date(2023, 9, 19), date(2023, 10, 2), date(2023, 10, 24),
    date(2023, 11, 14), date(2023, 11, 27), date(2023, 12, 25),
    # 2024
    date(2024, 1, 22), date(2024, 1, 26), date(2024, 3, 8), date(2024, 3, 25),
    date(2024, 3, 29), date(2024, 4, 11), date(2024, 4, 17), date(2024, 5, 1),
    date(2024, 5, 20), date(2024, 6, 17), date(2024, 7, 17), date(2024, 8, 15),
    date(2024, 10, 2), date(2024, 11, 15), date(2024, 11, 20), date(2024, 12, 25),
    # 2025
    date(2025, 2, 26), date(2025, 3, 14), date(2025, 3, 31), date(2025, 4, 10),
    date(2025, 4, 14), date(2025, 4, 18), date(2025, 5, 1), date(2025, 6, 7),
    date(2025, 8, 15), date(2025, 8, 27), date(2025, 10, 2), date(2025, 10, 22),
    date(2025, 11, 5), date(2025, 12, 25),
    # 2026
    date(2026, 1, 26), date(2026, 2, 16), date(2026, 3, 4), date(2026, 3, 20),
    date(2026, 4, 3), date(2026, 4, 14), date(2026, 5, 1), date(2026, 5, 27),
    date(2026, 8, 15), date(2026, 9, 14), date(2026, 10, 2), date(2026, 10, 20),
    date(2026, 11, 9), date(2026, 11, 24), date(2026, 12, 25),
}


class NSEHolidayCalendar(AbstractHolidayCalendar):
    """
    Pandas-compatible holiday calendar for the National Stock Exchange of India (NSE).

    Uses statutory fixed national holidays and official circular lists.
    Excludes Muhurat trading days so special evening sessions remain valid trading days.
    """

    rules = [
        Holiday("Republic Day", month=1, day=26, observance=nearest_workday),
        Holiday("Dr. Ambedkar Jayanti", month=4, day=14, observance=nearest_workday),
        Holiday("Maharashtra Day", month=5, day=1, observance=nearest_workday),
        Holiday("Independence Day", month=8, day=15, observance=nearest_workday),
        Holiday("Mahatma Gandhi Jayanti", month=10, day=2, observance=nearest_workday),
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]

    def holidays(
        self,
        start: date | datetime | pd.Timestamp | None = None,
        end: date | datetime | pd.Timestamp | None = None,
        return_name: bool = False,
    ) -> pd.DatetimeIndex:
        """
        Return DatetimeIndex of official NSE trading holidays in the specified window.
        """
        start_dt = pd.to_datetime(start).date() if start is not None else date(2018, 1, 1)
        end_dt = pd.to_datetime(end).date() if end is not None else date(2026, 12, 31)

        # Filter official circular holidays
        official_in_range = {
            d for d in NSE_OFFICIAL_HOLIDAYS
            if start_dt <= d <= end_dt
        }

        # Also get rule-based holidays for forward years outside the lookup table
        try:
            rule_holidays = super().holidays(start=start_dt, end=end_dt)
            rule_dates = {d.date() for d in rule_holidays}
        except Exception:
            rule_dates = set()

        all_holidays = sorted(official_in_range | rule_dates)

        # Exclude Muhurat trading dates: Muhurat is a live trading session
        active_holidays = [
            d for d in all_holidays
            if d not in MUHURAT_TRADING_DATES and d.weekday() < 5
        ]

        return pd.DatetimeIndex([pd.Timestamp(d) for d in active_holidays])


def is_muhurat_trading_day(dt: date | datetime | pd.Timestamp) -> bool:
    """
    Check if a given date is an official Muhurat Trading day (Diwali Laxmi Pujan).

    Muhurat trading is a special live trading session executed on the evening
    of Diwali, treated as a valid trading date rather than an exchange closure.
    """
    check_date = dt.date() if isinstance(dt, (datetime, pd.Timestamp)) else dt
    return check_date in MUHURAT_TRADING_DATES


def is_trading_day(
    dt: date | datetime | pd.Timestamp,
    calendar: NSEHolidayCalendar | None = None,
) -> bool:
    """Check if a date is a valid NSE trading day (weekday, non-holiday, or Muhurat)."""
    check_date = dt.date() if isinstance(dt, (datetime, pd.Timestamp)) else dt

    # Saturday or Sunday
    if check_date.weekday() >= 5:
        # Note: Sunday Muhurat trading has occasionally occurred (e.g. 2019, 2023)
        return is_muhurat_trading_day(check_date)

    if is_muhurat_trading_day(check_date):
        return True

    cal = calendar or NSEHolidayCalendar()
    holidays = set(cal.holidays(start=check_date, end=check_date).date)
    return check_date not in holidays


def get_settlement_date(
    trade_date: date | datetime | pd.Timestamp,
    lag_days: int = NSE_EQUITY_SETTLEMENT_DAYS,
    calendar: NSEHolidayCalendar | None = None,
) -> date:
    """
    Calculate T+N settlement date under Indian market conventions.

    Standard equity settlement in India is T+1 rolling settlement (effective Jan 2023).
    Skips weekends and statutory NSE exchange holidays.
    """
    current = trade_date.date() if isinstance(trade_date, (datetime, pd.Timestamp)) else trade_date
    cal = calendar or NSEHolidayCalendar()

    settled_days = 0
    while settled_days < lag_days:
        current += timedelta(days=1)
        if is_trading_day(current, cal):
            settled_days += 1

    return current
