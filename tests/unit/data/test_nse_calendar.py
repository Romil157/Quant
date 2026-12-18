"""Unit tests for NSE trading calendar, Muhurat exceptions, and T+1 settlement."""
from __future__ import annotations

from datetime import date

import pandas as pd

from quant.data.calendar import (
    NSE_EQUITY_SETTLEMENT_DAYS,
    NSEHolidayCalendar,
    get_settlement_date,
    is_muhurat_trading_day,
    is_trading_day,
)
from quant.data.validation import validate_no_missing_timestamps


def test_nse_statutory_holidays():
    """Verify that statutory national and exchange holidays are present in calendar."""
    cal = NSEHolidayCalendar()
    holidays_2024 = set(cal.holidays(start=date(2024, 1, 1), end=date(2024, 12, 31)).date)

    # Key official NSE holidays in 2024
    assert date(2024, 1, 26) in holidays_2024  # Republic Day
    assert date(2024, 8, 15) in holidays_2024  # Independence Day
    assert date(2024, 10, 2) in holidays_2024  # Mahatma Gandhi Jayanti
    assert date(2024, 12, 25) in holidays_2024  # Christmas
    assert date(2024, 3, 29) in holidays_2024  # Good Friday


def test_muhurat_trading_exception():
    """Verify Muhurat trading day is treated as a valid trading session, not an exchange closure."""
    cal = NSEHolidayCalendar()

    # 2024 Diwali Laxmi Pujan (Nov 1, 2024)
    diwali_2024 = date(2024, 11, 1)
    assert is_muhurat_trading_day(diwali_2024)

    # Muhurat trading day must NOT be flagged as a closed holiday
    holidays_2024 = set(cal.holidays(start=date(2024, 11, 1), end=date(2024, 11, 30)).date)
    assert diwali_2024 not in holidays_2024

    # is_trading_day must return True
    assert is_trading_day(diwali_2024, cal)


def test_t_plus_1_equity_settlement():
    """Verify India T+1 rolling equity settlement logic across weekdays, weekends, and holidays."""
    cal = NSEHolidayCalendar()
    assert NSE_EQUITY_SETTLEMENT_DAYS == 1

    # Standard weekday: Monday -> Tuesday
    mon = date(2024, 5, 6)
    assert get_settlement_date(mon, lag_days=1, calendar=cal) == date(2024, 5, 7)

    # Weekend roll: Friday -> Monday
    fri = date(2024, 5, 3)
    assert get_settlement_date(fri, lag_days=1, calendar=cal) == date(2024, 5, 6)

    # Holiday jump: Wednesday Aug 14, 2024 -> Thursday is Aug 15 (Independence Day holiday) -> settles Monday Aug 19
    wed_before_indep = date(2024, 8, 14)
    assert get_settlement_date(wed_before_indep, lag_days=1, calendar=cal) == date(2024, 8, 16)


def test_validate_no_missing_timestamps_with_nse_calendar():
    """Verify data validation excludes NSE trading holidays cleanly."""
    # Create business days omitting Jan 26, 2024 (Republic Day)
    dates = pd.date_range("2024-01-22", "2024-01-30", freq="B")
    # Drop Jan 26 (Friday Republic Day holiday)
    dates_without_jan26 = dates[dates != pd.Timestamp("2024-01-26")]

    df = pd.DataFrame(
        {"close": [100.0] * len(dates_without_jan26)},
        index=dates_without_jan26,
    )
    df.index.name = "timestamp"

    # With exclude_holidays=True, Republic Day should be recognized as a holiday
    res = validate_no_missing_timestamps(df, exclude_holidays=True)
    assert res.is_valid
    assert res.metrics.get("missing_timestamps") == 0


def test_no_phantom_weekday_holidays_and_sunday_muhurat_settlement():
    """NSE does not shift weekend holidays to adjacent weekdays, nor settle on Sundays."""
    cal = NSEHolidayCalendar()
    holidays_2025 = set(cal.holidays(start=date(2025, 1, 1), end=date(2025, 12, 31)).date)
    holidays_2026 = set(cal.holidays(start=date(2026, 1, 1), end=date(2026, 12, 31)).date)

    # Jan 26 2025 (Sun) and Aug 15 2026 (Sat) must NOT create Mon/Fri phantom closures
    assert date(2025, 1, 27) not in holidays_2025
    assert date(2026, 8, 14) not in holidays_2026
    assert is_trading_day(date(2025, 1, 27), cal) is True
    assert is_trading_day(date(2026, 8, 14), cal) is True

    # return_name=True returns named holiday Series
    named = cal.holidays(start=date(2024, 1, 1), end=date(2024, 12, 31), return_name=True)
    assert isinstance(named, pd.Series)
    assert named.loc[pd.Timestamp("2024-01-26")] == "Republic Day"

    # Pre-2023 uses T+2; Friday Nov 10, 2023 -> Sunday Nov 12 Muhurat skipped for settlement -> Mon Nov 13
    assert get_settlement_date(date(2022, 5, 2), calendar=cal) == date(2022, 5, 5)  # May 3 Id-Ul-Fitr holiday + T+2
    assert get_settlement_date(date(2023, 11, 10), lag_days=1, calendar=cal) == date(2023, 11, 13)
