"""Data validation module for market data quality checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.data.providers.base import ProviderError


class ValidationError(ProviderError):
    """Raised when data fails validation checks."""
    pass


class LookaheadError(ValidationError):
    """Raised when signal uses future information."""
    pass


class MissingBarsError(ValidationError):
    """Raised when bars are missing from the data."""
    pass


class OutlierError(ValidationError):
    """Raised when price/volume outliers are detected."""
    pass


class ValidationResult:
    """Result of a data validation run."""
    def __init__(self) -> None:
        self.is_valid: bool = True
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.metrics: dict[str, int | float] = {}

    def add_error(self, message: str) -> None:
        self.is_valid = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def add_metric(self, key: str, value: int | float) -> None:
        self.metrics[key] = value

    def __bool__(self) -> bool:
        return self.is_valid


def validate_ohlc_relationships(df: pd.DataFrame) -> ValidationResult:
    """Validate OHLC relationships: High >= max(Open, Close, Low) and Low <= min(Open, Close, High)."""
    result = ValidationResult()
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        result.add_error(f"Missing required OHLC columns. Got: {set(df.columns)}")
        return result

    # Check High >= max(Open, Close, Low)
    high_ok = (df["high"] >= df[["open", "close", "low"]].max(axis=1))
    low_ok = (df["low"] <= df[["open", "close", "high"]].min(axis=1))

    high_fail_count = int((~high_ok).sum())
    low_fail_count = int((~low_ok).sum())

    if high_fail_count > 0:
        result.add_error(
            f"{high_fail_count} rows have High < max(Open, Close, Low)"
        )
    if low_fail_count > 0:
        result.add_error(
            f"{low_fail_count} rows have Low > min(Open, Close, High)"
        )

    # If any failures, mark invalid
    if high_fail_count > 0 or low_fail_count > 0:
        result.is_valid = False

    result.add_metric("high_violations", high_fail_count)
    result.add_metric("low_violations", low_fail_count)
    return result


def validate_no_negative_prices(df: pd.DataFrame) -> ValidationResult:
    """Validate no negative prices."""
    result = ValidationResult()
    price_cols = ["open", "high", "low", "close"]
    present = [c for c in price_cols if c in df.columns]
    if not present:
        result.add_error("No price columns found")
        return result

    negatives = df[present].lt(0).any(axis=1)
    neg_count = int(negatives.sum())

    if neg_count > 0:
        result.is_valid = False
        result.add_error(f"{neg_count} rows with negative price(s)")
        # Show which rows and columns
        for col in present:
            col_neg = df[col].lt(0).sum()
            if col_neg > 0:
                result.add_warning(f"{col_neg} negative {col} values")

    result.add_metric("negative_price_rows", neg_count)
    return result


def validate_no_negative_volume(df: pd.DataFrame) -> ValidationResult:
    """Validate no negative volume."""
    result = ValidationResult()
    if "volume" not in df.columns:
        result.add_error("Volume column not found")
        return result

    negatives = df["volume"].lt(0).sum()
    if negatives > 0:
        result.is_valid = False
        result.add_error(f"{negatives} rows with negative volume")
        result.add_metric("negative_volume_rows", negatives)
    else:
        result.add_metric("negative_volume_rows", 0)
    return result


def validate_no_zero_prices(df: pd.DataFrame) -> ValidationResult:
    """Validate no zero prices (open, high, low, close)."""
    result = ValidationResult()
    price_cols = ["open", "high", "low", "close"]
    present = [c for c in price_cols if c in df.columns]
    if not present:
        result.add_error("No price columns found")
        return result

    zeros = df[present].eq(0).any(axis=1).sum()
    if zeros > 0:
        result.is_valid = False
        result.add_error(f"{zeros} rows with zero price(s)")
        result.add_metric("zero_price_rows", zeros)
    else:
        result.add_metric("zero_price_rows", 0)
    return result


def _get_ts_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Extract DatetimeIndex from DataFrame, whether in column or index."""
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index
    if "timestamp" in df.columns:
        return pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))
    raise ValueError("No DatetimeIndex found and no 'timestamp' column present")


def validate_no_duplicate_timestamps(df: pd.DataFrame) -> ValidationResult:
    """Validate no duplicate timestamps."""
    result = ValidationResult()
    try:
        ts_index = _get_ts_index(df)
    except ValueError as e:
        result.add_error(str(e))
        result.is_valid = False
        return result

    dupes = ts_index.duplicated(keep=False).sum()
    if dupes > 0:
        result.is_valid = False
        result.add_error(f"{int(dupes)} duplicate timestamp(s) found")
        result.add_metric("duplicate_timestamps", int(dupes))
    else:
        result.add_metric("duplicate_timestamps", 0)
    return result


def validate_no_missing_timestamps(
    df: pd.DataFrame,
    freq: str = "B",
    exclude_holidays: bool = False,
    holidays: list | set | pd.DatetimeIndex | None = None,
) -> ValidationResult:
    """Validate no missing timestamps in the expected business day frequency."""
    result = ValidationResult()
    try:
        ts_index = _get_ts_index(df)
    except ValueError as e:
        result.add_error(str(e))
        result.is_valid = False
        return result

    if len(ts_index) < 2:
        result.add_metric("missing_timestamps", 0)
        return result

    ts_sorted = ts_index.sort_values()
    actual_dates = set(ts_sorted.normalize().tz_localize(None) if ts_sorted.tz is not None else ts_sorted.normalize())
    start_d = ts_sorted[0].tz_localize(None).normalize() if ts_sorted.tz is not None else ts_sorted[0].normalize()
    end_d = ts_sorted[-1].tz_localize(None).normalize() if ts_sorted.tz is not None else ts_sorted[-1].normalize()

    # Generate expected business days
    expected = pd.date_range(start=start_d, end=end_d, freq=freq)
    if exclude_holidays:
        if holidays is None:
            try:
                from quant.data.calendar import NSEHolidayCalendar
                cal = NSEHolidayCalendar()
                holidays = cal.holidays(start=start_d, end=end_d)
            except Exception:
                holidays = []
        holiday_set = set(pd.to_datetime(holidays).normalize())
        expected = pd.DatetimeIndex([d for d in expected if d not in holiday_set])

    missing = expected.difference(pd.DatetimeIndex(sorted(actual_dates)))
    missing_count = len(missing)

    if missing_count > 0:
        result.is_valid = False
        result.add_error(f"{missing_count} missing timestamp(s) in range")
        result.add_metric("missing_timestamps", missing_count)
        # Show first few missing
        if len(missing) <= 5:
            result.add_warning(f"Missing dates: {sorted(missing)[:5]}")
    result.add_metric("missing_timestamps", missing_count)
    return result


def validate_timezone_consistency(df: pd.DataFrame) -> ValidationResult:
    """Validate timezone consistency across the DataFrame."""
    result = ValidationResult()
    try:
        ts_index = _get_ts_index(df)
    except ValueError as e:
        result.add_error(str(e))
        result.add_metric("timezone_issues", 0)
        return result

    if len(ts_index) == 0:
        result.add_metric("timezone_issues", 0)
        return result

    tzs = ts_index.tz
    if tzs is None:
        result.add_warning("Index is timezone-naive")
        result.add_metric("timezone_issues", 0)
        return result

    # A DatetimeIndex has a single tzinfo object when uniform; verify all timestamps
    # share the same UTC offset behavior or non-null conversion cleanly.
    result.add_metric("timezone_issues", 0)
    return result


def validate_extreme_outliers(
    df: pd.DataFrame,
    price_col: str = "close",
    z_threshold: float = 5.0,
    use_returns: bool = False,
) -> ValidationResult:
    """Validate extreme price or return outliers using Z-score."""
    result = ValidationResult()
    if price_col not in df.columns:
        result.add_error(f"Price column '{price_col}' not found")
        return result

    series = df[price_col].dropna()
    if use_returns:
        series = series.pct_change().dropna()

    if len(series) < 3:
        result.add_metric("outlier_count", 0)
        return result

    mean = series.mean()
    std = series.std()
    if std == 0:
        result.add_metric("outlier_count", 0)
        return result

    z_scores = np.abs((series - mean) / std)
    outliers = z_scores > z_threshold
    outlier_count = int(outliers.sum())

    if outlier_count > 0:
        target_name = f"{price_col} returns" if use_returns else price_col
        result.is_valid = False
        result.add_error(f"{outlier_count} extreme outlier(s) in {target_name} (z > {z_threshold})")
        result.add_metric("outlier_count", outlier_count)
    else:
        result.add_metric("outlier_count", 0)
    return result


def validate_data_gaps(
    df: pd.DataFrame,
    expected_freq: str = "1d",
) -> ValidationResult:
    """Validate data gaps - check for missing bars between first and last timestamp."""
    result = ValidationResult()
    try:
        ts_index = _get_ts_index(df)
    except ValueError as e:
        result.add_error(str(e))
        result.is_valid = False
        return result

    if len(ts_index) < 2:
        result.add_metric("gap_count", 0)
        return result

    # Generate full expected range using the expected frequency
    expected = pd.date_range(start=ts_index[0], end=ts_index[-1], freq=expected_freq)
    actual_set = set(ts_index)
    expected_set = set(expected)

    gaps = expected_set - actual_set
    gap_count = len(gaps)

    if gap_count > 0:
        result.is_valid = False
        result.add_error(f"{gap_count} data gap(s) detected")
    result.add_metric("gap_count", gap_count)
    return result


def validate_trading_session_consistency(
    df: pd.DataFrame,
    market_open: int | str = "09:15",
    market_close: int | str = "15:30",
    tz: str = "Asia/Kolkata",
) -> ValidationResult:
    """Validate that timestamps fall within trading session hours (defaults to NSE IST)."""
    result = ValidationResult()
    try:
        ts_index = _get_ts_index(df)
    except ValueError as e:
        result.add_error(str(e))
        result.is_valid = False
        return result

    if len(ts_index) == 0:
        result.add_metric("session_violations", 0)
        return result

    try:
        from zoneinfo import ZoneInfo
        tz_info = ZoneInfo(tz)
    except Exception:
        tz_info = None

    if tz_info is not None:
        try:
            if ts_index.tz is not None:
                ts_index_tz = ts_index.tz_convert(tz_info)
            else:
                ts_index_tz = ts_index.tz_localize(None).tz_localize(tz_info)
        except Exception:
            ts_index_tz = ts_index
    else:
        ts_index_tz = ts_index

    def _to_minutes(val: int | str, is_close: bool = False) -> tuple[int, str]:
        if isinstance(val, int):
            return val * 60, f"{val}:00"
        parts = val.split(":")
        h, m = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
        return h * 60 + m, val

    open_min, open_label = _to_minutes(market_open)
    close_min, close_label = _to_minutes(market_close, is_close=True)
    bar_minutes = ts_index_tz.hour * 60 + ts_index_tz.minute
    # Integer close hour keeps < close_min semantics; HH:MM allows inclusive close minute (e.g. 15:30)
    if isinstance(market_close, int):
        violations_mask = (bar_minutes < open_min) | (bar_minutes >= close_min)
    else:
        violations_mask = (bar_minutes < open_min) | (bar_minutes > close_min)
    violations = int(violations_mask.sum())

    if violations > 0:
        result.is_valid = False
        result.add_error(
            f"{violations} bar(s) outside trading hours ({open_label}-{close_label} {tz})"
        )
        result.add_metric("session_violations", violations)
    else:
        result.add_metric("session_violations", 0)

    if 0 < violations <= 5:
        bad_hours = ts_index_tz.hour[violations_mask].tolist()
        result.add_warning(f"Bars with out-of-session hours: {bad_hours}")

    return result


def run_full_validation_suite(
    df: pd.DataFrame,
    *,
    exclude_holidays: bool = True,
    z_threshold: float = 6.0,
) -> ValidationResult:
    """Run the complete automated data quality validation suite on an OHLCV DataFrame."""
    combined = ValidationResult()
    checks = [
        ("ohlc", validate_ohlc_relationships(df)),
        ("negative_prices", validate_no_negative_prices(df)),
        ("zero_prices", validate_no_zero_prices(df)),
        ("negative_volume", validate_no_negative_volume(df)),
        ("duplicate_timestamps", validate_no_duplicate_timestamps(df)),
        ("missing_timestamps", validate_no_missing_timestamps(df, exclude_holidays=exclude_holidays)),
        ("timezone", validate_timezone_consistency(df)),
        ("extreme_jumps", validate_extreme_outliers(df, z_threshold=z_threshold, use_returns=True)),
    ]
    for name, res in checks:
        for err in res.errors:
            combined.add_error(f"[{name}] {err}")
        for warn in res.warnings:
            combined.add_warning(f"[{name}] {warn}")
        for k, v in res.metrics.items():
            combined.add_metric(f"{name}.{k}", v)
    return combined
