"""Information-driven market microstructure bar generation.

Implements Volume Bars, Dollar Bars, and Tick Imbalance Bars (AFML standard, Marcos Lopez de Prado).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def create_volume_bars(
    df: pd.DataFrame,
    volume_threshold: float,
    price_col: str = "close",
    volume_col: str = "volume",
) -> pd.DataFrame:
    """Sample OHLCV bars based on aggregated traded volume.

    Args:
        df: Input DataFrame containing price and volume series.
        volume_threshold: Aggregate volume required to emit a new bar.
        price_col: Column name representing trade/bar price.
        volume_col: Column name representing traded volume.

    Returns:
        DataFrame with information-driven volume bars.
    """
    if df.empty or volume_threshold <= 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "dollar_value", "tick_count"])

    timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else df.get("timestamp", pd.Series(range(len(df))))
    prices = df[price_col].to_numpy(dtype=float)
    volumes = df[volume_col].to_numpy(dtype=float)

    bars: list[dict[str, object]] = []

    cur_open: float | None = None
    cur_high = -np.inf
    cur_low = np.inf
    cur_volume = 0.0
    cur_dollar = 0.0
    cur_ticks = 0

    for i in range(len(prices)):
        p = float(prices[i])
        v = float(volumes[i])
        t = timestamps[i]

        if cur_open is None:
            cur_open = p
            cur_high = p
            cur_low = p

        cur_high = max(cur_high, p)
        cur_low = min(cur_low, p)
        cur_volume += v
        cur_dollar += p * v
        cur_ticks += 1

        if cur_volume >= volume_threshold:
            bars.append({
                "timestamp": t,
                "open": cur_open,
                "high": cur_high,
                "low": cur_low,
                "close": p,
                "volume": cur_volume,
                "dollar_value": cur_dollar,
                "tick_count": cur_ticks,
            })
            cur_open = None
            cur_high = -np.inf
            cur_low = np.inf
            cur_volume = 0.0
            cur_dollar = 0.0
            cur_ticks = 0

    result_df = pd.DataFrame(bars)
    if not result_df.empty and "timestamp" in result_df.columns:
        result_df.set_index("timestamp", inplace=True)
    return result_df


def create_dollar_bars(
    df: pd.DataFrame,
    dollar_threshold: float,
    price_col: str = "close",
    volume_col: str = "volume",
) -> pd.DataFrame:
    """Sample OHLCV bars based on aggregate traded notional dollar value.

    Args:
        df: Input DataFrame containing price and volume series.
        dollar_threshold: Aggregate notional value ($) required to emit a new bar.
        price_col: Column name representing trade/bar price.
        volume_col: Column name representing traded volume.

    Returns:
        DataFrame with information-driven dollar bars.
    """
    if df.empty or dollar_threshold <= 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "dollar_value", "tick_count"])

    timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else df.get("timestamp", pd.Series(range(len(df))))
    prices = df[price_col].to_numpy(dtype=float)
    volumes = df[volume_col].to_numpy(dtype=float)

    bars: list[dict[str, object]] = []

    cur_open: float | None = None
    cur_high = -np.inf
    cur_low = np.inf
    cur_volume = 0.0
    cur_dollar = 0.0
    cur_ticks = 0

    for i in range(len(prices)):
        p = float(prices[i])
        v = float(volumes[i])
        t = timestamps[i]

        if cur_open is None:
            cur_open = p
            cur_high = p
            cur_low = p

        cur_high = max(cur_high, p)
        cur_low = min(cur_low, p)
        cur_volume += v
        notional = p * v
        cur_dollar += notional
        cur_ticks += 1

        if cur_dollar >= dollar_threshold:
            bars.append({
                "timestamp": t,
                "open": cur_open,
                "high": cur_high,
                "low": cur_low,
                "close": p,
                "volume": cur_volume,
                "dollar_value": cur_dollar,
                "tick_count": cur_ticks,
            })
            cur_open = None
            cur_high = -np.inf
            cur_low = np.inf
            cur_volume = 0.0
            cur_dollar = 0.0
            cur_ticks = 0

    result_df = pd.DataFrame(bars)
    if not result_df.empty and "timestamp" in result_df.columns:
        result_df.set_index("timestamp", inplace=True)
    return result_df


def create_tick_imbalance_bars(
    df: pd.DataFrame,
    expected_imbalance_window: int = 50,
    price_col: str = "close",
    volume_col: str = "volume",
) -> pd.DataFrame:
    """Sample OHLCV bars based on accumulated signed tick imbalance (Marcos Lopez de Prado).

    Computes tick rule signs b_t in {-1, +1} and accumulates signed flow theta_T = sum b_t.
    Samples a bar when |theta_T| >= threshold.

    Args:
        df: Input DataFrame containing price and volume series.
        expected_imbalance_window: Minimum absolute tick imbalance threshold to emit a bar.
        price_col: Column name representing trade/bar price.
        volume_col: Column name representing traded volume.

    Returns:
        DataFrame with tick imbalance bars.
    """
    if df.empty or expected_imbalance_window <= 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "dollar_value", "tick_count"])

    timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else df.get("timestamp", pd.Series(range(len(df))))
    prices = df[price_col].to_numpy(dtype=float)
    volumes = df[volume_col].to_numpy(dtype=float)

    bars: list[dict[str, object]] = []

    cur_open: float | None = None
    cur_high = -np.inf
    cur_low = np.inf
    cur_volume = 0.0
    cur_dollar = 0.0
    cur_ticks = 0
    cum_imbalance = 0.0

    last_b = 1.0

    for i in range(len(prices)):
        p = float(prices[i])
        v = float(volumes[i])
        t = timestamps[i]

        # Tick rule
        if i == 0:
            b = 1.0
        else:
            dp = p - float(prices[i - 1])
            if dp > 0:
                b = 1.0
            elif dp < 0:
                b = -1.0
            else:
                b = last_b
        last_b = b

        if cur_open is None:
            cur_open = p
            cur_high = p
            cur_low = p

        cur_high = max(cur_high, p)
        cur_low = min(cur_low, p)
        cur_volume += v
        cur_dollar += p * v
        cur_ticks += 1
        cum_imbalance += b

        if abs(cum_imbalance) >= expected_imbalance_window:
            bars.append({
                "timestamp": t,
                "open": cur_open,
                "high": cur_high,
                "low": cur_low,
                "close": p,
                "volume": cur_volume,
                "dollar_value": cur_dollar,
                "tick_count": cur_ticks,
            })
            cur_open = None
            cur_high = -np.inf
            cur_low = np.inf
            cur_volume = 0.0
            cur_dollar = 0.0
            cur_ticks = 0
            cum_imbalance = 0.0

    result_df = pd.DataFrame(bars)
    if not result_df.empty and "timestamp" in result_df.columns:
        result_df.set_index("timestamp", inplace=True)
    return result_df


__all__ = [
    "create_volume_bars",
    "create_dollar_bars",
    "create_tick_imbalance_bars",
]
