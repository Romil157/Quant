"""Information-driven market microstructure bar generation.

Implements Volume Bars, Dollar Bars, and Tick Imbalance Bars (AFML standard, Marcos Lopez de Prado).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _extract_timestamps(df: pd.DataFrame) -> np.ndarray:
    if isinstance(df.index, pd.DatetimeIndex):
        return np.asarray(df.index.to_numpy())
    if "timestamp" in df.columns:
        return np.asarray(pd.to_datetime(df["timestamp"]).to_numpy())
    return np.arange(len(df))


def create_volume_bars(
    df: pd.DataFrame,
    volume_threshold: float,
    price_col: str = "close",
    volume_col: str = "volume",
) -> pd.DataFrame:
    """Sample OHLCV bars based on aggregated traded volume."""
    if df.empty or volume_threshold <= 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "dollar_value", "tick_count"])

    timestamps = _extract_timestamps(df)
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
        result_df = result_df.set_index("timestamp")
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

    timestamps = _extract_timestamps(df)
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
        result_df = result_df.set_index("timestamp")
    return result_df


def create_tick_imbalance_bars(
    df: pd.DataFrame,
    expected_imbalance_window: int = 50,
    price_col: str = "close",
    volume_col: str = "volume",
    *,
    use_ewma: bool = False,
    ewma_alpha: float = 0.1,
) -> pd.DataFrame:
    """Sample OHLCV bars based on accumulated signed tick imbalance (AFML Ch. 2).

    Computes tick rule signs b_t in {-1, +1} and accumulates signed flow theta_T = sum b_t.
    When ``use_ewma=False`` (default), emits a bar when ``|theta_T| >= expected_imbalance_window``.
    When ``use_ewma=True``, dynamically updates expected bar length E[T] and expected imbalance
    E[b_t] via exponential moving averages.
    """
    if df.empty or expected_imbalance_window <= 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "dollar_value", "tick_count"])

    timestamps = _extract_timestamps(df)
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
    exp_t = float(expected_imbalance_window)
    exp_b = 0.5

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

        threshold = max(1.0, exp_t * abs(exp_b)) if use_ewma else float(expected_imbalance_window)
        if abs(cum_imbalance) >= threshold:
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
            if use_ewma:
                exp_t = (1.0 - ewma_alpha) * exp_t + ewma_alpha * float(cur_ticks)
                bar_b_mean = cum_imbalance / max(1, cur_ticks)
                exp_b = (1.0 - ewma_alpha) * exp_b + ewma_alpha * bar_b_mean
                if abs(exp_b) < 0.05:
                    exp_b = 0.05 if exp_b >= 0 else -0.05
            cur_open = None
            cur_high = -np.inf
            cur_low = np.inf
            cur_volume = 0.0
            cur_dollar = 0.0
            cur_ticks = 0
            cum_imbalance = 0.0

    result_df = pd.DataFrame(bars)
    if not result_df.empty and "timestamp" in result_df.columns:
        result_df = result_df.set_index("timestamp")
    return result_df


__all__ = [
    "create_volume_bars",
    "create_dollar_bars",
    "create_tick_imbalance_bars",
]
