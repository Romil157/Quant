"""Tests for information-driven market microstructure bars."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data.bars import (
    create_dollar_bars,
    create_tick_imbalance_bars,
    create_volume_bars,
)


@pytest.fixture
def synthetic_tick_data() -> pd.DataFrame:
    """Generate reproducible high-frequency synthetic trade data."""
    rng = np.random.default_rng(42)
    n_ticks = 1000

    timestamps = pd.date_range("2026-01-01 09:30:00", periods=n_ticks, freq="1s")
    price_innovations = rng.normal(0.0, 0.05, size=n_ticks)
    prices = 100.0 + np.cumsum(price_innovations)
    volumes = rng.integers(10, 100, size=n_ticks)

    return pd.DataFrame({
        "timestamp": timestamps,
        "close": prices,
        "volume": volumes,
    })


def test_volume_bars_generation(synthetic_tick_data):
    """Verify volume bar sampling and OHLC integrity."""
    threshold = 500.0
    bars = create_volume_bars(synthetic_tick_data, volume_threshold=threshold)

    assert not bars.empty
    assert len(bars) > 5

    # Check OHLC bounds
    assert (bars["high"] >= bars["low"]).all()
    assert (bars["high"] >= bars["open"]).all()
    assert (bars["high"] >= bars["close"]).all()
    assert (bars["low"] <= bars["open"]).all()
    assert (bars["low"] <= bars["close"]).all()

    # Each bar's volume must be at least the threshold
    assert (bars["volume"] >= threshold).all()


def test_dollar_bars_generation(synthetic_tick_data):
    """Verify dollar bar sampling and dollar value threshold."""
    threshold = 50_000.0
    bars = create_dollar_bars(synthetic_tick_data, dollar_threshold=threshold)

    assert not bars.empty
    assert (bars["dollar_value"] >= threshold).all()
    assert (bars["high"] >= bars["low"]).all()


def test_tick_imbalance_bars_generation(synthetic_tick_data):
    """Verify tick imbalance bars correctly identify directional flow."""
    threshold = 15
    bars = create_tick_imbalance_bars(synthetic_tick_data, expected_imbalance_window=threshold)

    assert not bars.empty
    assert (bars["tick_count"] >= threshold).all()
    assert (bars["high"] >= bars["low"]).all()


def test_bars_empty_dataframe():
    """Verify bars gracefully handle empty input DataFrames."""
    empty_df = pd.DataFrame(columns=["close", "volume"])

    v_bars = create_volume_bars(empty_df, volume_threshold=100)
    d_bars = create_dollar_bars(empty_df, dollar_threshold=1000)
    t_bars = create_tick_imbalance_bars(empty_df, expected_imbalance_window=10)

    assert v_bars.empty
    assert d_bars.empty
    assert t_bars.empty
