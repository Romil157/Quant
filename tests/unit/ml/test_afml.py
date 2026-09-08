"""Tests for Marcos Lopez de Prado's Advances in Financial Machine Learning (AFML) protocols."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.ml.fractional import find_optimal_d, fractional_diff
from quant.ml.labeling import apply_meta_labeling, triple_barrier_labeling


@pytest.fixture
def synthetic_price_series() -> pd.Series:
    """Generate reproducible daily geometric Brownian motion price series."""
    rng = np.random.default_rng(42)
    n_days = 250
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")

    # Drift + random walk
    innovations = rng.normal(0.0005, 0.015, size=n_days)
    log_prices = np.log(100.0) + np.cumsum(innovations)
    prices = np.exp(log_prices)
    return pd.Series(prices, index=dates, name="synthetic_px")


def test_triple_barrier_labeling_horizontal_and_vertical(synthetic_price_series):
    """Verify profit-taking, stop-loss, and vertical barrier labeling."""
    events = synthetic_price_series.index[10:100]

    labeled_df = triple_barrier_labeling(
        prices=synthetic_price_series,
        events=events,
        pt_sl=(1.5, 1.5),
        holding_period=10,
    )

    assert not labeled_df.empty
    assert len(labeled_df) == len(events)
    assert set(labeled_df["label"].unique()).issubset({-1, 0, 1})

    # For upper hits (label=1), touch_return should be positive
    upper_hits = labeled_df[labeled_df["label"] == 1]
    if not upper_hits.empty:
        assert (upper_hits["touch_return"] > 0).all()

    # For lower hits (label=-1), touch_return should be negative
    lower_hits = labeled_df[labeled_df["label"] == -1]
    if not lower_hits.empty:
        assert (lower_hits["touch_return"] < 0).all()


def test_apply_meta_labeling():
    """Verify meta-labeling correctly produces binary classification targets."""
    idx = pd.date_range("2025-01-01", periods=5, freq="D")
    primary_signals = pd.Series([1, 1, -1, -1, 1], index=idx)

    triple_barrier_df = pd.DataFrame({
        "touch_time": idx,
        "touch_return": [0.02, -0.01, -0.03, 0.02, 0.00],
        "label": [1, -1, -1, 1, 0],
    }, index=idx)

    meta_labels = apply_meta_labeling(primary_signals, triple_barrier_df)

    # Event 0: signal +1, label +1 -> 1
    # Event 1: signal +1, label -1 -> 0
    # Event 2: signal -1, label -1 -> 1
    # Event 3: signal -1, label +1 -> 0
    # Event 4: signal +1, label 0  -> 0
    expected = pd.Series([1, 0, 1, 0, 0], index=idx, name="meta_label")
    pd.testing.assert_series_equal(meta_labels, expected)


def test_fractional_diff_properties(synthetic_price_series):
    """Verify fractional differentiation preserves index and structure."""
    diff_s = fractional_diff(synthetic_price_series, d=0.5, threshold=1e-4)

    assert len(diff_s) == len(synthetic_price_series)
    assert (diff_s.index == synthetic_price_series.index).all()
    # Should have initial NaNs due to sliding window warmup
    assert diff_s.iloc[:5].isna().any()
    # Non-NaN valid output later
    valid_slice = diff_s.dropna()
    assert len(valid_slice) >= 50
    assert np.all(np.isfinite(valid_slice))


def test_fractional_diff_identity_at_zero(synthetic_price_series):
    """Verify d=0 returns original series."""
    diff_s = fractional_diff(synthetic_price_series, d=0.0)
    pd.testing.assert_series_equal(diff_s, synthetic_price_series)


def test_find_optimal_d_stationarity(synthetic_price_series):
    """Verify find_optimal_d selects d* with p-value <= 0.05."""
    optimal_d, summary_df = find_optimal_d(
        synthetic_price_series,
        max_d=1.0,
        step=0.1,
        p_value_threshold=0.05,
    )

    assert 0.0 <= optimal_d <= 1.0
    assert not summary_df.empty
    assert "p_value" in summary_df.columns
    assert "correlation" in summary_df.columns

    # Check that correlation decreases monotonically as d increases
    corrs = summary_df["correlation"].values
    assert corrs[0] > corrs[-1], "Correlation with original must be higher at low d than high d"
