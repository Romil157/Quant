"""Tests for alpha signal combinator, ranking, and Information Coefficient (IC) tracking."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.strategies.combinator import (
    calculate_ic,
    calculate_ic_summary,
    combine_signals,
    cross_sectional_zscore,
)


@pytest.fixture
def multi_asset_signals_and_returns() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate multi-asset signals and forward returns with known predictive power."""
    rng = np.random.default_rng(42)
    n_days = 50
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
    dates = pd.date_range("2026-01-01", periods=n_days, freq="B")

    # True latent alpha + noise
    latent_alpha = rng.normal(0, 1, size=(n_days, len(symbols)))

    # Signal 1 (momentum): high positive correlation with forward returns
    s1 = latent_alpha + rng.normal(0, 0.5, size=(n_days, len(symbols)))
    # Signal 2 (value): moderate positive correlation
    s2 = latent_alpha + rng.normal(0, 0.8, size=(n_days, len(symbols)))

    # Forward returns generated from latent alpha
    forward_rets = 0.02 * latent_alpha + rng.normal(0, 0.01, size=(n_days, len(symbols)))

    df_s1 = pd.DataFrame(s1, index=dates, columns=symbols)
    df_s2 = pd.DataFrame(s2, index=dates, columns=symbols)
    df_rets = pd.DataFrame(forward_rets, index=dates, columns=symbols)

    return df_s1, df_s2, df_rets


def test_cross_sectional_zscore(multi_asset_signals_and_returns):
    """Verify cross-sectional z-score standardization and winsorization."""
    df_s1, _, _ = multi_asset_signals_and_returns
    z = cross_sectional_zscore(df_s1, winsorize_std=2.5)

    # Cross-sectional mean per timestamp should be ~0
    row_means = z.mean(axis=1)
    assert np.allclose(row_means, 0.0, atol=1e-5)

    # Values must be bounded by winsorization threshold
    assert (z.values >= -2.5 - 1e-6).all()
    assert (z.values <= 2.5 + 1e-6).all()


def test_combine_signals_dollar_neutral(multi_asset_signals_and_returns):
    """Verify dollar-neutral signal combination and leverage normalization."""
    df_s1, df_s2, _ = multi_asset_signals_and_returns
    combined = combine_signals(
        {"momentum": df_s1, "value": df_s2},
        weights={"momentum": 0.6, "value": 0.4},
        dollar_neutral=True,
    )

    assert not combined.empty
    # Dollar neutrality: sum of weights equals 0.0
    row_sums = combined.sum(axis=1)
    assert np.allclose(row_sums, 0.0, atol=1e-5)

    # Gross leverage normalized to 1.0
    gross_exposure = combined.abs().sum(axis=1)
    assert np.allclose(gross_exposure, 1.0, atol=1e-5)


def test_calculate_ic_and_summary(multi_asset_signals_and_returns):
    """Verify Information Coefficient (IC) time series and summary metrics."""
    df_s1, _, df_rets = multi_asset_signals_and_returns

    ic_series = calculate_ic(df_s1, df_rets, method="spearman")
    assert not ic_series.empty
    assert len(ic_series) == len(df_s1)

    summary = calculate_ic_summary(df_s1, df_rets, method="spearman")
    assert "mean_ic" in summary
    assert "ic_ir" in summary
    assert "t_stat" in summary

    # Because signals were generated with true predictive power, mean IC must be positive
    assert summary["mean_ic"] > 0.0
    assert summary["t_stat"] > 0.0
    assert summary["pct_positive"] > 50.0
