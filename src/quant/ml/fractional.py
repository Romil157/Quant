"""Fractional differentiation for stationarity with memory preservation (AFML standard)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


def _get_fractional_weights(d: float, size: int, threshold: float = 1e-4) -> np.ndarray:
    """Compute binomial expansion weights for fractional differentiation (1 - B)^d."""
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < threshold:
            break
        w.append(w_k)
    return np.array(w[::-1], dtype=float)


def fractional_diff(
    series: pd.Series,
    d: float,
    threshold: float = 1e-4,
) -> pd.Series:
    """Compute fractionally differentiated time series using fixed-width window (FFD).

    Expands (1 - B)^d as an infinite binomial series, truncated when weight drops below threshold.
    Preserves maximum historical memory while achieving statistical stationarity.

    Args:
        series: Original price or financial time series.
        d: Fractional differentiation order, typically d in [0, 1].
        threshold: Weight truncation threshold tau.

    Returns:
        Fractionally differentiated Series aligned with original index (preceded by NaNs).
    """
    clean_series = series.dropna().astype(float)
    n = len(clean_series)
    if n < 5 or abs(d) < 1e-6:
        return clean_series.copy()

    weights = _get_fractional_weights(d, size=n, threshold=threshold)
    k = len(weights)
    if k > n:
        weights = weights[-n:]
        k = n

    values = clean_series.to_numpy()
    diff_values = np.full(n, np.nan)

    # Convolution via sliding window
    for i in range(k - 1, n):
        window = values[i - k + 1 : i + 1]
        diff_values[i] = float(np.dot(weights, window))

    return pd.Series(diff_values, index=clean_series.index, name=f"{clean_series.name or 'series'}_d{d:.2f}")


def find_optimal_d(
    series: pd.Series,
    max_d: float = 1.0,
    step: float = 0.05,
    p_value_threshold: float = 0.05,
    threshold: float = 1e-4,
) -> tuple[float, pd.DataFrame]:
    """Find minimum fractional differentiation order d* achieving stationarity.

    Evaluates grid of d in [0, max_d] via Augmented Dickey-Fuller (ADF) test.
    Selects the minimal d* with p-value <= p_value_threshold to preserve maximum memory.

    Args:
        series: Input non-stationary price series.
        max_d: Maximum differentiation order to evaluate.
        step: Grid search step size.
        p_value_threshold: Maximum ADF test p-value to reject unit root hypothesis (default 0.05).
        threshold: Weight cutoff threshold for fractional differentiation.

    Returns:
        Tuple of (optimal_d, summary_dataframe).
    """
    clean_series = series.dropna().astype(float)
    if len(clean_series) < 20:
        return 1.0, pd.DataFrame()

    results: list[dict[str, float]] = []
    optimal_d = 1.0
    found_stationary = False

    d_values = np.arange(0.0, max_d + 1e-6, step)

    for d_val in d_values:
        d = round(float(d_val), 4)
        if d == 0.0:
            diff_s = clean_series
        else:
            diff_s = fractional_diff(clean_series, d=d, threshold=threshold).dropna()

        if len(diff_s) < 10:
            continue

        try:
            adf_res = adfuller(diff_s.to_numpy(), maxlag=1, autolag=None, result_object=False)
            adf_stat = float(adf_res[0])
            p_val = float(adf_res[1])
        except Exception:
            adf_stat = 0.0
            p_val = 1.0

        # Memory retention measured by correlation with original raw series
        common_idx = clean_series.index.intersection(diff_s.index)
        corr = float(clean_series.loc[common_idx].corr(diff_s.loc[common_idx])) if len(common_idx) > 1 else 0.0

        results.append({
            "d": d,
            "adf_stat": adf_stat,
            "p_value": p_val,
            "correlation": corr,
        })

        if p_val <= p_value_threshold and not found_stationary:
            optimal_d = d
            found_stationary = True

    results_df = pd.DataFrame(results)
    return optimal_d, results_df


__all__ = [
    "fractional_diff",
    "find_optimal_d",
]
