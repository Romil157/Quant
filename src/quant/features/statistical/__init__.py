"""Statistical features for quant research."""
from __future__ import annotations

import numpy as np
import pandas as pd


def z_score(series: pd.Series, window: int = 20) -> pd.Series:
    """Rolling z-score: (value - rolling_mean) / rolling_std."""
    rolling_mean = series.rolling(window=window, min_periods=window).mean()
    rolling_std = series.rolling(window=window, min_periods=window).std()
    return (series - rolling_mean) / rolling_std


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean."""
    return series.rolling(window=window, min_periods=window).mean()


def rolling_std(series: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation."""
    return series.rolling(window=window, min_periods=window).std()


def rolling_skew(series: pd.Series, window: int) -> pd.Series:
    """Rolling skewness."""
    return series.rolling(window=window, min_periods=window).skew()


def rolling_kurt(series: pd.Series, window: int) -> pd.Series:
    """Rolling kurtosis."""
    return series.rolling(window=window, min_periods=window).kurt()


def rolling_corr(
    series1: pd.Series,
    series2: pd.Series,
    window: int,
) -> pd.Series:
    """Rolling correlation between two series."""
    return series1.rolling(window=window, min_periods=window).corr(series2)


def rolling_cov(
    series1: pd.Series,
    series2: pd.Series,
    window: int,
) -> pd.Series:
    """Rolling covariance between two series."""
    return series1.rolling(window=window, min_periods=window).cov(series2)


def rolling_beta(
    series_y: pd.Series,
    series_x: pd.Series,
    window: int,
) -> pd.Series:
    """Rolling beta (OLS slope) of y on x."""
    cov = rolling_cov(series_y, series_x, window)
    var_x = rolling_std(series_x, window) ** 2
    return cov / var_x


def rolling_quantile(series: pd.Series, window: int, q: float) -> pd.Series:
    """Rolling quantile."""
    return series.rolling(window=window, min_periods=window).quantile(q)


def percent_rank(series: pd.Series, window: int) -> pd.Series:
    """Percent rank of current value within rolling window."""
    return series.rolling(window=window, min_periods=window).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )


def ewma(series: pd.Series, span: int) -> pd.Series:
    """Exponentially Weighted Moving Average."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def ewm_std(series: pd.Series, span: int) -> pd.Series:
    """Exponentially Weighted Moving Standard Deviation."""
    return series.ewm(span=span, adjust=False, min_periods=span).std()


def hurst_exponent(series: pd.Series | np.ndarray) -> float:
    """Calculate Hurst exponent for mean reversion detection."""
    # Convert to pandas Series if numpy array
    if isinstance(series, np.ndarray):
        series = pd.Series(series)

    if len(series) < 10:
        return np.nan

    # Convert to returns if not already
    returns = series.pct_change().dropna()
    if len(returns) < 10:
        return np.nan

    # Calculate R/S statistic
    lags = range(2, min(20, len(returns) // 2))
    tau = []
    for lag in lags:
        # Difference series
        diff = returns.diff(lag).dropna()
        if len(diff) < 10:
            continue
        rescaled_range = (diff.max() - diff.min()) / diff.std() if diff.std() > 0 else 0
        tau.append(rescaled_range)

    if len(tau) < 2:
        return np.nan

    # Fit log(R/S) = log(c) + H * log(lag)
    log_lags = np.log(list(lags)[:len(tau)])
    log_tau = np.log(tau)

    if len(log_lags) != len(log_tau):
        return np.nan

    H = np.polyfit(log_lags, log_tau, 1)[0]
    return float(np.clip(H, 0, 1))


def half_life(series: pd.Series | np.ndarray) -> float:
    """Calculate half-life of mean reversion using Ornstein-Uhlenbeck process.

    Regresses dy_t = alpha + lambda * y_{t-1} + eps.
    Half-life = -ln(2) / lambda if lambda < 0 else inf.
    """
    if isinstance(series, np.ndarray):
        series = pd.Series(series)

    if len(series) < 10:
        return np.nan

    y = np.log(series) if (series > 0).all() else series.astype(float)

    y_lag = y.shift(1)
    delta_y = y - y_lag

    valid = pd.DataFrame({"delta_y": delta_y, "y_lag": y_lag}).dropna()
    if len(valid) < 10:
        return np.nan

    X = np.column_stack([np.ones(len(valid)), valid["y_lag"].values])
    beta = np.linalg.lstsq(X, valid["delta_y"].values, rcond=None)[0]

    lam = beta[1]
    if lam >= 0:
        return np.inf

    return float(-np.log(2) / lam)


def cointegration(
    series1: pd.Series,
    series2: pd.Series,
    window: int = 100,
) -> pd.Series:
    """Rolling cointegration test (Engle-Granger)."""
    import warnings
    warnings.filterwarnings('ignore')

    try:
        from statsmodels.tsa.stattools import coint
    except ImportError:
        return pd.Series(np.nan, index=series1.index)

    results = []
    for i in range(window, len(series1)):
        s1 = series1.iloc[i-window:i]
        s2 = series2.iloc[i-window:i]

        try:
            _, pvalue, _ = coint(s1, s2)
            results.append(pvalue)
        except Exception:
            results.append(np.nan)

    return pd.Series(results, index=series1.index[window:])


# Alias for backward compatibility
rolling_correlation = rolling_corr
