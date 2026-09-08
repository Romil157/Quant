"""Alpha signal combinator and Information Coefficient (IC) tracking engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats as stats


def cross_sectional_zscore(
    signals: pd.DataFrame,
    winsorize_std: float = 3.0,
) -> pd.DataFrame:
    """Standardize signals cross-sectionally (per timestamp) to zero mean and unit variance.

    Applies symmetric winsorization at +/- winsorize_std to cap extreme outlier influence.

    Args:
        signals: DataFrame of signals (index: timestamp, columns: symbols).
        winsorize_std: Standard deviation clipping threshold.

    Returns:
        DataFrame of standardized, winsorized signals.
    """
    if signals.empty:
        return signals.copy()

    # Compute row-wise (cross-sectional) mean and std
    row_means = signals.mean(axis=1)
    row_stds = signals.std(axis=1).replace(0.0, np.nan)

    zscores = signals.sub(row_means, axis=0).div(row_stds, axis=0).fillna(0.0)

    if winsorize_std > 0:
        zscores = zscores.clip(-winsorize_std, winsorize_std)

    return zscores


def combine_signals(
    signal_dict: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
    dollar_neutral: bool = True,
    winsorize_std: float = 3.0,
) -> pd.DataFrame:
    """Combine multiple alpha signals with weighting and cross-sectional normalization.

    Args:
        signal_dict: Dictionary mapping signal names to signal DataFrames.
        weights: Dictionary mapping signal names to alpha weights (defaults to equal weight).
        dollar_neutral: If True, demits portfolio to sum(w) = 0 and gross exposure = 1.0.
        winsorize_std: Standard deviation clipping threshold for component signals.

    Returns:
        DataFrame of combined target portfolio weights.
    """
    if not signal_dict:
        return pd.DataFrame()

    names = list(signal_dict.keys())
    if weights is None:
        raw_weights = {name: 1.0 / len(names) for name in names}
    else:
        tot = sum(weights.values())
        raw_weights = {k: v / tot for k, v in weights.items()} if tot > 0 else {k: 1.0 / len(names) for k in names}

    # Standardize individual signals first
    std_signals = {
        name: cross_sectional_zscore(signal_dict[name], winsorize_std=winsorize_std)
        for name in names
    }

    # Weighted combination
    combined: pd.DataFrame | None = None
    for name, df in std_signals.items():
        w = raw_weights.get(name, 0.0)
        weighted_df = df * w
        if combined is None:
            combined = weighted_df.copy()
        else:
            combined = combined.add(weighted_df, fill_value=0.0)

    if combined is None:
        return pd.DataFrame()

    if dollar_neutral:
        # Cross-sectional de-meaning (dollar neutrality: sum w_i = 0)
        row_mean = combined.mean(axis=1)
        demeaned = combined.sub(row_mean, axis=0)

        # Leverage normalization: sum |w_i| = 1.0
        row_gross = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
        normalized = demeaned.div(row_gross, axis=0).fillna(0.0)
        return normalized

    return combined


def calculate_ic(
    signals: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = "spearman",
) -> pd.Series:
    """Calculate cross-sectional Information Coefficient (IC) time series.

    Args:
        signals: DataFrame of alpha scores (index: timestamps, columns: symbols).
        forward_returns: DataFrame of forward asset returns matching signals.
        method: Correlation method: 'spearman' (rank IC) or 'pearson' (linear IC).

    Returns:
        Series of cross-sectional correlation coefficients per timestamp.
    """
    aligned_signals, aligned_returns = signals.align(forward_returns, join="inner")
    if aligned_signals.empty:
        return pd.Series(dtype=float)

    ic_records: dict[object, float] = {}

    for t in aligned_signals.index:
        s_row = aligned_signals.loc[t].dropna()
        r_row = aligned_returns.loc[t].dropna()
        common = s_row.index.intersection(r_row.index)

        if len(common) < 3:
            continue

        s_vals = s_row.loc[common].to_numpy(dtype=float)
        r_vals = r_row.loc[common].to_numpy(dtype=float)

        if np.all(s_vals == s_vals[0]) or np.all(r_vals == r_vals[0]):
            continue

        if method == "spearman":
            corr, _ = stats.spearmanr(s_vals, r_vals)
        else:
            corr, _ = stats.pearsonr(s_vals, r_vals)

        if not np.isnan(corr):
            ic_records[t] = float(corr)

    return pd.Series(ic_records, dtype=float)


def calculate_ic_summary(
    signals: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = "spearman",
) -> dict[str, float]:
    """Calculate comprehensive Information Coefficient summary statistics."""
    ic_series = calculate_ic(signals, forward_returns, method=method).dropna()
    n = len(ic_series)
    if n == 0:
        return {
            "mean_ic": 0.0,
            "std_ic": 0.0,
            "ic_ir": 0.0,
            "t_stat": 0.0,
            "pct_positive": 0.0,
            "observations": 0,
        }

    mean_ic = float(ic_series.mean())
    std_ic = float(ic_series.std(ddof=1)) if n > 1 else 0.0
    ic_ir = float(mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    t_stat = float(ic_ir * np.sqrt(n))
    pct_pos = float((ic_series > 0).mean() * 100.0)

    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "ic_ir": ic_ir,
        "t_stat": t_stat,
        "pct_positive": pct_pos,
        "observations": n,
    }


__all__ = [
    "cross_sectional_zscore",
    "combine_signals",
    "calculate_ic",
    "calculate_ic_summary",
]
