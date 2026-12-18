"""Analytics utilities for performance, tail-risk, and attribution calculations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as stats

from quant.analytics.significance import (
    BootstrapCI,
    DSRResult,
    PSRResult,
    calculate_block_bootstrap_ci,
    calculate_dsr,
    calculate_psr,
    calculate_psr_from_stats,
    compute_deflated_sharpe,
    expected_max_sharpe,
)


def calculate_returns(prices: pd.Series) -> pd.Series:
    """Calculate simple returns from prices."""
    return prices.pct_change().dropna()


def calculate_log_returns(prices: pd.Series) -> pd.Series:
    """Calculate log returns from prices."""
    return np.log(prices / prices.shift(1)).dropna()


def calculate_drawdown(equity: pd.Series) -> pd.Series:
    """Calculate drawdown series from equity curve."""
    clean = equity.dropna()
    if clean.empty:
        return pd.Series(dtype=float)
    peak = clean.expanding().max()
    safe_peak = peak.where(peak > 0, np.nan)
    dd = (clean - peak) / safe_peak
    return dd.fillna(-1.0)


def calculate_max_drawdown(equity: pd.Series) -> float:
    """Calculate maximum drawdown."""
    dd = calculate_drawdown(equity)
    if dd.empty:
        return 0.0
    return float(abs(dd.min()))


def calculate_sharpe(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate Sharpe ratio (annualized)."""
    clean = returns.dropna()
    if len(clean) < 2 or clean.std() == 0:
        return 0.0
    excess = clean.mean() * periods_per_year - risk_free
    return float(excess / (clean.std() * np.sqrt(periods_per_year)))


def calculate_sortino(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate Sortino ratio (annualized)."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    rf_daily = risk_free / float(periods_per_year)
    excess = clean.mean() * float(periods_per_year) - risk_free
    downside = np.minimum(clean - rf_daily, 0.0)
    downside_var = float(np.mean(downside ** 2))
    if downside_var <= 0:
        return float(np.inf) if excess > 0 else 0.0
    downside_std = np.sqrt(downside_var) * np.sqrt(float(periods_per_year))
    return float(excess / downside_std)


def calculate_calmar(returns: pd.Series, max_dd: float, periods_per_year: int = 252) -> float:
    """Calculate Calmar ratio using annualized compound return (CAGR)."""
    clean = returns.dropna()
    if max_dd == 0 or len(clean) == 0:
        return 0.0
    years = len(clean) / float(periods_per_year)
    if years > 0:
        cum_ret = (1.0 + clean).prod()
        cagr = (cum_ret ** (1.0 / years)) - 1.0 if cum_ret > 0 else clean.mean() * periods_per_year
    else:
        cagr = clean.mean() * periods_per_year
    return float(cagr / max_dd)


def calculate_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Calculate Value at Risk (historical percentile)."""
    clean = returns.dropna()
    if len(clean) == 0:
        return 0.0
    return float(-np.percentile(clean, (1 - confidence) * 100))


def calculate_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Calculate Conditional VaR (Expected Shortfall)."""
    clean = returns.dropna()
    if len(clean) == 0:
        return 0.0
    var = calculate_var(clean, confidence)
    tail = clean[clean <= -var]
    return float(-tail.mean()) if len(tail) > 0 else var


def calculate_beta(
    returns: pd.Series,
    benchmark: pd.Series,
) -> float:
    """Calculate beta vs benchmark."""
    if len(returns) < 2 or len(benchmark) < 2:
        return 1.0

    aligned = pd.concat([returns, benchmark], axis=1, join='inner').dropna()
    if len(aligned) < 2:
        return 1.0

    r_port = aligned.iloc[:, 0]
    r_bench = aligned.iloc[:, 1]

    if r_bench.var() == 0:
        return 1.0

    return float(r_port.cov(r_bench) / r_bench.var())


def calculate_correlation(
    returns: pd.Series,
    benchmark: pd.Series,
) -> float:
    """Calculate correlation vs benchmark."""
    if len(returns) < 2 or len(benchmark) < 2:
        return 0.0

    aligned = pd.concat([returns, benchmark], axis=1, join='inner').dropna()
    if len(aligned) < 2:
        return 0.0

    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))


def calculate_omega(returns: pd.Series, threshold: float = 0.0) -> float:
    """Calculate Omega ratio (gain-to-loss probability ratio relative to threshold)."""
    clean_rets = returns.dropna()
    if len(clean_rets) == 0:
        return 0.0

    diff = clean_rets - threshold
    gains = diff[diff > 0].sum()
    losses = -diff[diff < 0].sum()

    if losses == 0:
        return float("inf") if gains > 0 else 1.0
    return float(gains / losses)


def calculate_tail_ratio(returns: pd.Series, percentile: float = 95.0) -> float:
    """Calculate Tail ratio (ratio between right tail 95th and absolute left tail 5th percentile)."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 5:
        return 1.0

    right_tail = float(np.percentile(clean_rets, percentile))
    left_tail = float(np.percentile(clean_rets, 100.0 - percentile))

    if abs(left_tail) <= 1e-12:
        return float("inf") if right_tail > 0 else 1.0
    return float(abs(right_tail / left_tail))


def calculate_gain_to_pain(returns: pd.Series) -> float:
    """Calculate Jack Schwager's Gain-to-Pain ratio (sum of returns / absolute sum of negative returns)."""
    clean_rets = returns.dropna()
    if len(clean_rets) == 0:
        return 0.0

    total_gain = float(clean_rets.sum())
    neg_returns = clean_rets[clean_rets < 0]
    total_pain = float(abs(neg_returns.sum()))

    if total_pain <= 1e-12:
        return float("inf") if total_gain > 0 else 0.0
    return float(total_gain / total_pain)


def calculate_information_ratio(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Calculate Information Ratio (annualized active return over tracking error)."""
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return 0.0

    active_rets = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    tracking_error = float(active_rets.std() * np.sqrt(252))
    if tracking_error <= 1e-12:
        return 0.0

    annualized_active_return = float(active_rets.mean() * 252)
    return float(annualized_active_return / tracking_error)


def calculate_treynor_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
) -> float:
    """Calculate Treynor ratio (excess return per unit of systematic benchmark beta)."""
    beta = calculate_beta(returns, benchmark_returns)
    if abs(beta) <= 1e-6:
        return 0.0

    ann_return = float(returns.mean() * 252)
    excess_return = ann_return - risk_free_rate
    return float(excess_return / beta)


def calculate_cornish_fisher_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Calculate Cornish-Fisher parametric VaR adjusted for empirical skewness and excess kurtosis."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 4:
        return calculate_var(clean_rets, confidence)

    mu = float(clean_rets.mean())
    sigma = float(clean_rets.std())
    if sigma <= 1e-12:
        return 0.0

    s = float(stats.skew(clean_rets, bias=False))
    k = float(stats.kurtosis(clean_rets, bias=False))  # Fisher excess kurtosis

    z = float(stats.norm.ppf(1.0 - confidence))

    # Cornish-Fisher quantile expansion
    z_cf = (
        z
        + (s / 6.0) * (z ** 2 - 1.0)
        + (k / 24.0) * (z ** 3 - 3.0 * z)
        - ((s ** 2) / 36.0) * (2.0 * z ** 3 - 5.0 * z)
    )

    var_cf = -(mu + z_cf * sigma)
    return float(max(0.0, var_cf))


def calculate_cornish_fisher_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Calculate Cornish-Fisher Conditional VaR via average over tail quantile grid."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 4:
        return calculate_cvar(clean_rets, confidence)
    var_cf = calculate_cornish_fisher_var(clean_rets, confidence)
    tail = clean_rets[clean_rets <= -var_cf]
    if len(tail) > 0:
        return float(max(var_cf, -tail.mean()))
    # Analytical Gaussian/CF tail ES approximation when no sample breaches var_cf
    alpha = 1.0 - confidence
    qs = np.linspace(0.9999 - alpha, 0.9999, 25)
    grid_vars = [calculate_cornish_fisher_var(clean_rets, float(q)) for q in qs]
    return float(max(var_cf, float(np.mean(grid_vars))))


def calculate_monte_carlo_var(
    returns: pd.Series,
    confidence: float = 0.95,
    n_simulations: int = 10000,
) -> tuple[float, float]:
    """Calculate Monte Carlo simulated Value at Risk and Expected Shortfall via parametric bootstrap."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 5:
        v = calculate_var(clean_rets, confidence)
        return v, v

    mu = float(clean_rets.mean())
    sigma = float(clean_rets.std())
    rng = np.random.default_rng(42)

    simulated = rng.normal(mu, sigma, size=n_simulations)
    cutoff = float(np.percentile(simulated, (1.0 - confidence) * 100.0))
    var_mc = max(0.0, -cutoff)

    tail = simulated[simulated <= cutoff]
    cvar_mc = float(-np.mean(tail)) if len(tail) > 0 else var_mc

    return var_mc, cvar_mc


@dataclass
class BrinsonAttributionResult:
    """Brinson-Fachler multi-asset performance attribution results."""
    allocation_effect: pd.Series
    selection_effect: pd.Series
    interaction_effect: pd.Series
    total_allocation: float
    total_selection: float
    total_interaction: float
    total_active_return: float
    summary_table: pd.DataFrame


def calculate_brinson_attribution(
    portfolio_weights: pd.Series,
    benchmark_weights: pd.Series,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    sector_map: dict[str, str] | None = None,
) -> BrinsonAttributionResult:
    """Calculate Brinson-Fachler multi-asset performance attribution.

    Decomposes active return into:
    - Allocation Effect: (w_p - w_b) * (R_b,i - R_b)
    - Selection Effect: w_b * (R_p,i - R_b,i)
    - Interaction Effect: (w_p - w_b) * (R_p,i - R_b,i)
    """
    all_symbols = sorted(
        set(portfolio_weights.index)
        | set(benchmark_weights.index)
        | set(portfolio_returns.index)
        | set(benchmark_returns.index)
    )

    w_p = portfolio_weights.reindex(all_symbols).fillna(0.0)
    w_b = benchmark_weights.reindex(all_symbols).fillna(0.0)
    r_p = portfolio_returns.reindex(all_symbols).fillna(0.0)
    r_b = benchmark_returns.reindex(all_symbols).fillna(0.0)

    if sector_map:
        # Aggregate by sector
        sectors = sorted({sector_map.get(s, "Unclassified") for s in all_symbols})
        w_p_sec = pd.Series(0.0, index=sectors)
        w_b_sec = pd.Series(0.0, index=sectors)
        r_p_sec = pd.Series(0.0, index=sectors)
        r_b_sec = pd.Series(0.0, index=sectors)

        for s in all_symbols:
            sec = sector_map.get(s, "Unclassified")
            w_p_sec[sec] += w_p[s]
            w_b_sec[sec] += w_b[s]

        for sec in sectors:
            p_mask = [s for s in all_symbols if sector_map.get(s, "Unclassified") == sec]
            if w_p_sec[sec] > 0:
                r_p_sec[sec] = float((w_p[p_mask] * r_p[p_mask]).sum() / w_p_sec[sec])
            if w_b_sec[sec] > 0:
                r_b_sec[sec] = float((w_b[p_mask] * r_b[p_mask]).sum() / w_b_sec[sec])

        buckets = sectors
        w_p = w_p_sec
        w_b = w_b_sec
        r_p = r_p_sec
        r_b = r_b_sec
    else:
        buckets = all_symbols

    total_r_b = float((w_b * r_b).sum())
    total_r_p = float((w_p * r_p).sum())

    # Brinson-Fachler decomposition formulas
    alloc = (w_p - w_b) * (r_b - total_r_b)
    select = w_b * (r_p - r_b)
    inter = (w_p - w_b) * (r_p - r_b)

    tot_alloc = float(alloc.sum())
    tot_select = float(select.sum())
    tot_inter = float(inter.sum())
    tot_active = total_r_p - total_r_b

    summary = pd.DataFrame({
        "Portfolio_Weight": w_p,
        "Benchmark_Weight": w_b,
        "Portfolio_Return": r_p,
        "Benchmark_Return": r_b,
        "Allocation": alloc,
        "Selection": select,
        "Interaction": inter,
        "Total_Contribution": alloc + select + inter,
    }, index=buckets)

    return BrinsonAttributionResult(
        allocation_effect=alloc,
        selection_effect=select,
        interaction_effect=inter,
        total_allocation=tot_alloc,
        total_selection=tot_select,
        total_interaction=tot_inter,
        total_active_return=tot_active,
        summary_table=summary,
    )


__all__ = [
    "calculate_returns",
    "calculate_log_returns",
    "calculate_drawdown",
    "calculate_max_drawdown",
    "calculate_sharpe",
    "calculate_sortino",
    "calculate_calmar",
    "calculate_var",
    "calculate_cvar",
    "calculate_beta",
    "calculate_correlation",
    "calculate_omega",
    "calculate_tail_ratio",
    "calculate_gain_to_pain",
    "calculate_information_ratio",
    "calculate_treynor_ratio",
    "calculate_cornish_fisher_var",
    "calculate_cornish_fisher_cvar",
    "calculate_monte_carlo_var",
    "BrinsonAttributionResult",
    "calculate_brinson_attribution",
    "calculate_psr",
    "calculate_psr_from_stats",
    "calculate_dsr",
    "compute_deflated_sharpe",
    "expected_max_sharpe",
    "calculate_block_bootstrap_ci",
    "PSRResult",
    "DSRResult",
    "BootstrapCI",
]
