"""Tests for institutional performance, tail-risk, and Brinson attribution metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.analytics import (
    calculate_brinson_attribution,
    calculate_cornish_fisher_cvar,
    calculate_cornish_fisher_var,
    calculate_gain_to_pain,
    calculate_information_ratio,
    calculate_monte_carlo_var,
    calculate_omega,
    calculate_tail_ratio,
    calculate_treynor_ratio,
)


@pytest.fixture
def return_series_pair() -> tuple[pd.Series, pd.Series]:
    """Generate correlated portfolio and benchmark returns."""
    rng = np.random.default_rng(101)
    n = 252
    dates = pd.date_range("2025-01-01", periods=n, freq="B")

    r_bench = pd.Series(rng.normal(0.0004, 0.012, size=n), index=dates)
    r_port = 1.15 * r_bench + rng.normal(0.0002, 0.006, size=n)
    return r_port, r_bench


def test_omega_ratio():
    """Verify Omega ratio calculations for positive, zero, and infinite cases."""
    returns = pd.Series([0.02, 0.01, -0.01, -0.005, 0.015])
    omega = calculate_omega(returns, threshold=0.0)

    # Gains: 0.02 + 0.01 + 0.015 = 0.045
    # Losses: 0.01 + 0.005 = 0.015
    # Omega: 0.045 / 0.015 = 3.0
    assert np.isclose(omega, 3.0, atol=1e-4)

    # Only gains
    all_gains = pd.Series([0.01, 0.02, 0.03])
    assert np.isinf(calculate_omega(all_gains, threshold=0.0))


def test_tail_ratio(return_series_pair):
    """Verify Tail ratio calculation."""
    r_port, _ = return_series_pair
    tail_ratio = calculate_tail_ratio(r_port, percentile=95.0)

    assert tail_ratio > 0.0
    assert np.isfinite(tail_ratio)


def test_gain_to_pain_ratio():
    """Verify Schwager's Gain-to-Pain ratio."""
    returns = pd.Series([0.05, 0.03, -0.02, -0.02])
    # Sum of all = 0.04
    # Absolute sum of neg = 0.04
    # G2P = 1.0
    g2p = calculate_gain_to_pain(returns)
    assert np.isclose(g2p, 1.0, atol=1e-4)


def test_information_ratio(return_series_pair):
    """Verify Information ratio calculation."""
    r_port, r_bench = return_series_pair
    ir = calculate_information_ratio(r_port, r_bench)

    assert np.isfinite(ir)
    # Portfolio outperforms benchmark on average
    assert ir > 0.0


def test_treynor_ratio(return_series_pair):
    """Verify Treynor ratio calculation."""
    r_port, r_bench = return_series_pair
    treynor = calculate_treynor_ratio(r_port, r_bench, risk_free_rate=0.02)

    assert np.isfinite(treynor)


def test_cornish_fisher_var_and_cvar(return_series_pair):
    """Verify Cornish-Fisher skew/kurtosis adjustment to VaR and CVaR."""
    r_port, _ = return_series_pair

    var_cf = calculate_cornish_fisher_var(r_port, confidence=0.95)
    cvar_cf = calculate_cornish_fisher_cvar(r_port, confidence=0.95)

    assert var_cf > 0.0
    assert cvar_cf >= var_cf, "CVaR must be >= VaR"


def test_monte_carlo_var(return_series_pair):
    """Verify Monte Carlo simulated VaR and CVaR."""
    r_port, _ = return_series_pair
    var_mc, cvar_mc = calculate_monte_carlo_var(r_port, confidence=0.95, n_simulations=5000)

    assert var_mc > 0.0
    assert cvar_mc >= var_mc


def test_brinson_attribution_identity():
    """Verify Brinson-Fachler attribution identity: Alloc + Select + Inter == Active Return."""
    symbols = ["AAPL", "MSFT", "XOM", "JNJ"]
    w_p = pd.Series([0.40, 0.30, 0.20, 0.10], index=symbols)
    w_b = pd.Series([0.25, 0.25, 0.25, 0.25], index=symbols)
    r_p = pd.Series([0.15, 0.12, -0.05, 0.04], index=symbols)
    r_b = pd.Series([0.14, 0.10, -0.06, 0.05], index=symbols)

    sector_map = {
        "AAPL": "Technology",
        "MSFT": "Technology",
        "XOM": "Energy",
        "JNJ": "Healthcare",
    }

    result = calculate_brinson_attribution(w_p, w_b, r_p, r_b, sector_map=sector_map)

    # Core mathematical identity
    total_components = result.total_allocation + result.total_selection + result.total_interaction
    assert np.isclose(total_components, result.total_active_return, atol=1e-5)
    assert not result.summary_table.empty
    assert len(result.summary_table) == 3  # 3 sectors
