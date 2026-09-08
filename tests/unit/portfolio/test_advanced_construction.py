"""Tests for advanced institutional portfolio construction algorithms."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.portfolio.construction import (
    PortfolioConstraints,
    black_litterman,
    hierarchical_risk_parity,
    maximum_diversification,
    mean_cvar_portfolio,
    nearest_correlation_matrix,
    shrinkage_covariance,
)


@pytest.fixture
def synthetic_market_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate reproducible multi-asset returns and covariance matrix."""
    rng = np.random.default_rng(42)
    n_days = 252
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]

    # Generate correlated normal returns
    mean_returns = np.array([0.0008, 0.0007, 0.0006, 0.0005, 0.0003])
    vols = np.array([0.015, 0.014, 0.016, 0.018, 0.012])

    corr = np.array([
        [1.00, 0.70, 0.65, 0.60, 0.30],
        [0.70, 1.00, 0.72, 0.62, 0.32],
        [0.65, 0.72, 1.00, 0.68, 0.28],
        [0.60, 0.62, 0.68, 1.00, 0.25],
        [0.30, 0.32, 0.28, 0.25, 1.00],
    ])

    cov = np.diag(vols) @ corr @ np.diag(vols)
    raw_returns = rng.multivariate_normal(mean_returns, cov, size=n_days)
    returns_df = pd.DataFrame(raw_returns, columns=symbols)
    cov_df = pd.DataFrame(cov, index=symbols, columns=symbols)

    return returns_df, cov_df


def test_nearest_correlation_matrix():
    """Verify Higham (1988) nearest correlation matrix projection restores PSD."""
    # Create non-positive definite symmetric matrix with unit diagonal
    non_psd = np.array([
        [1.0, 0.9, 0.9],
        [0.9, 1.0, -0.9],
        [0.9, -0.9, 1.0],
    ])

    eigvals_orig = np.linalg.eigvalsh(non_psd)
    assert np.min(eigvals_orig) < 0.0, "Original matrix must have negative eigenvalues"

    psd_corr = nearest_correlation_matrix(non_psd)
    eigvals_psd = np.linalg.eigvalsh(psd_corr)

    assert np.all(eigvals_psd >= -1e-7), "Projected matrix must be positive semi-definite"
    assert np.allclose(np.diag(psd_corr), 1.0, atol=1e-5), "Diagonals must be 1.0"
    assert np.allclose(psd_corr, psd_corr.T, atol=1e-7), "Matrix must remain symmetric"


def test_shrinkage_covariance(synthetic_market_data):
    """Verify Ledoit-Wolf shrinkage produces positive definite covariance."""
    returns_df, _ = synthetic_market_data
    shrunk_cov = shrinkage_covariance(returns_df)

    assert shrunk_cov.shape == (5, 5)
    assert np.allclose(shrunk_cov.values, shrunk_cov.values.T)
    eigvals = np.linalg.eigvalsh(shrunk_cov.values)
    assert np.all(eigvals > 0), "Shrunk covariance must be strictly positive definite"


def test_hierarchical_risk_parity_properties(synthetic_market_data):
    """Verify HRP produces valid risk parity weights obeying constraints."""
    _, cov_df = synthetic_market_data
    constraints = PortfolioConstraints(max_position=0.35, long_only=True)

    weights = hierarchical_risk_parity(cov_df, constraints)

    assert len(weights) == 5
    assert np.isclose(weights.sum(), 1.0, atol=1e-4)
    assert (weights >= -1e-6).all(), "Weights must be non-negative"
    assert (weights <= 0.35 + 1e-4).all(), "Weights must respect max_position constraint"


def test_hierarchical_risk_parity_single_asset():
    """Verify HRP handles single asset case gracefully."""
    cov = pd.DataFrame([[0.04]], index=["SPY"], columns=["SPY"])
    w = hierarchical_risk_parity(cov)
    assert len(w) == 1
    assert np.isclose(w["SPY"], 1.0)


def test_black_litterman_views_shift_allocation(synthetic_market_data):
    """Verify that bullish views increase allocation and bearish views decrease it."""
    _, cov_df = synthetic_market_data
    symbols = list(cov_df.index)
    market_w = pd.Series(1.0 / len(symbols), index=symbols)

    # View 1: AAPL will outperform MSFT by 5% annualized (P = [1, -1, 0, 0, 0], Q = [0.05])
    p_mat = np.array([[1.0, -1.0, 0.0, 0.0, 0.0]])
    q_vec = np.array([0.05])

    constraints = PortfolioConstraints(max_position=0.80, long_only=True)
    bl_weights = black_litterman(
        cov_matrix=cov_df,
        market_weights=market_w,
        views_P=p_mat,
        views_Q=q_vec,
        tau=0.05,
        risk_aversion=2.5,
        constraints=constraints,
    )

    assert np.isclose(bl_weights.sum(), 1.0, atol=1e-4)
    assert (bl_weights >= -1e-6).all()
    # AAPL should receive higher weight than MSFT due to bullish relative view
    assert bl_weights["AAPL"] > bl_weights["MSFT"]


def test_mean_cvar_portfolio_optimization(synthetic_market_data):
    """Verify Rockafellar & Uryasev Mean-CVaR linear program produces bounded simplex weights."""
    returns_df, _ = synthetic_market_data
    constraints = PortfolioConstraints(max_position=0.40, long_only=True)

    weights = mean_cvar_portfolio(
        returns=returns_df,
        alpha=0.95,
        target_return=None,
        constraints=constraints,
    )

    assert len(weights) == 5
    assert np.isclose(weights.sum(), 1.0, atol=1e-3)
    assert (weights >= -1e-6).all()
    assert (weights <= 0.40 + 1e-3).all()


def test_maximum_diversification_portfolio(synthetic_market_data):
    """Verify Maximum Diversification portfolio maximizes Diversification Ratio."""
    _, cov_df = synthetic_market_data
    constraints = PortfolioConstraints(max_position=0.50, long_only=True)

    weights = maximum_diversification(cov_df, constraints)

    assert len(weights) == 5
    assert np.isclose(weights.sum(), 1.0, atol=1e-4)
    assert (weights >= -1e-6).all()

    # Compare Diversification Ratio against equal weights
    cov_arr = cov_df.to_numpy()
    stds = np.sqrt(np.diag(cov_arr))

    w_mdp = weights.to_numpy()
    dr_mdp = (w_mdp @ stds) / np.sqrt(w_mdp @ cov_arr @ w_mdp)

    w_eq = np.ones(5) / 5.0
    dr_eq = (w_eq @ stds) / np.sqrt(w_eq @ cov_arr @ w_eq)

    assert dr_mdp >= dr_eq - 1e-4, "MDP diversification ratio must be >= equal-weight DR"
