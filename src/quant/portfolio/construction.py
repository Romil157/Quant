"""Portfolio construction and convex optimization algorithms."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy
import scipy.spatial.distance
from scipy.optimize import linprog, minimize
from sklearn.covariance import LedoitWolf

logger = logging.getLogger(__name__)


class ConstructionMethod(Enum):
    EQUAL_WEIGHT = "equal_weight"
    INVERSE_VOLATILITY = "inverse_volatility"
    VOLATILITY_TARGETING = "volatility_targeting"
    RISK_PARITY = "risk_parity"
    MINIMUM_VARIANCE = "minimum_variance"
    MEAN_VARIANCE = "mean_variance"
    MAXIMUM_SHARPE = "maximum_sharpe"
    HIERARCHICAL_RISK_PARITY = "hierarchical_risk_parity"
    BLACK_LITTERMAN = "black_litterman"
    MEAN_CVAR = "mean_cvar"
    MAXIMUM_DIVERSIFICATION = "maximum_diversification"


@dataclass
class PortfolioConstraints:
    """Portfolio construction and convex allocation constraints."""
    max_position: float = 1.0
    max_gross_exposure: float = 1.0
    max_net_exposure: float = 1.0
    max_turnover: float = 1.0
    long_only: bool = True
    target_volatility: float | None = None
    sector_limits: dict[str, float] | None = None
    factor_neutral: list[str] | None = None
    target_return: float | None = None
    confidence_level: float = 0.95
    risk_aversion: float = 1.0
    risk_free_rate: float = 0.0
    risk_budgets: dict[str, float] | None = None
    transaction_cost_penalty: float = 0.0
    initial_weights: pd.Series | None = None


def _validate_constraints(n: int, constraints: PortfolioConstraints) -> None:
    """Validate that constraints are mathematically feasible for n assets."""
    if n <= 0:
        return
    if constraints.long_only and (n * constraints.max_position < 1.0 - 1e-6):
        raise ValueError(
            f"Infeasible portfolio constraints: long-only max_position={constraints.max_position} "
            f"across {n} assets cannot sum to 1.0 (maximum possible sum={n * constraints.max_position:.4f})"
        )


def nearest_correlation_matrix(
    corr: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> np.ndarray:
    """Project a symmetric matrix to the nearest positive semi-definite correlation matrix.

    Implements Dykstra alternating projections (Higham 1988).
    """
    a = np.asarray(corr, dtype=float)
    y = (a + a.T) / 2.0
    delta_s = np.zeros_like(y)

    for _ in range(max_iter):
        r = y - delta_s
        # Projection onto S+ (positive semi-definite cone)
        vals, vecs = np.linalg.eigh(r)
        vals = np.maximum(vals, 1e-8)
        x = vecs @ np.diag(vals) @ vecs.T
        delta_s = x - r
        # Projection onto unit diagonal space
        y = (x + x.T) / 2.0
        np.fill_diagonal(y, 1.0)

        if np.max(np.abs(x - y)) < tol:
            break

    return np.asarray((y + y.T) / 2.0, dtype=float)


def _regularize_covariance(cov: np.ndarray, jitter: float = 1e-6) -> np.ndarray:
    """Ensure covariance matrix is symmetric and strictly positive definite."""
    cov_sym: np.ndarray = np.asarray((cov + cov.T) / 2.0, dtype=float)
    try:
        min_eig = float(np.min(np.linalg.eigvalsh(cov_sym)))
        if min_eig < jitter:
            # Check if correlation projection is needed
            stds = np.sqrt(np.maximum(np.diag(cov_sym), 1e-8))
            inv_stds = 1.0 / stds
            corr = np.diag(inv_stds) @ cov_sym @ np.diag(inv_stds)
            corr_psd = nearest_correlation_matrix(corr)
            cov_sym = np.diag(stds) @ corr_psd @ np.diag(stds)
            cov_sym = cov_sym + (jitter + 1e-8) * np.eye(cov_sym.shape[0])
    except Exception:
        cov_sym = cov_sym + jitter * np.eye(cov_sym.shape[0])
    return np.asarray(cov_sym, dtype=float)


def shrinkage_covariance(
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """Compute regularized covariance matrix using Ledoit-Wolf analytical shrinkage."""
    clean_returns = returns.dropna()
    if len(clean_returns) < 2 or clean_returns.shape[1] < 2:
        cov = returns.cov().fillna(0.0)
        return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)

    lw = LedoitWolf()
    lw.fit(clean_returns.to_numpy(dtype=float))
    shrunk_cov = lw.covariance_
    return pd.DataFrame(shrunk_cov, index=returns.columns, columns=returns.columns)


def equal_weight(
    signals: pd.Series,
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Equal weight portfolio respecting signal direction (sign)."""
    if constraints is None:
        constraints = PortfolioConstraints()

    active = signals[signals != 0]
    n = len(active)
    if n == 0:
        return pd.Series(dtype=float)

    _validate_constraints(n, constraints)

    weights = pd.Series(np.sign(active) * (1.0 / n), index=active.index)
    return _apply_constraints(weights, constraints)


def inverse_volatility(
    signals: pd.Series,
    volatilities: pd.Series,
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Inverse volatility weighting respecting signal direction."""
    if constraints is None:
        constraints = PortfolioConstraints()

    active = signals[signals != 0]
    n = len(active)
    if n == 0:
        return pd.Series(dtype=float)

    _validate_constraints(n, constraints)

    vols = volatilities.reindex(active.index)
    inv_vol = 1.0 / vols.replace(0, np.nan)
    inv_vol = inv_vol.fillna(inv_vol.median() if not np.isnan(inv_vol.median()) else 1.0)
    inv_sum = inv_vol.sum()
    if inv_sum <= 0 or np.isnan(inv_sum):
        weights = pd.Series(1.0 / n, index=active.index)
    else:
        weights = inv_vol / inv_sum
    weights = weights * np.sign(active)
    return _apply_constraints(weights, constraints)


def volatility_targeting(
    signals: pd.Series,
    volatilities: pd.Series,
    target_vol: float = 0.15,
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Volatility targeting portfolio scaling positions to meet target volatility."""
    if constraints is None:
        constraints = PortfolioConstraints()

    active = signals[signals != 0]
    n = len(active)
    if n == 0:
        return pd.Series(dtype=float)

    _validate_constraints(n, constraints)

    vols = volatilities.reindex(active.index)
    inv_vol = 1.0 / vols.replace(0, np.nan)
    inv_vol = inv_vol.fillna(inv_vol.median() if not np.isnan(inv_vol.median()) else 1.0)
    inv_sum = inv_vol.sum()
    if inv_sum > 0:
        weights = (inv_vol / inv_sum) * np.sign(active)
    else:
        weights = pd.Series(np.sign(active) * (1.0 / n), index=active.index)

    port_vol = float(np.sqrt(float((weights**2 * vols**2).sum())))
    if port_vol > 0:
        scale = target_vol / port_vol
        weights = weights * min(scale, 1.5)

    return _apply_constraints(weights, constraints)


def risk_parity(
    cov_matrix: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    strict: bool = False,
) -> pd.Series:
    """Equal Risk Contribution (ERC) portfolio optimization."""
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(cov_matrix)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=cov_matrix.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))

    def risk_contribution(weights: np.ndarray) -> np.ndarray:
        port_vol = float(np.sqrt(max(1e-12, float(weights @ cov @ weights))))
        mrc = (cov @ weights) / port_vol
        return np.asarray(weights * mrc, dtype=float)

    def objective(weights: np.ndarray) -> float:
        rc = risk_contribution(weights)
        target_rc = np.sum(rc) / n
        return float(np.sum((rc - target_rc) ** 2))

    variances = np.diag(cov)
    inv_vols = 1.0 / np.sqrt(np.maximum(variances, 1e-8))
    x0 = inv_vols / np.sum(inv_vols)

    upper_bound = min(constraints.max_position, 1.0)
    bounds = [(0.0, upper_bound) if constraints.long_only else (-upper_bound, upper_bound) for _ in range(n)]

    cons: list[dict[str, object]] = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    if not constraints.long_only and constraints.max_gross_exposure < np.inf:
        cons.append({'type': 'ineq', 'fun': lambda w: constraints.max_gross_exposure - np.sum(np.abs(w))})

    result = minimize(objective, x0, bounds=bounds, constraints=cons, method='SLSQP', options={'maxiter': 500})

    if result.success and result.x is not None and not np.isnan(result.x).any() and np.all(np.isfinite(result.x)):
        weights = pd.Series(list(result.x), index=cov_matrix.index, dtype=float)
    else:
        msg = f"Risk parity solver warning ({result.message}). Using regularized inverse-volatility allocation."
        if strict:
            logger.error("risk_parity_failed: %s (status=%s)", result.message, result.status)
            raise RuntimeError(msg)
        logger.warning("risk_parity_degraded: %s (status=%s)", result.message, result.status)
        weights = pd.Series(list(x0), index=cov_matrix.index, dtype=float)

    return _apply_constraints(weights, constraints)


def minimum_variance(
    cov_matrix: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    strict: bool = False,
) -> pd.Series:
    """Global minimum variance portfolio."""
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(cov_matrix)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=cov_matrix.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))

    x0 = np.ones(n) / n
    try:
        inv_cov = np.linalg.pinv(cov)
        ones = np.ones(n)
        analytical_x = (inv_cov @ ones) / (ones @ inv_cov @ ones)
        if not np.isnan(analytical_x).any() and np.all(np.isfinite(analytical_x)):
            if constraints.long_only:
                analytical_x = np.clip(analytical_x, 0.0, constraints.max_position)
                if analytical_x.sum() > 0:
                    analytical_x = analytical_x / analytical_x.sum()
            x0 = analytical_x
    except Exception:
        pass

    def objective(weights: np.ndarray) -> float:
        return float(weights @ cov @ weights)

    def jacobian(weights: np.ndarray) -> np.ndarray:
        return np.asarray(2.0 * (cov @ weights), dtype=float)

    upper_bound = min(constraints.max_position, 1.0)
    bounds = [(0.0, upper_bound) if constraints.long_only else (-upper_bound, upper_bound) for _ in range(n)]
    cons: list[dict[str, object]] = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    if not constraints.long_only and constraints.max_gross_exposure < np.inf:
        cons.append({'type': 'ineq', 'fun': lambda w: constraints.max_gross_exposure - np.sum(np.abs(w))})

    result = minimize(objective, x0, jac=jacobian, bounds=bounds, constraints=cons, method='SLSQP', options={'maxiter': 500})

    if result.success and result.x is not None and not np.isnan(result.x).any() and np.all(np.isfinite(result.x)):
        weights = pd.Series(list(result.x), index=cov_matrix.index, dtype=float)
    else:
        msg = f"Minimum variance solver warning ({result.message}). Using analytical estimation."
        if strict:
            logger.error("minimum_variance_failed: %s (status=%s)", result.message, result.status)
            raise RuntimeError(msg)
        logger.warning("minimum_variance_degraded: %s (status=%s)", result.message, result.status)
        weights = pd.Series(list(x0), index=cov_matrix.index, dtype=float)

    return _apply_constraints(weights, constraints)


def mean_variance(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_aversion: float = 1.0,
    constraints: PortfolioConstraints | None = None,
    strict: bool = False,
) -> pd.Series:
    """Mean-variance Markowitz portfolio optimization."""
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(expected_returns)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=expected_returns.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))
    mu = np.asarray(expected_returns, dtype=float)

    def objective(weights: np.ndarray) -> float:
        obj = float(risk_aversion * (weights @ cov @ weights) - (weights @ mu))
        if constraints.transaction_cost_penalty > 0 and constraints.initial_weights is not None:
            w0 = constraints.initial_weights.reindex(expected_returns.index).fillna(0.0).to_numpy(dtype=float)
            obj += float(constraints.transaction_cost_penalty * np.sum(np.abs(weights - w0)))
        return obj

    def jacobian(weights: np.ndarray) -> np.ndarray:
        return np.asarray(2.0 * risk_aversion * (cov @ weights) - mu, dtype=float)

    x0 = np.ones(n) / n
    try:
        inv_cov = np.linalg.pinv(cov)
        analytical_x = inv_cov @ (mu / (2.0 * risk_aversion))
        if constraints.long_only:
            analytical_x = np.clip(analytical_x, 0.0, constraints.max_position)
        if analytical_x.sum() > 0:
            x0 = analytical_x / analytical_x.sum()
    except Exception:
        pass

    upper_bound = min(constraints.max_position, 1.0)
    bounds = [(0.0, upper_bound) if constraints.long_only else (-upper_bound, upper_bound) for _ in range(n)]
    cons: list[dict[str, object]] = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    if not constraints.long_only and constraints.max_gross_exposure < np.inf:
        cons.append({'type': 'ineq', 'fun': lambda w: constraints.max_gross_exposure - np.sum(np.abs(w))})

    result = minimize(
        objective,
        x0,
        jac=jacobian if constraints.transaction_cost_penalty <= 0 else None,
        bounds=bounds,
        constraints=cons,
        method='SLSQP',
        options={'maxiter': 500},
    )

    if result.success and result.x is not None and not np.isnan(result.x).any() and np.all(np.isfinite(result.x)):
        weights = pd.Series(list(result.x), index=expected_returns.index, dtype=float)
    else:
        msg = f"Mean-variance solver warning ({result.message}). Using analytical estimation."
        if strict:
            logger.error("mean_variance_failed: %s (status=%s)", result.message, result.status)
            raise RuntimeError(msg)
        logger.warning("mean_variance_degraded: %s (status=%s)", result.message, result.status)
        weights = pd.Series(list(x0), index=expected_returns.index, dtype=float)

    return _apply_constraints(weights, constraints)


def maximum_sharpe(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.0,
    constraints: PortfolioConstraints | None = None,
    strict: bool = False,
) -> pd.Series:
    """Maximum Sharpe ratio portfolio optimization."""
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(expected_returns)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=expected_returns.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))
    mu = np.asarray(expected_returns, dtype=float)

    def neg_sharpe(weights: np.ndarray) -> float:
        port_ret = float(weights @ mu)
        port_var = float(weights @ cov @ weights)
        if port_var <= 0:
            return 1e6
        port_vol = float(np.sqrt(port_var))
        return -(port_ret - risk_free_rate) / port_vol

    variances = np.diag(cov)
    volatilities = np.sqrt(np.maximum(variances, 1e-8))
    excess_ret = np.maximum(mu - risk_free_rate, 1e-6)
    sr_guess = excess_ret / volatilities
    x0 = sr_guess / np.sum(sr_guess) if np.sum(sr_guess) > 0 else np.ones(n) / n

    upper_bound = min(constraints.max_position, 1.0)
    bounds = [(0.0, upper_bound) if constraints.long_only else (-upper_bound, upper_bound) for _ in range(n)]
    cons: list[dict[str, object]] = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    if not constraints.long_only and constraints.max_gross_exposure < np.inf:
        cons.append({'type': 'ineq', 'fun': lambda w: constraints.max_gross_exposure - np.sum(np.abs(w))})

    result = minimize(neg_sharpe, x0, bounds=bounds, constraints=cons, method='SLSQP', options={'maxiter': 500})

    if result.success and result.x is not None and not np.isnan(result.x).any() and np.all(np.isfinite(result.x)):
        weights = pd.Series(list(result.x), index=expected_returns.index, dtype=float)
    else:
        msg = f"Maximum Sharpe solver warning ({result.message}). Using risk-adjusted estimation."
        if strict:
            logger.error("maximum_sharpe_failed: %s (status=%s)", result.message, result.status)
            raise RuntimeError(msg)
        logger.warning("maximum_sharpe_degraded: %s (status=%s)", result.message, result.status)
        weights = pd.Series(list(x0), index=expected_returns.index, dtype=float)

    return _apply_constraints(weights, constraints)


def hierarchical_risk_parity(
    cov_matrix: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    linkage_method: str = "single",
) -> pd.Series:
    """Hierarchical Risk Parity (HRP) portfolio optimization (Marcos Lopez de Prado 2016).

    Performs tree clustering, quasi-diagonalization, and recursive bisection.
    """
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(cov_matrix)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=cov_matrix.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))

    std_devs = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    inv_std = 1.0 / std_devs
    corr = np.diag(inv_std) @ cov @ np.diag(inv_std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    # Step 1: Distance matrix
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)

    # Step 2: Tree Clustering
    dist_condensed = scipy.spatial.distance.squareform(dist, checks=False)
    link = scipy.cluster.hierarchy.linkage(dist_condensed, method=linkage_method)

    # Step 3: Quasi-Diagonalization
    order = list(scipy.cluster.hierarchy.leaves_list(link))

    # Step 4: Recursive Bisection
    def get_cluster_var(sub_cov: np.ndarray) -> float:
        inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-8)
        w = inv_diag / np.sum(inv_diag)
        return float(w @ sub_cov @ w)

    weights_dict: dict[int, float] = dict.fromkeys(order, 1.0)
    clusters = [order]

    while len(clusters) > 0:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                c1 = cluster[:mid]
                c2 = cluster[mid:]

                cov_c1 = cov[np.ix_(c1, c1)]
                cov_c2 = cov[np.ix_(c2, c2)]

                var_1 = get_cluster_var(cov_c1)
                var_2 = get_cluster_var(cov_c2)

                total_var = var_1 + var_2
                alpha = 1.0 - (var_1 / total_var) if total_var > 1e-12 else 0.5

                for idx in c1:
                    weights_dict[idx] *= alpha
                for idx in c2:
                    weights_dict[idx] *= (1.0 - alpha)

                if len(c1) > 1:
                    new_clusters.append(c1)
                if len(c2) > 1:
                    new_clusters.append(c2)
        clusters = new_clusters

    raw_weights = [weights_dict[i] for i in range(n)]
    w_series = pd.Series(raw_weights, index=cov_matrix.index, dtype=float)
    return _apply_constraints(w_series, constraints)


def black_litterman(
    cov_matrix: pd.DataFrame,
    market_weights: pd.Series,
    views_P: np.ndarray,
    views_Q: np.ndarray,
    omega: np.ndarray | None = None,
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Black-Litterman asset allocation model blending equilibrium prior with investor views."""
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(cov_matrix)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=cov_matrix.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))

    w_mkt = market_weights.reindex(cov_matrix.index).fillna(1.0 / n).to_numpy(dtype=float)
    w_mkt = w_mkt / np.sum(w_mkt) if np.sum(w_mkt) > 0 else np.ones(n) / n

    # Implied equilibrium returns: Pi = delta * Sigma * w_mkt
    pi = risk_aversion * (cov @ w_mkt)

    p_mat = np.asarray(views_P, dtype=float)
    q_vec = np.asarray(views_Q, dtype=float).reshape(-1, 1)

    tau_sigma = tau * cov
    if omega is None:
        omega = np.diag(np.diag(p_mat @ tau_sigma @ p_mat.T))
        np.fill_diagonal(omega, np.maximum(np.diag(omega), 1e-6))
    else:
        omega = np.asarray(omega, dtype=float)

    inv_tau_sigma = np.linalg.pinv(tau_sigma)
    inv_omega = np.linalg.pinv(omega)

    # Posterior returns: mu_BL = [(tau Sigma)^-1 + P^T Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P^T Omega^-1 Q]
    m_cov = np.linalg.pinv(inv_tau_sigma + p_mat.T @ inv_omega @ p_mat)
    mu_bl = m_cov @ (inv_tau_sigma @ pi.reshape(-1, 1) + p_mat.T @ inv_omega @ q_vec)
    mu_bl_series = pd.Series(mu_bl.flatten(), index=cov_matrix.index)

    # Posterior covariance
    sigma_bl = pd.DataFrame(cov + m_cov, index=cov_matrix.index, columns=cov_matrix.columns)

    return mean_variance(
        expected_returns=mu_bl_series,
        cov_matrix=sigma_bl,
        risk_aversion=risk_aversion,
        constraints=constraints,
    )


def mean_cvar_portfolio(
    returns: pd.DataFrame,
    alpha: float = 0.95,
    target_return: float | None = None,
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Mean-CVaR (Conditional Value-at-Risk) optimization using Rockafellar & Uryasev (2000).

    Solves the linear program using the HiGHS solver.
    """
    if constraints is None:
        constraints = PortfolioConstraints()

    clean_ret = returns.dropna()
    s_scenarios, n_assets = clean_ret.shape
    if n_assets == 0:
        return pd.Series(dtype=float)
    if n_assets == 1:
        return pd.Series([1.0], index=returns.columns)

    _validate_constraints(n_assets, constraints)

    # Variables: x = [w_1, ..., w_N, gamma, u_1, ..., u_S]
    # Dimension: N + 1 + S
    c = np.zeros(n_assets + 1 + s_scenarios)
    c[n_assets] = 1.0  # gamma
    c[n_assets + 1:] = 1.0 / ((1.0 - alpha) * s_scenarios)

    r_mat = clean_ret.to_numpy(dtype=float)
    mean_r = np.mean(r_mat, axis=0)

    has_target = target_return is not None
    n_ineq = s_scenarios + (1 if has_target else 0)
    a_ub = np.zeros((n_ineq, n_assets + 1 + s_scenarios))
    b_ub = np.zeros(n_ineq)

    # -r_s^T w - gamma - u_s <= 0
    a_ub[:s_scenarios, :n_assets] = -r_mat
    a_ub[:s_scenarios, n_assets] = -1.0
    a_ub[:s_scenarios, n_assets + 1:] = -np.eye(s_scenarios)

    if target_return is not None:
        a_ub[s_scenarios, :n_assets] = -mean_r
        b_ub[s_scenarios] = -float(target_return)

    # Equality constraint: sum(w_i) = 1.0
    a_eq = np.zeros((1, n_assets + 1 + s_scenarios))
    a_eq[0, :n_assets] = 1.0
    b_eq = np.array([1.0])

    upper_w = min(constraints.max_position, 1.0)
    lower_w = 0.0 if constraints.long_only else -upper_w
    bounds: list[tuple[float | None, float | None]] = [(lower_w, upper_w) for _ in range(n_assets)]
    bounds.append((None, None))  # gamma unbounded
    bounds.extend([(0.0, None) for _ in range(s_scenarios)])  # u_s >= 0

    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if res.success and res.x is not None:
        w_opt = pd.Series(res.x[:n_assets], index=returns.columns, dtype=float)
        return _apply_constraints(w_opt, constraints)

    logger.warning("mean_cvar solver failed (%s). Falling back to equal weight.", res.message)
    return equal_weight(pd.Series(1.0, index=returns.columns), constraints)


def maximum_diversification(
    cov_matrix: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    strict: bool = False,
) -> pd.Series:
    """Maximum Diversification Portfolio (Choueifaty & Coignard 2008)."""
    if constraints is None:
        constraints = PortfolioConstraints()

    n = len(cov_matrix)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=cov_matrix.index)

    _validate_constraints(n, constraints)
    cov = _regularize_covariance(np.asarray(cov_matrix, dtype=float))
    stds = np.sqrt(np.maximum(np.diag(cov), 1e-8))

    def neg_dr(w: np.ndarray) -> float:
        port_vol = float(np.sqrt(max(1e-12, float(w @ cov @ w))))
        weighted_vols = float(w @ stds)
        return -weighted_vols / port_vol

    x0 = stds / np.sum(stds)
    upper_bound = min(constraints.max_position, 1.0)
    bounds = [(0.0, upper_bound) if constraints.long_only else (-upper_bound, upper_bound) for _ in range(n)]
    cons: list[dict[str, object]] = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]

    result = minimize(neg_dr, x0, bounds=bounds, constraints=cons, method='SLSQP', options={'maxiter': 500})
    if result.success and result.x is not None and not np.isnan(result.x).any():
        w_series = pd.Series(list(result.x), index=cov_matrix.index, dtype=float)
    else:
        if strict:
            raise RuntimeError(f"Maximum diversification solver failed: {result.message}")
        w_series = pd.Series(list(x0), index=cov_matrix.index, dtype=float)

    return _apply_constraints(w_series, constraints)


def _project_onto_bounded_simplex(weights: pd.Series, max_pos: float, target_sum: float = 1.0) -> pd.Series:
    """Project weights onto the simplex [0, max_pos] such that sum equals target_sum."""
    w = weights.copy().clip(lower=0.0)
    if len(w) == 0:
        return w
    n = len(w)
    max_cap = min(max_pos, target_sum)
    if n * max_cap < target_sum - 1e-7:
        max_cap = target_sum / n

    w_arr = w.to_numpy(dtype=float)
    if w_arr.sum() <= 0:
        w_arr = np.ones(n, dtype=float) / n

    for _ in range(50):
        w_arr = np.clip(w_arr, 0.0, max_cap)
        curr_sum = float(w_arr.sum())
        if abs(curr_sum - target_sum) < 1e-7:
            break
        excess = curr_sum - target_sum
        unclipped = (w_arr > 1e-8) & (w_arr < max_cap - 1e-8)
        if not unclipped.any():
            if curr_sum > 0:
                w_arr = (w_arr / curr_sum) * target_sum
            break
        w_arr[unclipped] -= excess / unclipped.sum()

    return pd.Series(w_arr, index=w.index, dtype=float)


def _apply_constraints(weights: pd.Series, constraints: PortfolioConstraints) -> pd.Series:
    """Apply portfolio constraints with bounded simplex projection and gross exposure scaling."""
    w = weights.copy()

    if constraints.long_only:
        w = _project_onto_bounded_simplex(w, max_pos=constraints.max_position, target_sum=1.0)
    else:
        w = w.clip(-constraints.max_position, constraints.max_position)

        gross = float(w.abs().sum())
        if gross > constraints.max_gross_exposure and gross > 0:
            w = w * (constraints.max_gross_exposure / gross)

        net = float(w.sum())
        if abs(net) > constraints.max_net_exposure and abs(net) > 0:
            scale = constraints.max_net_exposure / abs(net)
            w = w * scale

    return w


__all__ = [
    "ConstructionMethod",
    "PortfolioConstraints",
    "equal_weight",
    "inverse_volatility",
    "volatility_targeting",
    "risk_parity",
    "minimum_variance",
    "mean_variance",
    "maximum_sharpe",
    "hierarchical_risk_parity",
    "black_litterman",
    "mean_cvar_portfolio",
    "maximum_diversification",
    "shrinkage_covariance",
    "nearest_correlation_matrix",
]
