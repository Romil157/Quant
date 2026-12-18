"""Multi-factor risk models and portfolio factor risk decomposition."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FactorDecompositionResult:
    """Institutional factor risk decomposition result."""
    factor_loadings: pd.DataFrame          # B matrix (N assets x K factors)
    factor_covariance: pd.DataFrame        # Sigma_F (K x K)
    specific_variances: pd.Series          # Specific / idiosyncratic variances D (N assets)
    portfolio_factor_exposures: pd.Series  # beta_F = w^T B (K factors)
    systematic_variance: float             # w^T B Sigma_F B^T w
    idiosyncratic_variance: float          # w^T D w
    total_variance: float                  # systematic + idiosyncratic
    systematic_risk_pct: float             # (systematic / total) * 100
    idiosyncratic_risk_pct: float          # (idiosyncratic / total) * 100
    factor_risk_contributions: pd.Series   # Percentage Contribution to Factor Risk (PCFR)
    marginal_factor_risks: pd.Series       # d(sigma_p) / d(beta_k)


class StatisticalFactorRiskModel:
    """PCA statistical factor risk model.

    Extracts latent orthogonal risk factors directly from asset returns
    via Truncated SVD / Principal Component Analysis without requiring external feeds.
    """

    def __init__(self, n_factors: int = 3, min_periods: int = 20):
        self.n_factors = n_factors
        self.min_periods = min_periods
        self.factor_loadings: pd.DataFrame | None = None
        self.factor_covariance: pd.DataFrame | None = None
        self.specific_variances: pd.Series | None = None
        self.factor_names: list[str] = []
        self.fitted: bool = False

    def fit(self, returns: pd.DataFrame) -> StatisticalFactorRiskModel:
        """Fit statistical factor model on cross-sectional returns matrix."""
        clean_ret = returns.dropna()
        t_obs, n_assets = clean_ret.shape

        if t_obs < self.min_periods or n_assets < 2:
            # Fallback for insufficient data: single market factor
            k = 1
            self.factor_names = ["Factor_1"]
            b_mat = pd.DataFrame(np.ones((n_assets, 1)), index=returns.columns, columns=self.factor_names)
            var_s = clean_ret.var(ddof=1) if t_obs > 1 else pd.Series(0.0004, index=returns.columns)
            cov_f = pd.DataFrame([[float(var_s.mean())]], index=self.factor_names, columns=self.factor_names)
            spec_var = var_s * 0.5

            self.factor_loadings = b_mat
            self.factor_covariance = cov_f
            self.specific_variances = spec_var
            self.fitted = True
            return self

        k = min(self.n_factors, n_assets, t_obs)
        self.factor_names = [f"Factor_{i + 1}" for i in range(k)]

        # Center returns
        ret_mean = clean_ret.mean(axis=0)
        ret_centered = clean_ret - ret_mean

        # SVD on centered returns: X = U S V^T
        # Asset covariance = X^T X / (T - 1) = V (S^2 / (T - 1)) V^T
        u, s, vt = np.linalg.svd(ret_centered.to_numpy(dtype=float), full_matrices=False)

        # Factor returns: F = U[:, :k] * S[:k] / sqrt(T - 1)
        # Factor loadings: B = V[:k, :].T * sqrt(S[:k]^2 / (T - 1))
        scale = 1.0 / np.sqrt(max(1, t_obs - 1))
        f_scores = (u[:, :k] * s[:k]) * scale

        # Standardize factor series to unit variance
        f_stds = np.std(f_scores, axis=0, ddof=1)
        f_stds = np.where(f_stds < 1e-8, 1.0, f_stds)
        f_normalized = f_scores / f_stds

        # Regress each asset on normalized factors to compute loadings B and idiosyncratic variance D
        # B = Cov(R, F) * Cov(F)^-1 = (R^T F) / (T - 1)
        r_mat = ret_centered.to_numpy(dtype=float)
        b_mat_np = (r_mat.T @ f_normalized) / max(1, t_obs - 1)

        # Idiosyncratic residuals: eps = R - F * B^T
        residuals = r_mat - f_normalized @ b_mat_np.T
        spec_var_np = np.var(residuals, axis=0, ddof=1)
        spec_var_np = np.maximum(spec_var_np, 1e-8)

        self.factor_loadings = pd.DataFrame(
            b_mat_np,
            index=clean_ret.columns,
            columns=self.factor_names,
        )
        # Factors are orthogonal by construction; covariance is diagonal
        f_cov = np.cov(f_normalized, rowvar=False, ddof=1)
        if f_cov.ndim == 0:
            f_cov = np.array([[float(f_cov)]])
        elif f_cov.ndim == 1:
            f_cov = np.diag(f_cov)

        self.factor_covariance = pd.DataFrame(
            f_cov,
            index=self.factor_names,
            columns=self.factor_names,
        )
        self.specific_variances = pd.Series(
            spec_var_np,
            index=clean_ret.columns,
        )
        self.fitted = True
        return self

    def decompose_risk(self, weights: pd.Series) -> FactorDecompositionResult:
        """Decompose portfolio risk into systematic and idiosyncratic components."""
        if not self.fitted or self.factor_loadings is None or self.factor_covariance is None or self.specific_variances is None:
            raise RuntimeError("StatisticalFactorRiskModel must be fitted before calling decompose_risk")

        assets = list(self.factor_loadings.index)
        w = weights.reindex(assets).fillna(0.0).to_numpy(dtype=float)

        b = self.factor_loadings.to_numpy(dtype=float)
        sigma_f = self.factor_covariance.to_numpy(dtype=float)
        d = np.diag(self.specific_variances.to_numpy(dtype=float))

        # Portfolio factor exposures: beta_F = w^T B
        beta_f_vec = w @ b
        beta_f_series = pd.Series(beta_f_vec, index=self.factor_names)

        # Systematic variance: w^T B Sigma_F B^T w = beta_F Sigma_F beta_F^T
        sys_var = float(beta_f_vec @ sigma_f @ beta_f_vec)
        # Idiosyncratic variance: w^T D w
        spec_var = float(w @ d @ w)

        total_var = max(sys_var + spec_var, 1e-12)
        port_vol = float(np.sqrt(total_var))

        sys_pct = (sys_var / total_var) * 100.0
        spec_pct = (spec_var / total_var) * 100.0

        # Marginal factor risk contributions: MCR_k = (Sigma_F B^T w)_k / port_vol
        cov_f_beta = sigma_f @ beta_f_vec
        mcr_vec = cov_f_beta / port_vol
        mcr_series = pd.Series(mcr_vec, index=self.factor_names)

        # Percentage Contribution to Factor Risk: PCFR_k = (beta_k * (Sigma_F beta)_k) / total_var * 100
        pcfr_vec = (beta_f_vec * cov_f_beta / total_var) * 100.0
        pcfr_series = pd.Series(pcfr_vec, index=self.factor_names)

        return FactorDecompositionResult(
            factor_loadings=self.factor_loadings,
            factor_covariance=self.factor_covariance,
            specific_variances=self.specific_variances,
            portfolio_factor_exposures=beta_f_series,
            systematic_variance=sys_var,
            idiosyncratic_variance=spec_var,
            total_variance=total_var,
            systematic_risk_pct=sys_pct,
            idiosyncratic_risk_pct=spec_pct,
            factor_risk_contributions=pcfr_series,
            marginal_factor_risks=mcr_series,
        )


class MacroFactorRiskModel:
    """Macro/fundamental factor risk model.

    Regresses asset returns on user-supplied factor return series
    (e.g., Market, Size, Value, Momentum, Volatility).
    """

    def __init__(self):
        self.factor_loadings: pd.DataFrame | None = None
        self.factor_covariance: pd.DataFrame | None = None
        self.specific_variances: pd.Series | None = None
        self.factor_names: list[str] = []
        self.fitted: bool = False

    def fit(self, asset_returns: pd.DataFrame, factor_returns: pd.DataFrame) -> MacroFactorRiskModel:
        """Fit linear factor regression of asset returns on exogenous factor series."""
        aligned = pd.concat([asset_returns, factor_returns], axis=1, join="inner").dropna()
        assets = list(asset_returns.columns)
        factors = list(factor_returns.columns)
        self.factor_names = factors

        r_assets = aligned[assets].to_numpy(dtype=float)
        f_factors = aligned[factors].to_numpy(dtype=float)

        t_obs = len(aligned)
        if t_obs <= len(factors) + 1:
            raise ValueError(
                f"Insufficient observations ({t_obs}) for MacroFactorRiskModel with {len(factors)} factors"
            )
        # Add constant for intercept: [1, F]
        x_mat = np.column_stack([np.ones(t_obs), f_factors])

        # OLS regression: (X^T X)^-1 X^T Y
        betas, _, _, _ = np.linalg.lstsq(x_mat, r_assets, rcond=None)
        # Intercept is row 0, factor loadings are rows 1..K
        b_mat = betas[1:, :].T  # N assets x K factors

        # Residuals
        predicted = x_mat @ betas
        residuals = r_assets - predicted
        spec_var = np.var(residuals, axis=0, ddof=len(factors) + 1)
        spec_var = np.maximum(spec_var, 1e-8)

        f_cov = np.cov(f_factors, rowvar=False, ddof=1)
        if f_cov.ndim == 0:
            f_cov = np.array([[float(f_cov)]])
        elif f_cov.ndim == 1:
            f_cov = np.diag(f_cov)

        self.factor_loadings = pd.DataFrame(b_mat, index=assets, columns=factors)
        self.factor_covariance = pd.DataFrame(f_cov, index=factors, columns=factors)
        self.specific_variances = pd.Series(spec_var, index=assets)
        self.fitted = True
        return self

    def decompose_risk(self, weights: pd.Series) -> FactorDecompositionResult:
        """Decompose portfolio risk into systematic and idiosyncratic components."""
        if not self.fitted or self.factor_loadings is None or self.factor_covariance is None or self.specific_variances is None:
            raise RuntimeError("MacroFactorRiskModel must be fitted before calling decompose_risk")

        assets = list(self.factor_loadings.index)
        w = weights.reindex(assets).fillna(0.0).to_numpy(dtype=float)

        b = self.factor_loadings.to_numpy(dtype=float)
        sigma_f = self.factor_covariance.to_numpy(dtype=float)
        d = np.diag(self.specific_variances.to_numpy(dtype=float))

        beta_f_vec = w @ b
        beta_f_series = pd.Series(beta_f_vec, index=self.factor_names)

        sys_var = float(beta_f_vec @ sigma_f @ beta_f_vec)
        spec_var = float(w @ d @ w)
        total_var = max(sys_var + spec_var, 1e-12)
        port_vol = float(np.sqrt(total_var))

        sys_pct = (sys_var / total_var) * 100.0
        spec_pct = (spec_var / total_var) * 100.0

        cov_f_beta = sigma_f @ beta_f_vec
        mcr_vec = cov_f_beta / port_vol
        mcr_series = pd.Series(mcr_vec, index=self.factor_names)

        pcfr_vec = (beta_f_vec * cov_f_beta / total_var) * 100.0
        pcfr_series = pd.Series(pcfr_vec, index=self.factor_names)

        return FactorDecompositionResult(
            factor_loadings=self.factor_loadings,
            factor_covariance=self.factor_covariance,
            specific_variances=self.specific_variances,
            portfolio_factor_exposures=beta_f_series,
            systematic_variance=sys_var,
            idiosyncratic_variance=spec_var,
            total_variance=total_var,
            systematic_risk_pct=sys_pct,
            idiosyncratic_risk_pct=spec_pct,
            factor_risk_contributions=pcfr_series,
            marginal_factor_risks=mcr_series,
        )


__all__ = [
    "FactorDecompositionResult",
    "StatisticalFactorRiskModel",
    "MacroFactorRiskModel",
]
