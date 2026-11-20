"""Tests for multi-factor risk models and factor stress testing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from quant.risk.engine import RiskEngine, RiskLimits, StressScenario
from quant.risk.factors import (
    MacroFactorRiskModel,
    StatisticalFactorRiskModel,
)


@dataclass
class MockPosition:
    symbol: str
    quantity: float
    market_value: float


@pytest.fixture
def multi_asset_returns() -> pd.DataFrame:
    """Generate reproducible multi-asset return series."""
    rng = np.random.default_rng(123)
    t_days = 120
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

    # 2 latent factors driving returns + noise
    f1 = rng.normal(0.0005, 0.015, size=t_days)
    f2 = rng.normal(0.0002, 0.012, size=t_days)

    loadings = np.array([
        [1.2, 0.4],
        [1.0, 0.5],
        [0.9, -0.3],
        [1.1, 0.2],
        [1.5, -0.6],
    ])

    noise = rng.normal(0, 0.008, size=(t_days, len(symbols)))
    returns = np.outer(f1, loadings[:, 0]) + np.outer(f2, loadings[:, 1]) + noise
    return pd.DataFrame(returns, columns=symbols)


def test_statistical_factor_risk_model_variance_identity(multi_asset_returns):
    """Verify systematic + idiosyncratic variance equals total variance."""
    model = StatisticalFactorRiskModel(n_factors=3)
    model.fit(multi_asset_returns)

    weights = pd.Series([0.25, 0.20, 0.15, 0.20, 0.20], index=multi_asset_returns.columns)
    decomp = model.decompose_risk(weights)

    # Fundamental identity: total_var == systematic_var + idiosyncratic_var
    assert np.isclose(decomp.total_variance, decomp.systematic_variance + decomp.idiosyncratic_variance, rtol=1e-5)
    assert np.isclose(decomp.systematic_risk_pct + decomp.idiosyncratic_risk_pct, 100.0, atol=1e-4)
    assert decomp.systematic_risk_pct > 0.0
    assert decomp.idiosyncratic_risk_pct > 0.0
    assert len(decomp.portfolio_factor_exposures) == 3


def test_macro_factor_risk_model(multi_asset_returns):
    """Verify MacroFactorRiskModel regression and decomposition."""
    t_days = len(multi_asset_returns)
    rng = np.random.default_rng(456)
    factor_returns = pd.DataFrame({
        "Market": rng.normal(0.0004, 0.012, size=t_days),
        "Momentum": rng.normal(0.0001, 0.008, size=t_days),
    })

    model = MacroFactorRiskModel()
    model.fit(multi_asset_returns, factor_returns)

    weights = pd.Series([0.2, 0.2, 0.2, 0.2, 0.2], index=multi_asset_returns.columns)
    decomp = model.decompose_risk(weights)

    assert np.isclose(decomp.total_variance, decomp.systematic_variance + decomp.idiosyncratic_variance, rtol=1e-4)
    assert len(decomp.portfolio_factor_exposures) == 2
    assert "Market" in decomp.portfolio_factor_exposures.index
    assert "Momentum" in decomp.portfolio_factor_exposures.index


def test_risk_engine_factor_metrics_integration(multi_asset_returns):
    """Verify RiskEngine calculates factor risk metrics when asset returns are provided."""
    engine = RiskEngine()

    port_values = pd.Series([100_000.0 + i * 50 for i in range(100)])
    returns = port_values.pct_change().dropna()
    positions = {
        "AAPL": MockPosition("AAPL", 50, 25_000.0),
        "MSFT": MockPosition("MSFT", 40, 25_000.0),
        "GOOGL": MockPosition("GOOGL", 30, 25_000.0),
        "AMZN": MockPosition("AMZN", 20, 25_000.0),
    }
    prices = {"AAPL": 500.0, "MSFT": 625.0, "GOOGL": 833.33, "AMZN": 1250.0}

    metrics = engine.calculate_metrics(
        portfolio_values=port_values,
        returns=returns,
        positions=positions,
        prices=prices,
        asset_returns=multi_asset_returns,
    )

    assert len(metrics.factor_exposures) > 0
    assert metrics.systematic_risk_pct > 0.0
    assert metrics.idiosyncratic_risk_pct > 0.0
    assert np.isclose(metrics.systematic_risk_pct + metrics.idiosyncratic_risk_pct, 100.0, atol=1e-3)


def test_risk_engine_sector_stress_differential():
    """Verify that sector shocks correctly apply differential PnL."""
    engine = RiskEngine()

    returns = pd.Series([0.001, -0.002, 0.001])
    positions = {
        "TECH_STOCK": MockPosition("TECH_STOCK", 100, 60_000.0),
        "HEALTH_STOCK": MockPosition("HEALTH_STOCK", 100, 40_000.0),
    }
    prices = {"TECH_STOCK": 600.0, "HEALTH_STOCK": 400.0}
    sector_map = {"TECH_STOCK": "Technology", "HEALTH_STOCK": "Healthcare"}

    scenario = StressScenario(
        name="Sector Shock Test",
        market_shock=0.0,
        vol_shock=1.0,
        sector_shocks={"Technology": -0.20, "Healthcare": +0.10},
    )

    stressed_val = engine._apply_scenario(
        base_value=100_000.0,
        returns=returns,
        positions=positions,
        prices=prices,
        scenario=scenario,
        sector_map=sector_map,
    )

    # Expected PnL: 60k * (-0.20) + 40k * (+0.10) = -12k + 4k = -8k
    assert np.isclose(stressed_val, 92_000.0, atol=1e-3)


def test_risk_engine_factor_limit_check():
    """Verify limit checks for maximum factor exposure."""
    limits = RiskLimits(max_factor_exposure={"Factor_1": 0.50})
    engine = RiskEngine(limits=limits)

    port_values = pd.Series([100_000.0])
    returns = pd.Series([0.01, -0.01])
    positions = {"AAPL": MockPosition("AAPL", 10, 100_000.0)}
    prices = {"AAPL": 10000.0}

    # Pass dummy return where factor exposure will be checked
    metrics = engine.calculate_metrics(
        portfolio_values=port_values,
        returns=returns,
        positions=positions,
        prices=prices,
    )
    # Manually inject factor exposure breach
    metrics.factor_exposures = {"Factor_1": 0.85}

    checks = engine.check_limits(metrics)
    assert checks["factor_exposure"] is False
    assert "factor_exposure" in engine.get_limit_breaches(metrics)

    metrics.factor_exposures = {"Factor_1": 0.30}
    checks_ok = engine.check_limits(metrics)
    assert checks_ok["factor_exposure"] is True
