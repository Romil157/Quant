"""Integration tests for institutional production REST API endpoints."""
from __future__ import annotations

import numpy as np
import pytest
from starlette.testclient import TestClient

from quant.production.api import create_app
from quant.production.config import ProductionConfig


@pytest.fixture
def api_client() -> TestClient:
    """Create test client with development authentication bypass."""
    config = ProductionConfig(environment="development")
    config.security.require_auth = False
    config.security.api_key = ""
    config.api.rate_limit = 1000
    app = create_app(config)
    return TestClient(app)


def test_portfolio_optimize_endpoint(api_client: TestClient):
    """Verify POST /api/v1/portfolio/optimize returns optimal weights and statistics."""
    rng = np.random.default_rng(42)
    t_days = 60
    returns_payload = {
        "AAPL": list(rng.normal(0.0008, 0.015, size=t_days)),
        "MSFT": list(rng.normal(0.0007, 0.014, size=t_days)),
        "GOOGL": list(rng.normal(0.0006, 0.016, size=t_days)),
    }

    payload = {
        "returns": returns_payload,
        "method": "hierarchical_risk_parity",
        "max_position": 0.50,
        "long_only": True,
    }

    response = api_client.post("/api/v1/portfolio/optimize", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "success"
    assert "weights" in data
    weights = data["weights"]
    assert len(weights) == 3
    assert np.isclose(sum(weights.values()), 1.0, atol=1e-3)
    assert all(w <= 0.50 + 1e-3 for w in weights.values())
    assert data["annual_volatility"] > 0.0


def test_factor_risk_endpoint(api_client: TestClient):
    """Verify POST /api/v1/risk/factors decomposes risk into systematic and specific components."""
    rng = np.random.default_rng(123)
    t_days = 60
    returns_payload = {
        "AAPL": list(rng.normal(0.0008, 0.015, size=t_days)),
        "MSFT": list(rng.normal(0.0007, 0.014, size=t_days)),
        "GOOGL": list(rng.normal(0.0006, 0.016, size=t_days)),
    }

    payload = {
        "returns": returns_payload,
        "weights": {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.3},
        "n_factors": 2,
    }

    response = api_client.post("/api/v1/risk/factors", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert len(data["factor_names"]) == 2
    assert "portfolio_factor_exposures" in data
    assert np.isclose(data["systematic_risk_pct"] + data["idiosyncratic_risk_pct"], 100.0, atol=1e-3)


def test_risk_stress_endpoint(api_client: TestClient):
    """Verify POST /api/v1/risk/stress calculates multi-scenario stressed portfolio values."""
    payload = {
        "portfolio_value": 1_000_000.0,
        "positions": {"AAPL": 600_000.0, "JPM": 400_000.0},
        "sector_map": {"AAPL": "Technology", "JPM": "Financials"},
    }

    response = api_client.post("/api/v1/risk/stress", json=payload)
    assert response.status_code == 200
    scenarios = response.json()

    assert isinstance(scenarios, list)
    assert len(scenarios) > 5

    crash_2008 = next((s for s in scenarios if s["scenario"] == "2008 Crisis"), None)
    assert crash_2008 is not None
    assert crash_2008["stressed_value"] < 1_000_000.0
    assert crash_2008["pnl"] < 0.0


def test_triple_barrier_endpoint(api_client: TestClient):
    """Verify POST /api/v1/ml/labeling/triple-barrier computes event touches and labels."""
    prices = [100.0, 101.0, 102.5, 104.0, 103.5, 105.0, 106.0, 105.5, 107.0, 108.0]

    payload = {
        "prices": prices,
        "pt": 1.0,
        "sl": 1.0,
        "holding_period": 3,
    }

    response = api_client.post("/api/v1/ml/labeling/triple-barrier", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "touches" in data
    assert len(data["touches"]) > 0
    assert (data["positive_touches"] + data["negative_touches"] + data["vertical_touches"]) == len(data["touches"])
