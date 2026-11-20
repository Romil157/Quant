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


@pytest.fixture
def api_client_auth() -> TestClient:
    """Client with fail-closed authentication enabled (valid key required)."""
    config = ProductionConfig(environment="development")
    config.security.require_auth = True
    config.security.api_key = "test-secret-key"
    config.api.rate_limit = 1000
    app = create_app(config)
    return TestClient(app)


def test_unauthenticated_health_probes_are_public(api_client_auth: TestClient):
    """Liveness/readiness probes must respond without an API key (ops discovery)."""
    assert api_client_auth.get("/live").json() == {"status": "alive"}
    assert api_client_auth.get("/ready").json() == {"status": "ready"}
    h = api_client_auth.get("/health").json()
    assert h["status"] in ("healthy", "unhealthy")
    assert "uptime_seconds" in h and "checks" in h
    m = api_client_auth.get("/metrics")
    assert m.status_code == 200
    assert isinstance(m.text, str)


def test_missing_api_key_is_rejected(api_client_auth: TestClient):
    payload = {
        "symbols": ["AAA.NS"],
        "start_date": "2023-01-01",
        "end_date": "2023-03-31",
        "provider": "mock",
    }
    resp = api_client_auth.post("/api/v1/data/download", json=payload)
    assert resp.status_code == 401
    assert "Invalid or missing API Key" in resp.json()["detail"]


def test_wrong_api_key_is_rejected(api_client_auth: TestClient):
    payload = {
        "symbols": ["AAA.NS"],
        "start_date": "2023-01-01",
        "end_date": "2023-03-31",
        "provider": "mock",
    }
    resp = api_client_auth.post(
        "/api/v1/data/download", json=payload, headers={"X-API-Key": "wrong-key"}
    )
    assert resp.status_code == 401


def test_correct_api_key_succeeds(api_client_auth: TestClient):
    payload = {
        "symbols": ["AAA.NS"],
        "start_date": "2023-01-01",
        "end_date": "2023-03-31",
        "provider": "mock",
    }
    resp = api_client_auth.post(
        "/api/v1/data/download", json=payload, headers={"X-API-Key": "test-secret-key"}
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"


def test_security_headers_present(api_client: TestClient):
    resp = api_client.get("/live")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "X-Request-ID" in resp.headers


def test_backtest_endpoint_end_to_end(api_client: TestClient):
    payload = {
        "strategy": "buy_and_hold",
        "symbols": ["AAA.NS", "BBB.NS"],
        "start_date": "2023-01-01",
        "end_date": "2023-03-31",
        "initial_capital": 100000,
        "provider": "mock",
    }
    resp = api_client.post("/api/v1/backtest", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    results = data["results"]
    assert "final_equity" in results and "sharpe_ratio" in results
    assert "dsr" in results and "expected_max_sharpe" in results


def test_backtest_unknown_strategy_returns_400(api_client: TestClient):
    payload = {
        "strategy": "does_not_exist",
        "symbols": ["AAA.NS"],
        "start_date": "2023-01-01",
        "end_date": "2023-03-31",
        "provider": "mock",
    }
    resp = api_client.post("/api/v1/backtest", json=payload)
    assert resp.status_code == 400
    assert "Unknown strategy" in resp.json()["detail"]


def test_backtest_inverted_date_range_returns_422(api_client: TestClient):
    payload = {
        "strategy": "buy_and_hold",
        "symbols": ["AAA.NS"],
        "start_date": "2023-06-01",
        "end_date": "2023-01-01",  # end before start
        "provider": "mock",
    }
    resp = api_client.post("/api/v1/backtest", json=payload)
    assert resp.status_code == 422
    assert "start_date must be earlier than end_date" in resp.json()["detail"]
