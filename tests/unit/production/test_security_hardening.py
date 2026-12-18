"""Stage 11 security, config, and CLI hardening tests."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quant.config.loader import load_config
from quant.production.api import create_app, reset_rate_limits
from quant.production.config import APIConfig, ProductionConfig, SchedulerConfig, SecurityConfig
from quant.production.monitoring import _redact_log_kwargs, get_health_check


def test_production_env_case_insensitive_fail_closed() -> None:
    """Upper/mixed-case PRODUCTION requires API key and rejects wildcard hosts/CORS."""
    cfg_no_key = ProductionConfig(environment="PRODUCTION", security=SecurityConfig(require_auth=False, api_key=""))
    with pytest.raises(RuntimeError, match="API key authentication"):
        create_app(cfg_no_key)

    cfg_wildcard = ProductionConfig(
        environment="Production",
        security=SecurityConfig(api_key="test-key", allowed_hosts=["*"]),
        api=APIConfig(cors_origins=["https://quant.example.com"]),
    )
    with pytest.raises(ValueError, match="allowed_hosts"):
        create_app(cfg_wildcard)


def test_config_and_log_secret_redaction() -> None:
    """Credentials in URLs and log kwargs are masked consistently."""
    sched = SchedulerConfig(jobstore_url="postgresql://admin:topsecret@localhost:5432/quant")
    assert "topsecret" not in repr(sched)
    assert "***" in repr(sched)

    cfg = ProductionConfig(scheduler=sched)
    d = cfg.to_dict()
    assert "topsecret" not in str(d)
    assert "***" in d["scheduler"]["jobstore_url"]

    redacted = _redact_log_kwargs({"api_key": "abc123", "symbol": "RELIANCE.NS", "db_password": "pw"})
    assert redacted["api_key"] == "***"
    assert redacted["db_password"] == "***"
    assert redacted["symbol"] == "RELIANCE.NS"


def test_health_endpoint_sanitizes_internal_exception() -> None:
    """HTTP /health endpoints must not leak raw exception details."""
    reset_rate_limits()
    hc = get_health_check()
    hc.register("failing_dep_test", lambda: (_ for _ in ()).throw(RuntimeError("db://user:secret_pw@10.0.0.5 failed")))
    try:
        cfg = ProductionConfig(
            environment="development",
            security=SecurityConfig(require_auth=False, allowed_hosts=["testserver", "localhost", "127.0.0.1"]),
        )
        app = create_app(cfg)
        client = TestClient(app)

        r_detail = client.get("/health/failing_dep_test")
        assert r_detail.status_code == 200
        assert "secret_pw" not in r_detail.text
        assert r_detail.json()["error"] == "Check execution failed"

        r_all = client.get("/health")
        assert r_all.status_code == 200
        assert "secret_pw" not in r_all.text
    finally:
        hc.checks.pop("failing_dep_test", None)


def test_api_payload_size_limit_cors_on_429_and_input_validation() -> None:
    """API enforces max_request_size, CORS headers on 429, and strict numeric bounds."""
    reset_rate_limits()
    cfg = ProductionConfig(
        environment="development",
        security=SecurityConfig(api_key="secret-test-key", allowed_hosts=["testserver", "localhost", "127.0.0.1"]),
        api=APIConfig(rate_limit=1, max_request_size=128, cors_origins=["http://localhost:8501"]),
    )
    app = create_app(cfg)
    client = TestClient(app)

    # First call succeeds; second triggers 429 and STILL carries CORS origin header
    r1 = client.get("/live", headers={"Origin": "http://localhost:8501"})
    assert r1.status_code == 200
    r2 = client.get("/live", headers={"Origin": "http://localhost:8501"})
    assert r2.status_code == 429
    assert r2.headers.get("access-control-allow-origin") == "http://localhost:8501"

    reset_rate_limits()
    headers = {"X-API-Key": "secret-test-key"}
    # Oversized payload rejected with 413
    r_big = client.post("/api/v1/backtest", headers={**headers, "Content-Length": "999999"}, json={"strategy": "momentum"})
    assert r_big.status_code == 413

    reset_rate_limits()
    # Negative initial capital rejected by Pydantic validation (422)
    r_bad = client.post(
        "/api/v1/backtest",
        headers=headers,
        json={"strategy": "momentum", "symbols": ["RELIANCE.NS"], "start_date": "2023-01-01", "end_date": "2023-06-01", "initial_capital": -500},
    )
    assert r_bad.status_code == 422


def test_load_all_workspace_yaml_configs() -> None:
    """All workspace YAML configs load cleanly into AppConfig preserving domain blocks."""
    root = Path(__file__).resolve().parents[3] / "configs"
    for name in ("development.yaml", "backtest.yaml", "paper.yaml", "research.yaml"):
        cfg = load_config(root / name)
        assert cfg.project.version == "0.2.0"

    bt_cfg = load_config(root / "backtest.yaml")
    assert bt_cfg.backtest["base_currency"] == "INR"
    assert bt_cfg.portfolio["max_net_exposure"] == pytest.approx(1.0)
