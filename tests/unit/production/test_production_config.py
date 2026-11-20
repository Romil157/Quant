"""Unit tests for production configuration, env overrides, file loading & masking."""
from __future__ import annotations

import json
from pathlib import Path

from quant.production.config import (
    ProductionConfig,
    load_config_from_env,
    load_config_from_file,
)


def test_defaults_are_development_friendly():
    cfg = ProductionConfig()
    assert cfg.environment == "development"
    assert cfg.enable_backtesting is True
    assert cfg.api.port == 8000


def test_load_config_from_env_overrides(caplog=None, monkeypatch=None):
    import os

    saved = {k: os.environ.pop(k, None) for k in [
        "DB_HOST", "DB_PORT", "API_PORT", "CORS_ORIGINS",
        "QUANT_API_KEY", "SECRET_KEY", "REQUIRE_AUTH", "ENVIRONMENT",
        "DEBUG", "LOG_LEVEL",
    ]}
    try:
        os.environ.update({
            "DB_HOST": "db.internal",
            "DB_PORT": "6543",
            "API_PORT": "9001",
            "CORS_ORIGINS": "https://a.example.com, https://b.example.com",
            "QUANT_API_KEY": "secret-key-123",
            "SECRET_KEY": "jwt-secret",
            "REQUIRE_AUTH": "false",
            "ENVIRONMENT": "production",
            "DEBUG": "true",
            "LOG_LEVEL": "warning",
        })
        cfg = load_config_from_env(ProductionConfig())
        assert cfg.database.host == "db.internal"
        assert cfg.database.port == 6543
        assert cfg.api.port == 9001
        assert cfg.api.cors_origins == ["https://a.example.com", "https://b.example.com"]
        assert cfg.security.api_key == "secret-key-123"
        assert cfg.security.secret_key == "jwt-secret"
        assert cfg.security.require_auth is False
        assert cfg.environment == "production"
        assert cfg.debug is True
        assert cfg.monitoring.log_level == "WARNING"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_load_config_from_env_require_auth_variants():
    import os

    for raw, expected in [("false", False), ("0", False), ("no", False), ("true", True), ("1", True)]:
        prev = os.environ.pop("REQUIRE_AUTH", None)
        os.environ["REQUIRE_AUTH"] = raw
        try:
            cfg = load_config_from_env(ProductionConfig())
            assert cfg.security.require_auth is expected
        finally:
            os.environ.pop("REQUIRE_AUTH", None)
            if prev is not None:
                os.environ["REQUIRE_AUTH"] = prev


def test_load_config_from_env_allowed_hosts_and_header():
    import os

    saved = {k: os.environ.pop(k, None) for k in ["ALLOWED_HOSTS", "API_KEY_HEADER"]}
    try:
        os.environ["ALLOWED_HOSTS"] = "api.example.com, internal.example.com ,"
        os.environ["API_KEY_HEADER"] = "X-Custom-Key"
        cfg = load_config_from_env(ProductionConfig())
        assert cfg.security.allowed_hosts == ["api.example.com", "internal.example.com"]
        assert cfg.security.api_key_header == "X-Custom-Key"
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_load_config_from_file_applies_sections_and_skips_masked(tmp_path: Path):
    cfg_file = tmp_path / "production.json"
    cfg_file.write_text(json.dumps({
        "environment": "production",
        "debug": True,
        "api": {"port": 8443, "rate_limit": 999, "enable_docs": False},
        "database": {"host": "pg", "port": 5432, "password": "***"},
        "security": {"api_key": "***", "require_auth": True, "allowed_hosts": ["a.example.com"]},
    }))
    cfg = load_config_from_file(cfg_file, ProductionConfig())
    assert cfg.environment == "production"
    assert cfg.debug is True
    assert cfg.api.port == 8443
    assert cfg.api.rate_limit == 999
    assert cfg.api.enable_docs is False
    # Masked placeholder values must not overwrite the real secret.
    assert cfg.database.password == ""
    assert cfg.security.api_key == ""
    assert cfg.security.require_auth is True
    assert cfg.security.allowed_hosts == ["a.example.com"]


def test_load_config_from_missing_file_returns_config_unchanged(tmp_path: Path):
    cfg = ProductionConfig()
    out = load_config_from_file(tmp_path / "nope.json", cfg)
    assert out is cfg
    assert out.api.port == 8000


def test_to_dict_masks_secrets_and_keeps_paths_serializable():
    cfg = ProductionConfig()
    cfg.database.password = "topsecret"
    cfg.security.secret_key = "jwt"
    cfg.monitoring.sentry_dsn = "https://x@y/1"
    d = cfg.to_dict()
    assert d["database"]["password"] == "***"
    assert d["security"]["secret_key"] == "***"
    assert d["monitoring"]["sentry_dsn"] == "***"
    # Storage paths become strings and the structure round-trips through JSON.
    assert isinstance(d["storage"]["data_root"], str)
    json.dumps(d)
