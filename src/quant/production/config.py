"""Production configuration management."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def _mask_url_credentials(raw: str | None) -> str | None:
    """Redact userinfo passwords from connection URLs while preserving host/path."""
    if not raw or "://" not in raw:
        return raw
    try:
        parts = urlsplit(raw)
        if parts.password is None:
            return raw
        host_port = parts.hostname or ""
        if parts.port:
            host_port = f"{host_port}:{parts.port}"
        user_prefix = f"{parts.username}:***" if parts.username else "***"
        return urlunsplit((parts.scheme, f"{user_prefix}@{host_port}", parts.path, parts.query, parts.fragment))
    except Exception:
        return "***"


class MaskedReprMixin:
    """Dataclass mixin providing automatic masking for sensitive fields in repr/str."""
    _SENSITIVE_FIELDS = {"password", "secret_key", "sentry_dsn", "api_key"}
    _URL_SECRET_FIELDS = {"jobstore_url"}

    def __repr__(self) -> str:
        parts = []
        for f in getattr(self, "__dataclass_fields__", {}).values():
            val = getattr(self, f.name)
            if f.name in self._URL_SECRET_FIELDS and isinstance(val, str):
                val_repr = repr(_mask_url_credentials(val))
            elif f.name in self._SENSITIVE_FIELDS:
                val_repr = "'***'" if val else ("''" if isinstance(val, str) else "None")
            else:
                val_repr = repr(val)
            parts.append(f"{f.name}={val_repr}")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def __str__(self) -> str:
        return repr(self)


@dataclass(repr=False)
class DatabaseConfig(MaskedReprMixin):
    """Database configuration."""
    host: str = "localhost"
    port: int = 5432
    database: str = "quant"
    user: str = "quant"
    password: str = ""
    pool_size: int = 10
    max_overflow: int = 20

    @property
    def url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass(repr=False)
class RedisConfig(MaskedReprMixin):
    """Redis configuration."""
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str | None = None
    max_connections: int = 50

    @property
    def url(self) -> str:
        auth = f":{self.password}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


@dataclass
class APIConfig:
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout: int = 30
    max_request_size: int = 10 * 1024 * 1024  # 10MB
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:3000", "http://localhost:8000"])
    rate_limit: int = 100  # requests per minute
    enable_docs: bool = True



@dataclass(repr=False)
class MonitoringConfig(MaskedReprMixin):
    """Monitoring and observability configuration."""
    enable_metrics: bool = True
    metrics_port: int = 9090
    enable_tracing: bool = False
    tracing_sample_rate: float = 0.1
    log_level: str = "INFO"
    log_format: str = "json"
    log_file: str | None = None
    sentry_dsn: str | None = None
    prometheus_multiproc_dir: str | None = None


@dataclass(repr=False)
class SchedulerConfig(MaskedReprMixin):
    """Job scheduler configuration."""
    enabled: bool = True
    timezone: str = "UTC"
    max_concurrent_jobs: int = 10
    job_defaults: dict = field(default_factory=lambda: {
        "coalesce": True,
        "max_instances": 1,
        "misfire_grace_time": 300,
    })
    persistent: bool = True
    jobstore_url: str | None = None


@dataclass
class StorageConfig:
    """Storage configuration."""
    data_root: Path = Path("data")
    raw_root: Path = Path("data/raw")
    processed_root: Path = Path("data/processed")
    cache_root: Path = Path("data/cache")
    reports_root: Path = Path("reports")
    models_root: Path = Path("models")

    def __post_init__(self):
        for path in [self.raw_root, self.processed_root, self.cache_root,
                     self.reports_root, self.models_root]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass(repr=False)
class SecurityConfig(MaskedReprMixin):
    """Security configuration."""
    api_key: str = ""
    secret_key: str = ""
    api_key_header: str = "X-API-Key"
    require_auth: bool = True
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 60
    allowed_hosts: list[str] = field(default_factory=lambda: ["*"])
    ssl_certfile: str | None = None
    ssl_keyfile: str | None = None


@dataclass
class ProductionConfig:
    """Complete production configuration."""
    environment: str = "development"
    debug: bool = False


    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    api: APIConfig = field(default_factory=APIConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)

    # Feature flags
    enable_backtesting: bool = True
    enable_ml: bool = True
    enable_research: bool = True

    def to_dict(self) -> dict:
        """Convert to dictionary (excluding secrets)."""
        import dataclasses

        def convert(obj):
            if dataclasses.is_dataclass(obj):
                result = {}
                for f in dataclasses.fields(obj):
                    value = getattr(obj, f.name)
                    if f.name in ('password', 'secret_key', 'sentry_dsn', 'api_key'):
                        result[f.name] = "***"
                    elif f.name == 'jobstore_url':
                        result[f.name] = _mask_url_credentials(value) if isinstance(value, str) else None
                    elif isinstance(value, Path):
                        result[f.name] = str(value)
                    else:
                        result[f.name] = convert(value)
                return result
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            else:
                return obj

        res = convert(self)
        return dict(res) if isinstance(res, dict) else {}


    def save(self, path: Path) -> None:
        """Save configuration to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def load_config_from_env(config: ProductionConfig) -> ProductionConfig:
    """Override config with environment variables."""
    # Database
    if db_host := os.getenv("DB_HOST"):
        config.database.host = db_host
    if db_port := os.getenv("DB_PORT"):
        config.database.port = int(db_port)
    if db_name := os.getenv("DB_NAME"):
        config.database.database = db_name
    if db_user := os.getenv("DB_USER"):
        config.database.user = db_user
    if db_pass := os.getenv("DB_PASSWORD"):
        config.database.password = db_pass

    # Redis
    if redis_host := os.getenv("REDIS_HOST"):
        config.redis.host = redis_host
    if redis_port := os.getenv("REDIS_PORT"):
        config.redis.port = int(redis_port)

    # API
    if api_port := os.getenv("API_PORT"):
        config.api.port = int(api_port)
    if api_host := os.getenv("API_HOST"):
        config.api.host = api_host
    if cors_origins := os.getenv("CORS_ORIGINS"):
        config.api.cors_origins = [s.strip() for s in cors_origins.split(",") if s.strip()]

    # Security
    if api_key := (os.getenv("QUANT_API_KEY") or os.getenv("API_KEY")):
        config.security.api_key = api_key
    if secret_key := os.getenv("SECRET_KEY"):
        config.security.secret_key = secret_key
    if req_auth := os.getenv("REQUIRE_AUTH"):
        config.security.require_auth = req_auth.lower() not in ("false", "0", "no", "off")
    if allowed_hosts := os.getenv("ALLOWED_HOSTS"):
        config.security.allowed_hosts = [s.strip() for s in allowed_hosts.split(",") if s.strip()]
    if api_key_header := os.getenv("API_KEY_HEADER"):
        config.security.api_key_header = api_key_header
    if sentry_dsn := os.getenv("SENTRY_DSN"):
        config.monitoring.sentry_dsn = sentry_dsn

    # Environment
    if env := os.getenv("ENVIRONMENT"):
        config.environment = env.strip().lower()
    if debug := os.getenv("DEBUG"):
        config.debug = debug.lower() == "true"

    # Monitoring
    if log_level := os.getenv("LOG_LEVEL"):
        config.monitoring.log_level = log_level.upper()

    return config



def load_config_from_file(path: Path, config: ProductionConfig) -> ProductionConfig:
    """Load configuration from JSON file."""
    if not path.exists():
        return config

    with open(path) as f:
        data = json.load(f)

    # Apply loaded config (simplified - would need recursive merge)
    if "database" in data:
        for k, v in data["database"].items():
            if hasattr(config.database, k) and v != "***":
                setattr(config.database, k, v)

    if "redis" in data:
        for k, v in data["redis"].items():
            if hasattr(config.redis, k) and v != "***":
                setattr(config.redis, k, v)

    if "api" in data:
        for k, v in data["api"].items():
            if hasattr(config.api, k):
                setattr(config.api, k, v)

    if "monitoring" in data:
        for k, v in data["monitoring"].items():
            if hasattr(config.monitoring, k) and v != "***":
                setattr(config.monitoring, k, v)

    if "scheduler" in data:
        for k, v in data["scheduler"].items():
            if hasattr(config.scheduler, k):
                setattr(config.scheduler, k, v)

    if "security" in data:
        for k, v in data["security"].items():
            if hasattr(config.security, k) and v != "***":
                setattr(config.security, k, v)

    if "environment" in data:
        config.environment = str(data["environment"]).strip().lower()
    if "debug" in data:
        config.debug = data["debug"]

    return config


@lru_cache
def get_config() -> ProductionConfig:
    """Get singleton production configuration."""
    config = ProductionConfig()
    config = load_config_from_env(config)

    # Try to load from config file
    config_path = Path("config/production.json")
    if config_path.exists():
        config = load_config_from_file(config_path, config)

    return config


def reset_config_cache() -> None:
    """Reset configuration cache (for testing)."""
    get_config.cache_clear()
