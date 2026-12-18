"""FastAPI server for production API."""
from __future__ import annotations

import asyncio
import hmac
import math
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from quant.analytics import (
    calculate_cvar,
    calculate_dsr,
    calculate_max_drawdown,
    calculate_psr,
    calculate_sharpe,
    calculate_sortino,
    calculate_var,
)
from quant.backtest.engine import BacktestConfig, BacktestEngine
from quant.data import download_data, validate_data
from quant.ml import compare_models, run_ml_experiment, triple_barrier_labeling
from quant.portfolio.construction import (
    PortfolioConstraints,
    equal_weight,
    hierarchical_risk_parity,
    maximum_diversification,
    maximum_sharpe,
    mean_cvar_portfolio,
    mean_variance,
    minimum_variance,
    risk_parity,
)
from quant.production.config import ProductionConfig, get_config
from quant.production.monitoring import (
    configure_logging,
    get_health_check,
    get_logger,
    get_metrics_collector,
    log_context,
)
from quant.risk import RiskEngine, StatisticalFactorRiskModel
from quant.strategies import STRATEGY_REGISTRY, create_strategy

# Input bounds constants
MAX_SYMBOLS = 50
MAX_DATE_RANGE_DAYS = 3650  # 10 years
HTTP_422_UNPROCESSABLE = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


def validate_request_bounds(symbols: list[str], start_date_str: str, end_date_str: str) -> None:
    """Validate request size and date range guardrails."""
    if len(symbols) > MAX_SYMBOLS:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE,
            detail=f"Symbol count exceeds maximum limit of {MAX_SYMBOLS}",
        )
    try:
        start = datetime.fromisoformat(start_date_str)
        end = datetime.fromisoformat(end_date_str)
    except ValueError as e:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE,
            detail="Invalid ISO date format for start_date or end_date",
        ) from e
    if start >= end:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE,
            detail="start_date must be earlier than end_date",
        )
    if (end - start).days > MAX_DATE_RANGE_DAYS:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE,
            detail=f"Date range exceeds maximum limit of {MAX_DATE_RANGE_DAYS} days",
        )


# Request/Response models
class BacktestRequest(BaseModel):
    strategy: str
    symbols: list[str]
    start_date: str
    end_date: str
    initial_capital: float = Field(default=100000, gt=0, le=1e11)
    currency: str = "INR"
    trade_type: str = "equity_delivery"
    parameters: dict[str, Any] = Field(default_factory=dict)
    provider: str = "mock"


class BacktestResponse(BaseModel):
    status: str
    results: dict[str, Any] | None = None
    error: str | None = None
    execution_time: float


class MLExperimentRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str = "rf"
    task: str = "regression"
    symbols: list[str]
    start_date: str
    end_date: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    tune: bool = False


class MLExperimentResponse(BaseModel):
    status: str
    results: dict[str, Any] | None = None
    error: str | None = None
    execution_time: float


class DataDownloadRequest(BaseModel):
    symbols: list[str]
    start_date: str
    end_date: str
    provider: str = "mock"


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    uptime_seconds: float
    checks: dict[str, Any]


class PortfolioOptimizeRequest(BaseModel):
    returns: dict[str, list[float]]
    method: str = "hierarchical_risk_parity"
    max_position: float = Field(default=1.0, gt=0.0, le=2.0)
    target_return: float | None = None
    risk_aversion: float = Field(default=1.0, gt=0.0)
    long_only: bool = True

    @field_validator("returns")
    @classmethod
    def _validate_returns_finite(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        if len(v) > MAX_SYMBOLS:
            raise ValueError(f"Asset count cannot exceed {MAX_SYMBOLS}")
        for sym, vals in v.items():
            if len(vals) > 5000:
                raise ValueError(f"Return series for {sym} exceeds 5000 observations")
            if any(not math.isfinite(float(x)) for x in vals):
                raise ValueError(f"Non-finite value in return series for {sym}")
        return v


class PortfolioOptimizeResponse(BaseModel):
    weights: dict[str, float]
    expected_annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    status: str


class FactorRiskRequest(BaseModel):
    returns: dict[str, list[float]]
    weights: dict[str, float] | None = None
    n_factors: int = Field(default=3, ge=1, le=20)

    @field_validator("returns")
    @classmethod
    def _validate_returns_finite(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        for sym, vals in v.items():
            if any(not math.isfinite(float(x)) for x in vals):
                raise ValueError(f"Non-finite value in return series for {sym}")
        return v


class FactorRiskResponse(BaseModel):
    factor_names: list[str]
    portfolio_factor_exposures: dict[str, float]
    systematic_risk_pct: float
    idiosyncratic_risk_pct: float
    factor_risk_contributions: dict[str, float]
    total_volatility: float


class StressTestRequest(BaseModel):
    portfolio_value: float = Field(..., gt=0.0)
    positions: dict[str, float]
    sector_map: dict[str, str] | None = None

    @field_validator("positions")
    @classmethod
    def _validate_positions_finite(cls, v: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(float(x)) for x in v.values()):
            raise ValueError("Position market values must be finite")
        return v


class StressScenarioResponse(BaseModel):
    scenario: str
    base_value: float
    stressed_value: float
    pnl: float
    pnl_pct: float


class TripleBarrierRequest(BaseModel):
    prices: list[float]
    timestamps: list[str] | None = None
    pt: float = Field(default=2.0, gt=0.0)
    sl: float = Field(default=2.0, ge=0.0)
    holding_period: int = Field(default=20, ge=1, le=1000)

    @field_validator("prices")
    @classmethod
    def _validate_prices_positive(cls, v: list[float]) -> list[float]:
        if any((not math.isfinite(float(p))) or p <= 0.0 for p in v):
            raise ValueError("All prices must be finite and strictly positive")
        return v


class BarrierTouchRecord(BaseModel):
    event_time: str
    touch_time: str
    touch_return: float
    label: int


class TripleBarrierResponse(BaseModel):
    touches: list[BarrierTouchRecord]
    positive_touches: int
    negative_touches: int
    vertical_touches: int


# Global state
_app_state: dict[str, Any] = {}

# Simple in-memory sliding window rate limiter
_rate_limit_lock = Lock()
_rate_limit_records: dict[str, list[float]] = defaultdict(list)


def reset_rate_limits() -> None:
    """Reset in-memory rate limit records (for testing)."""
    with _rate_limit_lock:
        _rate_limit_records.clear()


def _check_rate_limit(client_ip: str, limit: int, window_seconds: float = 60.0) -> tuple[bool, int, int]:
    """Check sliding-window rate limit with bounded client IP cleanup."""
    now = time.time()
    cutoff = now - window_seconds
    with _rate_limit_lock:
        if len(_rate_limit_records) > 1024:
            stale_ips = [ip for ip, ts in _rate_limit_records.items() if not ts or max(ts) <= cutoff]
            for ip in stale_ips:
                del _rate_limit_records[ip]
        timestamps = [t for t in _rate_limit_records.get(client_ip, []) if t > cutoff]
        if timestamps:
            _rate_limit_records[client_ip] = timestamps
        else:
            _rate_limit_records.pop(client_ip, None)
        remaining = max(0, limit - len(timestamps))
        reset_seconds = int(window_seconds - (now - timestamps[0])) if timestamps else int(window_seconds)

        if len(timestamps) >= limit:
            return False, 0, max(1, reset_seconds)

        _rate_limit_records.setdefault(client_ip, []).append(now)
        return True, remaining - 1, max(1, reset_seconds)


async def verify_api_key(request: Request) -> None:
    """Verify API key authentication dependency for protected endpoints."""
    config = _app_state.get("config") or get_config()
    is_prod = str(config.environment).strip().lower() == "production"

    # Fail closed if auth is required or running in production
    if not config.security.require_auth and not is_prod:
        return  # Auth explicitly disabled for local development

    expected_key = config.security.api_key
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server configuration error: authentication is enabled but API key is unset",
        )

    header_name = config.security.api_key_header
    provided_key = request.headers.get(header_name)
    if not provided_key or not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API Key",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    config = get_config()

    is_prod = str(config.environment).strip().lower() == "production"
    if (config.security.require_auth or is_prod) and not config.security.api_key:
        raise RuntimeError(
            "API key authentication must be configured when require_auth=True "
            "(QUANT_API_KEY environment variable missing)"
        )

    # Configure logging
    configure_logging(
        level=config.monitoring.log_level,
        format=config.monitoring.log_format,
        log_file=Path(config.monitoring.log_file) if config.monitoring.log_file else None,
    )

    logger = get_logger("api")
    logger.info("api_starting", environment=config.environment)

    if not config.security.api_key and not config.security.require_auth:
        logger.warning(
            "api_key_auth_disabled",
            environment=config.environment,
            message="API Key authentication is explicitly disabled (require_auth=False)",
        )

    # Initialize metrics
    metrics = get_metrics_collector()

    # Initialize health checks
    health = get_health_check()
    health.register("database", lambda: True)  # Placeholder
    health.register("redis", lambda: True)      # Placeholder
    health.register("storage", lambda: True)    # Placeholder

    _app_state["logger"] = logger
    _app_state["metrics"] = metrics
    _app_state["health"] = health
    _app_state["config"] = config

    logger.info("api_started", port=config.api.port)

    yield

    logger.info("api_shutting_down")


def create_app(config: ProductionConfig | None = None) -> FastAPI:
    """Create FastAPI application."""
    if config is None:
        config = get_config()

    _app_state["config"] = config
    is_prod = str(config.environment).strip().lower() == "production"

    if (config.security.require_auth or is_prod) and not config.security.api_key:
        raise RuntimeError(
            "API key authentication must be configured when require_auth=True "
            "(QUANT_API_KEY environment variable missing)"
        )

    if is_prod:
        if not config.security.allowed_hosts or "*" in config.security.allowed_hosts:
            raise ValueError("SecurityConfig.allowed_hosts must be explicitly configured in production (cannot contain wildcard '*')")
        if not config.api.cors_origins or "*" in config.api.cors_origins:
            raise ValueError("APIConfig.cors_origins must be explicitly configured (non-empty and no wildcard '*') when allow_credentials=True in production environment.")

    app = FastAPI(
        title="AegisQuant Platform API",
        description="AegisQuant quantitative research, backtesting, and execution platform",
        version="0.2.0",
        lifespan=lifespan,
        docs_url="/docs" if config.api.enable_docs else None,
        redoc_url="/redoc" if config.api.enable_docs else None,
    )

    # Trusted Host Middleware
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=config.security.allowed_hosts,
    )

    # Global Exception Handlers (Prevent stack trace / internal detail leakage)
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        request_id = getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or uuid.uuid4().hex
        headers = dict(exc.headers or {})
        headers["X-Request-ID"] = request_id
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "request_id": request_id,
                "status_code": exc.status_code,
            },
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or uuid.uuid4().hex
        logger = _app_state.get("logger") or get_logger("api")
        metrics = _app_state.get("metrics") or get_metrics_collector()
        metrics.record_error("api", type(exc).__name__)
        logger.exception("unhandled_server_error", request_id=request_id, path=request.url.path, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal server error, see logs",
                "request_id": request_id,
                "status_code": 500,
            },
            headers={"X-Request-ID": request_id},
        )

    # Rate Limiting & Security Headers & Request Logging Middleware
    @app.middleware("http")
    async def full_pipeline_middleware(request: Request, call_next):
        logger = _app_state.get("logger") or get_logger("api")
        metrics = _app_state.get("metrics") or get_metrics_collector()

        start_time = time.time()
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id

        content_len_hdr = request.headers.get("content-length")
        if content_len_hdr:
            try:
                if int(content_len_hdr) > config.api.max_request_size:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE if hasattr(status, "HTTP_413_CONTENT_TOO_LARGE") else 413,
                        content={"detail": "Request payload exceeds max_request_size", "request_id": request_id, "status_code": 413},
                        headers={"X-Request-ID": request_id},
                    )
            except ValueError:
                pass

        # Rate limiting check
        client_ip = request.client.host if request.client else "127.0.0.1"
        rate_limit = config.api.rate_limit
        allowed, remaining, reset_secs = _check_rate_limit(client_ip, rate_limit)

        if not allowed:
            duration = time.time() - start_time
            metrics.record_error("api", "RateLimitExceeded")
            logger.warning("rate_limit_exceeded", client_ip=client_ip, path=request.url.path)
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "detail": "Rate limit exceeded. Try again later.",
                    "request_id": request_id,
                    "status_code": 429,
                },
                headers={
                    "X-Request-ID": request_id,
                    "X-RateLimit-Limit": str(rate_limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_secs),
                },
            )

        with log_context(request_id=request_id, method=request.method, path=request.url.path):
            try:
                response = await call_next(request)
                duration = time.time() - start_time

                metrics.record_request(
                    method=request.method,
                    endpoint=request.url.path,
                    status=response.status_code,
                    duration=duration,
                )

                logger.info(
                    "request_completed",
                    method=request.method,
                    path=request.url.path,
                    status=response.status_code,
                    duration=duration,
                )

                # Set Security Headers
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Content-Type-Options"] = "nosniff"
                response.headers["X-Frame-Options"] = "DENY"
                response.headers["X-XSS-Protection"] = "1; mode=block"
                response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
                response.headers["X-RateLimit-Limit"] = str(rate_limit)
                response.headers["X-RateLimit-Remaining"] = str(remaining)
                response.headers["X-RateLimit-Reset"] = str(reset_secs)

                return response

            except Exception as e:
                duration = time.time() - start_time
                metrics.record_error("api", type(e).__name__)
                logger.exception("request_failed", error=str(e), request_id=request_id)
                return JSONResponse(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content={
                        "detail": "Internal server error, see logs",
                        "request_id": request_id,
                        "status_code": 500,
                    },
                    headers={"X-Request-ID": request_id},
                )

    # Registered AFTER rate-limiter middleware so CORS runs outermost (applies to 429/413 too)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health check endpoints (Unauthenticated)
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint (sanitizes internal error strings)."""
        health = _app_state.get("health") or get_health_check()
        result = health.run_checks()
        sanitized_checks = {
            k: {
                "healthy": bool(v.get("healthy", False)),
                "error": "Check execution failed" if v.get("error") else None,
            }
            for k, v in result.get("checks", {}).items()
        }
        return HealthResponse(
            status=result["status"],
            timestamp=result["timestamp"],
            uptime_seconds=result["uptime_seconds"],
            checks=sanitized_checks,
        )

    @app.get("/health/{check_name}")
    async def health_check_detail(check_name: str):
        """Detailed health check (sanitizes internal error strings)."""
        health = _app_state.get("health") or get_health_check()
        result = health.run_check(check_name)
        err = result.get("error")
        safe_err = "Check not found" if err == "Check not found" else ("Check execution failed" if err else None)
        return JSONResponse(content={"healthy": bool(result.get("healthy", False)), "error": safe_err})

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics_endpoint():
        """Prometheus metrics endpoint."""
        metrics = _app_state.get("metrics") or get_metrics_collector()
        return metrics.get_metrics_text()

    @app.get("/ready")
    async def readiness():
        """Readiness probe."""
        return {"status": "ready"}

    @app.get("/live")
    async def liveness():
        """Liveness probe."""
        return {"status": "alive"}

    # Protected Backtest endpoints
    @app.post(
        "/api/v1/backtest",
        response_model=BacktestResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def run_backtest(request: BacktestRequest, background_tasks: BackgroundTasks):
        """Run a backtest."""
        logger = _app_state.get("logger") or get_logger("api")
        metrics = _app_state.get("metrics") or get_metrics_collector()

        start_time = time.time()

        try:
            validate_request_bounds(request.symbols, request.start_date, request.end_date)
            logger.info("backtest_started", strategy=request.strategy, symbols=request.symbols)

            start_date = datetime.fromisoformat(request.start_date)
            end_date = datetime.fromisoformat(request.end_date)

            # Download data
            data = download_data(
                symbols=request.symbols,
                start_date=request.start_date,
                end_date=request.end_date,
                provider=request.provider,
            )

            # Validate
            for symbol in request.symbols:
                validation = validate_data(symbol, start_date, end_date)
                if not validation["valid"]:
                    logger.warning("data_validation_failed", symbol=symbol, issues=validation["issues"])

            bt_config = BacktestConfig(
                initial_capital=request.initial_capital,
                start_date=request.start_date,
                end_date=request.end_date,
            )
            bt_config.portfolio_constraints = PortfolioConstraints(
                max_position=1.0,
                max_gross_exposure=1.0,
                max_net_exposure=1.0,
                long_only=True,
            )

            if request.strategy not in STRATEGY_REGISTRY:
                valid = ", ".join(sorted(STRATEGY_REGISTRY))
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unknown strategy {request.strategy!r}. Valid: {valid}",
                )

            import inspect

            sig = inspect.signature(STRATEGY_REGISTRY[request.strategy].__init__)
            accepted = {
                n for n, p in sig.parameters.items()
                if n != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            }
            filtered_params = {k: v for k, v in request.parameters.items() if k in accepted}

            try:
                strategy = create_strategy(request.strategy, **filtered_params)
            except TypeError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Strategy {request.strategy!r} rejected parameters: {e}",
                ) from e

            engine = BacktestEngine(bt_config)
            engine.set_strategy(strategy)
            results = await asyncio.to_thread(engine.run, data)

            equity_curve = results.get("equity_curve")
            returns = results.get("returns")

            results_payload = {
                "final_equity": float(results.get("final_equity", request.initial_capital)),
                "total_return": float(results.get("total_return", 0.0)),
                "max_drawdown_hit": bool(results.get("max_drawdown_hit", False)),
                "num_orders": len(results.get("orders", [])),
                "num_fills": len(results.get("fills", [])),
            }

            if returns is not None and len(returns) > 1:
                sharpe = calculate_sharpe(returns)
                sortino = calculate_sortino(returns)
                ann_vol = float(returns.std() * (252 ** 0.5))
                max_dd = calculate_max_drawdown(equity_curve) if equity_curve is not None else 0.0
                psr_res = calculate_psr(returns, benchmark_sr=0.0)
                dsr_res = calculate_dsr(returns, n_trials=len(STRATEGY_REGISTRY))

                results_payload.update({
                    "sharpe_ratio": float(sharpe),
                    "sortino_ratio": float(sortino),
                    "annual_volatility": float(ann_vol),
                    "max_drawdown": float(max_dd),
                    "var_95": float(calculate_var(returns, confidence=0.95)),
                    "cvar_95": float(calculate_cvar(returns, confidence=0.95)),
                    "psr": float(psr_res.psr),
                    "dsr": float(dsr_res.dsr),
                    "expected_max_sharpe": float(dsr_res.expected_max_sharpe),
                })

            duration = time.time() - start_time
            metrics.record_backtest(request.strategy, "success", duration)
            logger.info("backtest_completed", strategy=request.strategy, duration=duration)

            return BacktestResponse(
                status="success",
                results=results_payload,
                execution_time=duration,
            )

        except HTTPException:
            raise
        except Exception as e:
            duration = time.time() - start_time
            metrics.record_backtest(request.strategy, "error", duration)
            metrics.record_error("backtest", type(e).__name__)
            logger.exception("backtest_failed", strategy=request.strategy, error=str(e))

            return BacktestResponse(
                status="error",
                error="Internal server error, see logs",
                execution_time=duration,
            )

    @app.post(
        "/api/v1/ml/experiment",
        response_model=MLExperimentResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def run_ml_experiment_endpoint(request: MLExperimentRequest):
        """Run ML experiment."""
        logger = _app_state.get("logger") or get_logger("api")
        metrics = _app_state.get("metrics") or get_metrics_collector()

        start_time = time.time()

        try:
            validate_request_bounds(request.symbols, request.start_date, request.end_date)
            logger.info("ml_experiment_started", model=request.model_name, symbols=request.symbols)

            data = download_data(
                symbols=request.symbols,
                start_date=request.start_date,
                end_date=request.end_date,
            )

            result = await asyncio.to_thread(
                run_ml_experiment,
                data=data,
                model_name=request.model_name,
                task=request.task,
                tune=request.tune,
            )

            duration = time.time() - start_time
            metrics.record_ml_training(request.model_name, "success", duration)
            logger.info("ml_experiment_completed", model=request.model_name, duration=duration)

            return MLExperimentResponse(
                status="success",
                results={
                    "test_metrics": result.test_metrics,
                    "cv_summary": {
                        "mean_test_score": result.cv_summary.mean_test_score,
                        "std_test_score": result.cv_summary.std_test_score,
                    } if result.cv_summary else None,
                    "feature_importance": result.feature_importance.to_dict(),
                },
                execution_time=duration,
            )

        except HTTPException:
            raise
        except Exception as e:
            duration = time.time() - start_time
            metrics.record_ml_training(request.model_name, "error", duration)
            metrics.record_error("ml", type(e).__name__)
            logger.exception("ml_experiment_failed", model=request.model_name, error=str(e))

            return MLExperimentResponse(
                status="error",
                error="Internal server error, see logs",
                execution_time=duration,
            )

    @app.post(
        "/api/v1/ml/compare",
        dependencies=[Depends(verify_api_key)],
    )
    async def compare_models_endpoint(request: MLExperimentRequest):
        """Compare multiple models."""
        validate_request_bounds(request.symbols, request.start_date, request.end_date)
        data = download_data(
            symbols=request.symbols,
            start_date=request.start_date,
            end_date=request.end_date,
        )
        model_names = ["linear", "ridge", "rf", "gbr"]
        results = await asyncio.to_thread(
            compare_models,
            data=data,
            model_names=model_names,
            task=request.task,
        )
        return {"results": results.to_dict()}

    # Data endpoints
    @app.post(
        "/api/v1/data/download",
        dependencies=[Depends(verify_api_key)],
    )
    async def download_data_endpoint(request: DataDownloadRequest):
        """Download market data."""
        metrics = _app_state.get("metrics") or get_metrics_collector()
        validate_request_bounds(request.symbols, request.start_date, request.end_date)
        try:
            data = download_data(
                symbols=request.symbols,
                start_date=request.start_date,
                end_date=request.end_date,
                provider=request.provider,
            )
            for symbol in request.symbols:
                metrics.record_data_download(request.provider, symbol, "success")
            return {
                "status": "success",
                "symbols": list(data.keys()),
                "date_range": f"{request.start_date} to {request.end_date}",
            }
        except Exception:
            for symbol in request.symbols:
                metrics.record_data_download(request.provider, symbol, "error")
            raise

    @app.get(
        "/api/v1/data/validate/{symbol}",
        dependencies=[Depends(verify_api_key)],
    )
    async def validate_data_endpoint(symbol: str, start_date: str, end_date: str):
        """Validate data quality."""
        validate_request_bounds([symbol], start_date, end_date)
        return validate_data(symbol, datetime.fromisoformat(start_date), datetime.fromisoformat(end_date))

    # Config endpoint
    @app.get(
        "/api/v1/config",
        dependencies=[Depends(verify_api_key)],
    )
    async def get_config_endpoint():
        """Get current configuration (sanitized)."""
        config = _app_state.get("config") or get_config()
        return config.to_dict()

    # Institutional Portfolio Optimization Endpoint
    @app.post(
        "/api/v1/portfolio/optimize",
        response_model=PortfolioOptimizeResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def optimize_portfolio_endpoint(request: PortfolioOptimizeRequest):
        """Institutional portfolio optimization endpoint."""
        if not request.returns:
            raise HTTPException(status_code=422, detail="Returns matrix cannot be empty")
        returns_df = pd.DataFrame(request.returns)
        if returns_df.empty or returns_df.shape[1] < 1:
            raise HTTPException(status_code=422, detail="Valid asset returns required")

        constraints = PortfolioConstraints(
            max_position=request.max_position,
            long_only=request.long_only,
            target_return=request.target_return,
            risk_aversion=request.risk_aversion,
        )
        cov_df = returns_df.cov()
        exp_ret = returns_df.mean() * 252

        method_map = {
            "hierarchical_risk_parity": lambda: hierarchical_risk_parity(cov_df, constraints),
            "hrp": lambda: hierarchical_risk_parity(cov_df, constraints),
            "minimum_variance": lambda: minimum_variance(cov_df, constraints),
            "min_var": lambda: minimum_variance(cov_df, constraints),
            "risk_parity": lambda: risk_parity(cov_df, constraints),
            "rp": lambda: risk_parity(cov_df, constraints),
            "maximum_sharpe": lambda: maximum_sharpe(exp_ret, cov_df, constraints=constraints),
            "max_sharpe": lambda: maximum_sharpe(exp_ret, cov_df, constraints=constraints),
            "mean_variance": lambda: mean_variance(exp_ret, cov_df, risk_aversion=request.risk_aversion, constraints=constraints),
            "mvo": lambda: mean_variance(exp_ret, cov_df, risk_aversion=request.risk_aversion, constraints=constraints),
            "mean_cvar": lambda: mean_cvar_portfolio(returns_df, constraints=constraints),
            "cvar": lambda: mean_cvar_portfolio(returns_df, constraints=constraints),
            "maximum_diversification": lambda: maximum_diversification(cov_df, constraints),
            "mdp": lambda: maximum_diversification(cov_df, constraints),
        }
        alloc_fn = method_map.get(request.method.lower())
        weights = alloc_fn() if alloc_fn else equal_weight(pd.Series(1.0, index=returns_df.columns), constraints)

        w_vec = weights.to_numpy()
        cov_mat = cov_df.to_numpy()
        port_ret = float(w_vec @ exp_ret.to_numpy())
        port_vol = float(np.sqrt(max(1e-12, float(w_vec @ cov_mat @ w_vec))) * np.sqrt(252))
        sr = float(port_ret / port_vol) if port_vol > 0 else 0.0

        return PortfolioOptimizeResponse(
            weights=weights.to_dict(),
            expected_annual_return=port_ret,
            annual_volatility=port_vol,
            sharpe_ratio=sr,
            status="success",
        )

    # Institutional Factor Risk Decomposition Endpoint
    @app.post(
        "/api/v1/risk/factors",
        response_model=FactorRiskResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def factor_risk_endpoint(request: FactorRiskRequest):
        """Statistical PCA factor risk decomposition endpoint."""
        if not request.returns:
            raise HTTPException(status_code=422, detail="Returns matrix cannot be empty")
        returns_df = pd.DataFrame(request.returns)
        if returns_df.empty or returns_df.shape[1] < 2:
            raise HTTPException(status_code=422, detail="Multi-asset returns (>= 2 assets) required")

        weights = pd.Series(request.weights) if request.weights else pd.Series(1.0 / returns_df.shape[1], index=returns_df.columns)
        model = StatisticalFactorRiskModel(n_factors=request.n_factors)
        model.fit(returns_df)
        res = model.decompose_risk(weights)

        return FactorRiskResponse(
            factor_names=model.factor_names,
            portfolio_factor_exposures=res.portfolio_factor_exposures.to_dict(),
            systematic_risk_pct=res.systematic_risk_pct,
            idiosyncratic_risk_pct=res.idiosyncratic_risk_pct,
            factor_risk_contributions=res.factor_risk_contributions.to_dict(),
            total_volatility=float(np.sqrt(res.total_variance) * np.sqrt(252)),
        )

    # Institutional Stress Testing Endpoint
    @app.post(
        "/api/v1/risk/stress",
        response_model=list[StressScenarioResponse],
        dependencies=[Depends(verify_api_key)],
    )
    async def risk_stress_endpoint(request: StressTestRequest):
        """Multi-scenario stress testing endpoint."""
        from dataclasses import dataclass

        @dataclass
        class _ApiMockPos:
            symbol: str
            market_value: float

        positions = {s: _ApiMockPos(symbol=s, market_value=v) for s, v in request.positions.items()}
        df = RiskEngine().run_stress_tests(
            portfolio_values=pd.Series([request.portfolio_value]),
            returns=pd.Series([0.001, -0.002, 0.001]),
            positions=positions,
            prices=dict.fromkeys(request.positions, 1.0),
            sector_map=request.sector_map,
        )
        return [
            StressScenarioResponse(
                scenario=str(row["scenario"]),
                base_value=float(row["base_value"]),
                stressed_value=float(row["stressed_value"]),
                pnl=float(row["pnl"]),
                pnl_pct=float(row["pnl_pct"]),
            )
            for _, row in df.iterrows()
        ]

    # Institutional Triple-Barrier Labeling Endpoint
    @app.post(
        "/api/v1/ml/labeling/triple-barrier",
        response_model=TripleBarrierResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def triple_barrier_endpoint(request: TripleBarrierRequest):
        """Triple-barrier labeling endpoint."""
        if len(request.prices) < 5:
            raise HTTPException(status_code=422, detail="At least 5 price observations required")

        idx = pd.to_datetime(request.timestamps) if request.timestamps and len(request.timestamps) == len(request.prices) else pd.date_range("2026-01-01", periods=len(request.prices), freq="D")
        df = triple_barrier_labeling(
            prices=pd.Series(request.prices, index=idx),
            pt_sl=(request.pt, request.sl),
            holding_period=request.holding_period,
        )

        touches = [
            BarrierTouchRecord(
                event_time=str(ev_time),
                touch_time=str(row["touch_time"]),
                touch_return=float(row["touch_return"]),
                label=int(row["label"]),
            )
            for ev_time, row in df.iterrows()
        ]
        labels = df["label"].astype(int)
        return TripleBarrierResponse(
            touches=touches,
            positive_touches=int((labels == 1).sum()),
            negative_touches=int((labels == -1).sum()),
            vertical_touches=int((labels == 0).sum()),
        )

    return app


def run_server(
    host: str | None = None,
    port: int | None = None,
    workers: int | None = None,
    config: ProductionConfig | None = None,
):
    """Run the API server."""
    import uvicorn

    if config is None:
        config = get_config()

    uvicorn.run(
        "quant.production.api:create_app",
        host=host or config.api.host,
        port=port or config.api.port,
        workers=workers if workers is not None else config.api.workers,
        factory=True,
        log_level=config.monitoring.log_level.lower(),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run AegisQuant FastAPI server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, workers=args.workers)

