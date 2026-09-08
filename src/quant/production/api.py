"""FastAPI server for production API."""
from __future__ import annotations

import hmac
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
from pydantic import BaseModel, Field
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
    initial_capital: float = 100000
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
    max_position: float = 1.0
    target_return: float | None = None
    risk_aversion: float = 1.0
    long_only: bool = True


class PortfolioOptimizeResponse(BaseModel):
    weights: dict[str, float]
    expected_annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    status: str


class FactorRiskRequest(BaseModel):
    returns: dict[str, list[float]]
    weights: dict[str, float] | None = None
    n_factors: int = 3


class FactorRiskResponse(BaseModel):
    factor_names: list[str]
    portfolio_factor_exposures: dict[str, float]
    systematic_risk_pct: float
    idiosyncratic_risk_pct: float
    factor_risk_contributions: dict[str, float]
    total_volatility: float


class StressTestRequest(BaseModel):
    portfolio_value: float
    positions: dict[str, float]
    sector_map: dict[str, str] | None = None


class StressScenarioResponse(BaseModel):
    scenario: str
    base_value: float
    stressed_value: float
    pnl: float
    pnl_pct: float


class TripleBarrierRequest(BaseModel):
    prices: list[float]
    timestamps: list[str] | None = None
    pt: float = 2.0
    sl: float = 2.0
    holding_period: int = 20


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
    """Check sliding-window rate limit. Returns (allowed, remaining, reset_seconds)."""
    now = time.time()
    cutoff = now - window_seconds
    with _rate_limit_lock:
        timestamps = [t for t in _rate_limit_records[client_ip] if t > cutoff]
        _rate_limit_records[client_ip] = timestamps
        remaining = max(0, limit - len(timestamps))
        reset_seconds = int(window_seconds - (now - timestamps[0])) if timestamps else int(window_seconds)

        if len(timestamps) >= limit:
            return False, 0, max(1, reset_seconds)

        _rate_limit_records[client_ip].append(now)
        return True, remaining - 1, max(1, reset_seconds)


async def verify_api_key(request: Request) -> None:
    """Verify API key authentication dependency for protected endpoints."""
    config = _app_state.get("config") or get_config()

    # Fail closed if auth is required
    if not config.security.require_auth and config.environment != "production":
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

    if (config.security.require_auth or config.environment == "production") and not config.security.api_key:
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

    if (config.security.require_auth or config.environment == "production") and not config.security.api_key:
        raise RuntimeError(
            "API key authentication must be configured when require_auth=True "
            "(QUANT_API_KEY environment variable missing)"
        )


    if config.environment == "production":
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

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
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

    # Health check endpoints (Unauthenticated)
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        health = _app_state.get("health") or get_health_check()
        result = health.run_checks()
        return HealthResponse(**result)

    @app.get("/health/{check_name}")
    async def health_check_detail(check_name: str):
        """Detailed health check."""
        health = _app_state.get("health") or get_health_check()
        result = health.run_check(check_name)
        return JSONResponse(content=result)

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
            results = engine.run(data)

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

            result = run_ml_experiment(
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
        logger = _app_state.get("logger") or get_logger("api")

        try:
            validate_request_bounds(request.symbols, request.start_date, request.end_date)
            data = download_data(
                symbols=request.symbols,
                start_date=request.start_date,
                end_date=request.end_date,
            )

            model_names = ["linear", "ridge", "rf", "gbr"]
            results = compare_models(
                data=data,
                model_names=model_names,
                task=request.task,
            )

            return {"results": results.to_dict()}

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("model_comparison_failed", error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error, see logs") from e

    # Data endpoints
    @app.post(
        "/api/v1/data/download",
        dependencies=[Depends(verify_api_key)],
    )
    async def download_data_endpoint(request: DataDownloadRequest):
        """Download market data."""
        logger = _app_state.get("logger") or get_logger("api")
        metrics = _app_state.get("metrics") or get_metrics_collector()

        try:
            validate_request_bounds(request.symbols, request.start_date, request.end_date)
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

        except HTTPException:
            raise
        except Exception as e:
            for symbol in request.symbols:
                metrics.record_data_download(request.provider, symbol, "error")
            logger.exception("data_download_failed", error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error, see logs") from e

    @app.get(
        "/api/v1/data/validate/{symbol}",
        dependencies=[Depends(verify_api_key)],
    )
    async def validate_data_endpoint(symbol: str, start_date: str, end_date: str):
        """Validate data quality."""
        logger = _app_state.get("logger") or get_logger("api")

        try:
            validate_request_bounds([symbol], start_date, end_date)
            start = datetime.fromisoformat(start_date)
            end = datetime.fromisoformat(end_date)

            result = validate_data(symbol, start, end)
            return result

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("data_validation_failed", symbol=symbol, error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error, see logs") from e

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
        logger = _app_state.get("logger") or get_logger("api")
        try:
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

            method_str = request.method.lower()
            if method_str in ("hierarchical_risk_parity", "hrp"):
                weights = hierarchical_risk_parity(cov_df, constraints)
            elif method_str in ("minimum_variance", "min_var"):
                weights = minimum_variance(cov_df, constraints)
            elif method_str in ("risk_parity", "rp"):
                weights = risk_parity(cov_df, constraints)
            elif method_str in ("maximum_sharpe", "max_sharpe"):
                weights = maximum_sharpe(exp_ret, cov_df, constraints=constraints)
            elif method_str in ("mean_variance", "mvo"):
                weights = mean_variance(exp_ret, cov_df, risk_aversion=request.risk_aversion, constraints=constraints)
            elif method_str in ("mean_cvar", "cvar"):
                weights = mean_cvar_portfolio(returns_df, constraints=constraints)
            elif method_str in ("maximum_diversification", "mdp"):
                weights = maximum_diversification(cov_df, constraints)
            else:
                weights = equal_weight(pd.Series(1.0, index=returns_df.columns), constraints)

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
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("portfolio_optimization_failed", error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error during optimization") from e

    # Institutional Factor Risk Decomposition Endpoint
    @app.post(
        "/api/v1/risk/factors",
        response_model=FactorRiskResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def factor_risk_endpoint(request: FactorRiskRequest):
        """Statistical PCA factor risk decomposition endpoint."""
        logger = _app_state.get("logger") or get_logger("api")
        try:
            if not request.returns:
                raise HTTPException(status_code=422, detail="Returns matrix cannot be empty")
            returns_df = pd.DataFrame(request.returns)
            if returns_df.empty or returns_df.shape[1] < 2:
                raise HTTPException(status_code=422, detail="Multi-asset returns (>= 2 assets) required")

            if request.weights:
                weights = pd.Series(request.weights)
            else:
                n = returns_df.shape[1]
                weights = pd.Series(1.0 / n, index=returns_df.columns)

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
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("factor_risk_failed", error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error during factor analysis") from e

    # Institutional Stress Testing Endpoint
    @app.post(
        "/api/v1/risk/stress",
        response_model=list[StressScenarioResponse],
        dependencies=[Depends(verify_api_key)],
    )
    async def risk_stress_endpoint(request: StressTestRequest):
        """Multi-scenario stress testing endpoint."""
        logger = _app_state.get("logger") or get_logger("api")
        try:
            from dataclasses import dataclass

            @dataclass
            class _ApiMockPos:
                symbol: str
                market_value: float

            positions = {
                s: _ApiMockPos(symbol=s, market_value=v)
                for s, v in request.positions.items()
            }
            prices = dict.fromkeys(request.positions, 1.0)
            port_values = pd.Series([request.portfolio_value])
            returns = pd.Series([0.001, -0.002, 0.001])

            engine = RiskEngine()
            df = engine.run_stress_tests(
                portfolio_values=port_values,
                returns=returns,
                positions=positions,
                prices=prices,
                sector_map=request.sector_map,
            )

            results: list[StressScenarioResponse] = []
            for _, row in df.iterrows():
                results.append(StressScenarioResponse(
                    scenario=str(row["scenario"]),
                    base_value=float(row["base_value"]),
                    stressed_value=float(row["stressed_value"]),
                    pnl=float(row["pnl"]),
                    pnl_pct=float(row["pnl_pct"]),
                ))
            return results
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("stress_test_failed", error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error during stress testing") from e

    # Institutional Triple-Barrier Labeling Endpoint
    @app.post(
        "/api/v1/ml/labeling/triple-barrier",
        response_model=TripleBarrierResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def triple_barrier_endpoint(request: TripleBarrierRequest):
        """Triple-barrier labeling endpoint."""
        logger = _app_state.get("logger") or get_logger("api")
        try:
            if len(request.prices) < 5:
                raise HTTPException(status_code=422, detail="At least 5 price observations required")

            if request.timestamps and len(request.timestamps) == len(request.prices):
                idx = pd.to_datetime(request.timestamps)
            else:
                idx = pd.date_range("2026-01-01", periods=len(request.prices), freq="D")

            price_series = pd.Series(request.prices, index=idx)
            df = triple_barrier_labeling(
                prices=price_series,
                pt_sl=(request.pt, request.sl),
                holding_period=request.holding_period,
            )

            touches: list[BarrierTouchRecord] = []
            pos_count = 0
            neg_count = 0
            vert_count = 0

            for ev_time, row in df.iterrows():
                lbl = int(row["label"])
                if lbl == 1:
                    pos_count += 1
                elif lbl == -1:
                    neg_count += 1
                else:
                    vert_count += 1

                touches.append(BarrierTouchRecord(
                    event_time=str(ev_time),
                    touch_time=str(row["touch_time"]),
                    touch_return=float(row["touch_return"]),
                    label=lbl,
                ))

            return TripleBarrierResponse(
                touches=touches,
                positive_touches=pos_count,
                negative_touches=neg_count,
                vertical_touches=vert_count,
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("triple_barrier_failed", error=str(e))
            raise HTTPException(status_code=500, detail="Internal server error during labeling") from e

    return app


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    workers: int = 1,
    config: ProductionConfig | None = None,
):
    """Run the API server."""
    import uvicorn

    if config is None:
        config = get_config()

    uvicorn.run(
        "quant.production.api:create_app",
        host=host,
        port=port,
        workers=workers,
        factory=True,
        log_level=config.monitoring.log_level.lower(),
    )


if __name__ == "__main__":
    run_server()

