"""Unit tests for structured logging, metrics, and health checks."""
from __future__ import annotations

from quant.production.monitoring import (
    HealthCheck,
    MetricsCollector,
    StructuredLogger,
    configure_logging,
    get_health_check,
    get_logger,
    get_metrics_collector,
    log_context,
)


def test_configure_logging_is_idempotent():
    # Should not raise regardless of structlog availability.
    configure_logging(level="INFO", format="console")
    configure_logging(level="DEBUG", format="json")


def test_logger_emits_without_error():
    logger = get_logger("test")
    assert isinstance(logger, StructuredLogger)
    logger.debug("dbg", x=1)
    logger.info("info_event", foo="bar")
    logger.warning("warn_event")
    logger.error("err_event")
    logger.critical("crit_event")
    logger.exception("exc_event")


def test_logger_context_manager_and_bind():
    logger = get_logger("ctx")
    with logger.context(request_id="abc", component="quant"):
        logger.info("inside_context")
    # bind returns a new logger with context
    bound = logger.bind(user="tester")
    assert bound is not logger
    bound.info("bound_event")


def test_log_context_stackable():
    with log_context(request_id="req-1", path="/x"), log_context(path="/y"):
        get_logger("stack").info("nested")


def test_health_check_reports_aggregate_status():
    hc = HealthCheck()
    hc.register("ok", lambda: True)
    hc.register("bad", lambda: False)
    hc.register("boom", lambda: (_ for _ in ()).throw(RuntimeError("nope")))

    result = hc.run_checks()
    assert result["status"] == "unhealthy"
    assert result["checks"]["ok"]["healthy"] is True
    assert result["checks"]["bad"]["healthy"] is False
    assert result["checks"]["boom"]["healthy"] is False
    assert "nope" in result["checks"]["boom"]["error"]
    assert result["uptime_seconds"] >= 0


def test_health_check_individual_lookup():
    hc = HealthCheck()
    hc.register("db", lambda: True)
    assert hc.run_check("db")["healthy"] is True
    missing = hc.run_check("missing")
    assert missing["healthy"] is False
    assert missing["error"] == "Check not found"


def test_health_check_all_healthy():
    hc = HealthCheck()
    hc.register("a", lambda: True)
    hc.register("b", lambda: True)
    assert hc.run_checks()["status"] == "healthy"


def test_metrics_collector_records_without_error():
    mc = MetricsCollector()
    mc.record_request("GET", "/x", 200, 0.01)
    mc.record_backtest("momentum", "success", 0.5)
    mc.record_ml_training("rf", "success", 0.3)
    mc.record_data_download("mock", "A.NS", "success")
    mc.record_error("api", "ValueError")
    mc.set_active_connections(3)
    mc.record_risk_event("drawdown_breach")
    mc.record_job("job-1", "success", 0.2)
    text = mc.get_metrics_text()
    assert isinstance(text, str)


def test_global_singletons_are_stable():
    assert get_logger() is not None
    assert get_metrics_collector() is get_metrics_collector()
    assert get_health_check() is get_health_check()
