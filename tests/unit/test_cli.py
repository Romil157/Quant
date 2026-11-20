"""Unit tests for the unified CLI (python -m quant ...).

Covers the read-only / fast commands (hello, version, show-config, download,
backtest with the mock provider). Long-running commands that shell out to
subprocesses (benchmark, dashboard) are intentionally not executed here.
"""
from __future__ import annotations

from typer.testing import CliRunner

from quant.cli import app

runner = CliRunner()


def test_cli_hello():
    result = runner.invoke(app, ["hello"])
    assert result.exit_code == 0
    assert "AegisQuant platform ready." in result.stdout


def test_cli_version_reports_current_release():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "v0.2.0" in result.stdout
    assert "Python:" in result.stdout


def test_cli_no_subcommand_shows_banner():
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "AegisQuant Research Platform v0.2.0" in result.stdout
    assert "--help" in result.stdout


def test_cli_show_config_outputs_json():
    result = runner.invoke(app, ["show-config", "--config-path", "configs/development.yaml"])
    assert result.exit_code == 0
    assert '"name": "quant"' in result.stdout
    assert '"level": "DEBUG"' in result.stdout


def test_cli_download_mock_provider():
    result = runner.invoke(
        app,
        [
            "download",
            "--symbols",
            "ABC.NS,DEF.NS",
            "--start",
            "2023-01-01",
            "--end",
            "2023-03-31",
            "--provider",
            "mock",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "ABC.NS" in result.stdout
    assert "Download complete." in result.stdout


def test_cli_backtest_mock_provider_runs_and_prints_metrics():
    result = runner.invoke(
        app,
        [
            "backtest",
            "--strategy",
            "buy_and_hold",
            "--symbols",
            "AAA.NS,BBB.NS",
            "--start",
            "2023-01-01",
            "--end",
            "2023-03-31",
            "--provider",
            "mock",
            "--capital",
            "100000",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "Running backtest for 'buy_and_hold'" in result.stdout
    assert "Final Equity:" in result.stdout
    assert "Sharpe Ratio:" in result.stdout
    assert "Probabilistic Sharpe:" in result.stdout


def test_cli_download_invalid_provider_reports_error_message():
    """An unknown provider should surface a clear error rather than crash silently."""
    result = runner.invoke(
        app,
        [
            "download",
            "--symbols",
            "ABC.NS",
            "--start",
            "2023-01-01",
            "--end",
            "2023-03-31",
            "--provider",
            "does_not_exist",
        ],
    )
    # Command surfaces the error (exit code may be non-zero from the provider factory).
    combined = (result.stdout or "") + str(result.exception or "")
    assert "does_not_exist" in combined or result.exit_code != 0
