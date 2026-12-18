"""Command line interface for the AegisQuant platform."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from quant.config.loader import load_config

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(help="AegisQuant research platform CLI")

DEFAULT_CONFIG = Path("configs/development.yaml")


@app.command()
def hello() -> None:
    """Simple health check."""
    typer.echo("AegisQuant platform ready.")


@app.command()
def version() -> None:
    """Show platform version and environment details."""
    typer.echo("AegisQuant Research Platform v0.2.0")
    typer.echo("Python: " + sys.version.split()[0])
    typer.echo("Status: Production-Ready")


@app.command()
def show_config(
    config_path: Annotated[Path, typer.Option(help="Path to YAML config")] = DEFAULT_CONFIG
) -> None:
    """Load and display configuration."""
    cfg = load_config(config_path)
    typer.echo(cfg.model_dump_json(indent=2))


@app.command()
def backtest(
    strategy: Annotated[str, typer.Option("--strategy", "-s", help="Strategy name")] = "momentum",
    symbols: Annotated[str, typer.Option("--symbols", help="Comma-separated symbols")] = "NIFTYBEES.NS,BANKBEES.NS",
    start: Annotated[str, typer.Option("--start", help="Start date (YYYY-MM-DD)")] = "2022-01-01",
    end: Annotated[str, typer.Option("--end", help="End date (YYYY-MM-DD)")] = "2023-12-31",
    capital: Annotated[float, typer.Option("--capital", "-c", help="Initial capital")] = 100000.0,
    provider: Annotated[str, typer.Option("--provider", "-p", help="Data provider")] = "mock",
    config_path: Annotated[Path | None, typer.Option("--config", help="Optional YAML config")] = None,
) -> None:
    """Run an automated backtest with statistical significance reporting."""
    from quant.analytics import (
        calculate_dsr,
        calculate_max_drawdown,
        calculate_psr,
        calculate_sharpe,
        calculate_sortino,
    )
    from quant.backtest.engine import BacktestConfig, BacktestEngine
    from quant.data import download_data
    from quant.portfolio.construction import PortfolioConstraints
    from quant.strategies import STRATEGY_REGISTRY, create_strategy

    if config_path is not None:
        app_cfg = load_config(config_path)
        if "initial_capital" in app_cfg.backtest:
            capital = float(app_cfg.backtest["initial_capital"])
        if "name" in app_cfg.strategy and strategy == "momentum":
            strategy = str(app_cfg.strategy["name"])

    sym_list = [s.strip() for s in symbols.split(",") if s.strip()]
    typer.echo(f"Running backtest for '{strategy}' on {sym_list} from {start} to {end}...")

    data = download_data(sym_list, start_date=start, end_date=end, provider=provider)
    strat_inst = create_strategy(strategy)

    bt_config = BacktestConfig(initial_capital=capital, start_date=start, end_date=end)
    bt_config.portfolio_constraints = PortfolioConstraints(
        max_position=1.0,
        max_gross_exposure=1.0,
        max_net_exposure=1.0,
        long_only=True,
    )

    engine = BacktestEngine(bt_config)
    engine.set_strategy(strat_inst)
    results = engine.run(data)

    equity = results.get("equity_curve")
    returns = results.get("returns")
    fills = results.get("fills", [])

    final_val = float(results.get("final_equity", capital))
    tot_ret = float(results.get("total_return", 0.0)) * 100.0
    sharpe = float(calculate_sharpe(returns)) if returns is not None else 0.0
    sortino = float(calculate_sortino(returns)) if returns is not None else 0.0
    max_dd = float(calculate_max_drawdown(equity) * 100.0) if equity is not None else 0.0

    psr_res = calculate_psr(returns, benchmark_sr=0.0) if returns is not None else None
    dsr_res = calculate_dsr(returns, n_trials=len(STRATEGY_REGISTRY)) if returns is not None else None

    typer.echo("--------------------------------------------------")
    typer.echo(f"Final Equity:        ₹{final_val:,.2f}")
    typer.echo(f"Total Return:        {tot_ret:+.2f}%")
    typer.echo(f"Sharpe Ratio:        {sharpe:.2f}")
    typer.echo(f"Sortino Ratio:       {sortino:.2f}")
    typer.echo(f"Max Drawdown:        {max_dd:.2f}%")
    typer.echo(f"Total Fills:         {len(fills)}")
    if psr_res is not None:
        typer.echo(f"Probabilistic Sharpe: {psr_res.psr * 100.0:.1f}%")
    if dsr_res is not None:
        typer.echo(f"Deflated Sharpe:     {dsr_res.dsr * 100.0:.1f}% (Exp Max SR: {dsr_res.expected_max_sharpe:.2f})")
    typer.echo("--------------------------------------------------")


@app.command()
def benchmark(
    seed: Annotated[int, typer.Option("--seed", help="Random seed")] = 42,
    trials: Annotated[int, typer.Option("--trials", help="Number of trials")] = 7,
) -> None:
    """Run benchmark replication script."""
    typer.echo(f"Executing reproducible benchmark (seed={seed}, trials={trials})...")
    cmd = [
        sys.executable,
        "scripts/run_benchmark.py",
        "--seed",
        str(seed),
        "--trials",
        str(trials),
    ]
    subprocess.run(cmd, check=True)


@app.command()
def download(
    symbols: Annotated[str, typer.Option("--symbols", help="Comma-separated NSE/BSE symbols")] = "RELIANCE.NS,TCS.NS,INFY.NS",
    start: Annotated[str, typer.Option("--start", help="Start date")] = "2020-01-01",
    end: Annotated[str, typer.Option("--end", help="End date")] = "2023-12-31",
    provider: Annotated[str, typer.Option("--provider", help="Data provider")] = "mock",
) -> None:
    """Download historical market data."""
    from quant.data import download_data

    sym_list = [s.strip() for s in symbols.split(",") if s.strip()]
    typer.echo(f"Downloading data for {sym_list} via provider '{provider}'...")
    data = download_data(sym_list, start_date=start, end_date=end, provider=provider)
    for sym, df in data.items():
        typer.echo(f"  {sym}: {len(df)} bars ({df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')})")
    typer.echo("Download complete.")


@app.command()
def api(
    host: Annotated[str | None, typer.Option("--host", help="Bind host")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Bind port")] = None,
    workers: Annotated[int | None, typer.Option("--workers", help="Worker processes")] = None,
) -> None:
    """Start the FastAPI REST service."""
    from quant.production.api import run_server

    run_server(host=host, port=port, workers=workers)


@app.command()
def dashboard(
    port: Annotated[int, typer.Option("--port", help="Port to run Streamlit on")] = 8501
) -> None:
    """Launch Streamlit research dashboard."""
    typer.echo(f"Launching AegisQuant Research Dashboard on port {port}...")
    app_file = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    target = str(app_file if app_file.exists() else Path("dashboard/app.py"))
    cmd = [sys.executable, "-m", "streamlit", "run", target, "--server.port", str(port)]
    subprocess.run(cmd)


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    """AegisQuant research platform CLI."""
    if ctx.invoked_subcommand is None:
        typer.echo("=========================================")
        typer.echo("AegisQuant Research Platform v0.2.0")
        typer.echo("=========================================")
        typer.echo("Platform status: Ready.")
        typer.echo("Run 'python -m quant --help' to list available commands.")


def main() -> None:
    app()


if __name__ == "__main__":
    main()


