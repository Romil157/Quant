# AegisQuant

**India-only (NSE/BSE) quantitative finance research, backtesting, and execution platform.**

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![Mypy](https://img.shields.io/badge/Mypy-checked-2E5C9D?logo=python&logoColor=white)](https://mypy-lang.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red)](#license)

[Quickstart](#quickstart--installation) · [Architecture](#system-architecture) · [CLI & Dashboard](#usage-interfaces) · [REST API & Docker](#production-rest-api--docker) · [Indian Cost Model](#execution-engine--indian-statutory-cost-stack) · [Benchmarks](#empirical-benchmarks--statistical-significance) · [Docs](#testing-quality-assurance--docs)

---

AegisQuant is a strictly simulation-and-research quantitative finance workbench built for Indian capital markets (**NSE / BSE**, base currency **INR**) with Python 3.12+, FastAPI, Pandas, Polars, PyArrow, scikit-learn, and Streamlit. It combines India-native market microstructure modeling (effective-dated STT, stamp duty, True-to-Label NSE/BSE exchange charges, SEBI fees, 18% GST, daily ₹15.34 DP gating, NSE holiday/Muhurat calendars, and circuit breaker halts) with KKT convex portfolio optimization, purged walk-forward ML, statistical significance testing (PSR, DSR, Circular Block Bootstrap), and an immutable SQLite experiment registry.

> [!NOTE]
> Backtesting, portfolio analytics, and paper trading are strictly simulated research workflows (`LiveTradingProhibitedError` blocks real-money broker order routing). The local Streamlit workbench (`dashboard/app.py`) persists run configurations, SHA-256 data/artifact fingerprints, and downloadable reports in SQLite (`reports/experiments.db`) and `reports/runs/`.

## Core Pillars

| Pillar | What It Solves | Key Modules |
| :--- | :--- | :--- |
| **India-Native Microstructure** | Eliminates unrealistic flat-bps assumptions with effective-dated STT (`2023/2024/2026`), stamp duty, True-to-Label NSE/BSE fees, SEBI turnover fees, 18% GST, post-fill daily ₹15.34 DP gating, NSE holidays/Muhurat trading, and 2–20% circuit breaker halts. | `quant.backtest`, `quant.data` |
| **Convex Portfolio Construction** | Monotone-bisection KKT bounded simplex projection alongside HRP, Black-Litterman, Mean-CVaR (HiGHS LP), Equal Risk Parity, Max Diversification, and Ledoit-Wolf / Higham covariance regularization. | `quant.portfolio` |
| **Statistical Rigor** | Guards against backtest overfitting via Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR) across $N$ trials, and Circular Block Bootstrap confidence intervals (`B=500` benchmark / configurable). | `quant.analytics.significance` |
| **Leakage-Free ML (AFML)** | Strictly causal imputation, purged and embargoed `TimeSeriesCV` / CPCV, triple-barrier labeling, meta-labeling, fast fractional differentiation (FFD), online adaptive ensembles, and KS/PSI concept drift monitoring. | `quant.ml` |
| **Multi-Factor Risk & Ops** | PCA/SVD statistical and OLS macro factor risk decomposition, non-double-counting stress propagation, Brinson attribution, fail-closed FastAPI service, and an 8-workspace Streamlit research UI. | `quant.risk`, `quant.production`, `dashboard` |

---

## Quickstart & Installation

### Prerequisites

- Python 3.12+
- Git
- [`uv`](https://docs.astral.sh/uv/) (recommended) or standard `venv`

### 1. Install Dependencies

**Using `uv` (recommended):**

```powershell
git clone https://github.com/Romil157/Quant.git AegisQuant
cd AegisQuant
# Install dev environment (using locked uv.lock)
uv sync --dev
# Optional Yahoo Finance provider:
# uv sync --extra live --dev
```

**Using standard `venv`:**

```powershell
python -m venv .venv
.\.venv\Scripts\activate       # Windows
# source .venv/bin/activate    # Linux / macOS

pip install -e ".[live]"
pip install ruff mypy pytest pytest-cov
```

### 2. Configure Environment (`.env`)

```powershell
Copy-Item .env.example .env    # Windows
# cp .env.example .env         # Linux / macOS
```

### 3. Verify & Run

```powershell
# Inspect active Indian market configuration
uv run python -m quant show-config --config-path configs/backtest.yaml

# Run a backtest on Indian ETF proxies with statutory costs
uv run python -m quant backtest --strategy momentum --symbols NIFTYBEES.NS,BANKBEES.NS,JUNIORBEES.NS --start 2022-01-01 --end 2023-12-31 --capital 100000

# Run the cross-strategy benchmark with DSR correction
uv run python -m quant benchmark --seed 42 --trials 7

# Launch the interactive Streamlit research portal
uv run python -m quant dashboard --port 8501
```

---

## System Architecture

```mermaid
flowchart TB
    H["API Authentication (X-API-Key)"]
    subgraph Data["1. Data Ingestion & Validation"]
        P["Providers: Mock (explicit) | Parquet/DuckDB | NSE Bhavcopy (Legacy/UDiFF) | Yahoo Finance (.NS/.BO)"]
        B["Information-Driven Bars: Volume | Dollar | Tick Imbalance"]
        V["8-Check Validator: OHLC Envelope | Price/Vol Sanity | NSE Calendar & Muhurat | IST T+1"]
        P --> B --> V
    end

    subgraph Alpha["2. Features & Alpha Signals"]
        F["Features: Microstructure | Volatility | Statistical | Technical | Delivery %"]
        S["Strategies: Buy & Hold | Momentum | Mean Reversion | Breakout | MACD | Dual Momentum | Pair Trading"]
        ML["AFML / ML: Purged TimeSeriesCV | Triple-Barrier | Meta-Labeling | FFD | OnlineEnsemble"]
        F --> S
        F --> ML
    end

    subgraph Portfolio["3. Portfolio & Execution"]
        PO["Portfolio: Water-Filling Simplex | HRP | Black-Litterman | Mean-CVaR | Risk Parity"]
        EX["Execution: IndianTradeCostModel (STT/Stamp/GST/DP) | Circuit Breakers | Almgren-Chriss"]
        PO --> EX
    end

    subgraph Outputs["4. Analytics & Interfaces"]
        AN["Analytics & Risk: PSR/DSR | Block Bootstrap | PCA/Macro Factors | Stress Test | Brinson"]
        API["FastAPI REST Server (:8000) — Fail-Closed Auth & Prometheus /metrics"]
        UI["Streamlit Research Portal (:8501) — SQLite & reports/runs/"]
        AN --> API
        AN --> UI
    end

    Data --> Alpha --> Portfolio --> Outputs
```

<details>
<summary>Project Directory Map</summary>

```text
AegisQuant/
|-- .github/workflows/ci.yml       # Multi-platform CI (Ubuntu & Windows, Python 3.12)
|-- benchmarks/                    # Performance benchmarks (e.g. benchmark_polars.py)
|-- configs/                       # Environment YAML configs (development, backtest, paper, research)
|-- dashboard/
|   `-- app.py                     # Streamlit interactive research & backtest portal
|-- data/                          # Raw, processed, cache, and SQLite experiment metadata
|-- docs/                          # Engineering, research standard, look-ahead, drift & ops guides
|-- models/                        # Serialized ML pipelines and model weights
|-- notebooks/                     # Exploratory research notebooks
|-- reports/
|   |-- backtest/                  # Individual backtest execution reports
|   |-- benchmark/                 # Committed baseline benchmark (HTML & JSON)
|   `-- runs/                      # Tracked dashboard run artifacts (equity, returns, fills, JSON)
|-- scripts/                       # Standalone CLI workflows (backtest, benchmark, walk-forward, ML, data)
|-- src/quant/
|   |-- cli.py / __main__.py       # Unified Typer CLI (`python -m quant`)
|   |-- analytics/                 # PSR, DSR, Circular Block Bootstrap, VaR/CVaR, Brinson attribution
|   |-- backtest/                  # Event-driven engine, Indian statutory costs, Almgren-Chriss execution
|   |-- brokers/                   # Broker adapters and base broker interface
|   |-- config/                    # Pydantic schemas with secret masking
|   |-- data/                      # Providers (mock, parquet, bhavcopy, yfinance), 7-point validator, bars
|   |-- features/                  # Microstructure, volatility, statistical, and technical indicators
|   |-- ml/                        # Purged TimeSeriesCV, Triple-Barrier, Meta-Labeling, FFD, OnlineEnsemble
|   |-- paper/                     # Paper trading engine, real-time risk checks, feeds
|   |-- portfolio/                 # Water-filling projection, HRP, Black-Litterman, Mean-CVaR, Risk Parity
|   |-- production/                # FastAPI server, fail-closed auth, rate-limiting, Prometheus metrics
|   |-- research/                  # Walk-forward analysis, SQLite experiment tracker, report generation
|   |-- risk/                      # PCA/SVD & Macro factor risk models, sector stress propagation
|   `-- strategies/                # Built-in strategies, vectorized signals, cross-sectional combinator
|-- tests/                         # Unit and integration test suite
|-- run.bat / run.sh               # Cross-platform interactive & headless launchers
|-- Makefile                       # Developer task runner (test / lint / qa / docker)
|-- Dockerfile / docker-compose.yml
`-- pyproject.toml / uv.lock
```

</details>

---

## Usage Interfaces

### Unified CLI (`python -m quant`)

| Command | Description | Example |
| :--- | :--- | :--- |
| `version` | Display version, Python runtime, and environment status | `uv run python -m quant version` |
| `show-config` | Print active configuration with secrets masked (`***`) | `uv run python -m quant show-config --config-path configs/backtest.yaml` |
| `backtest` | Run event-driven backtest with PSR/DSR scorecard | `uv run python -m quant backtest --strategy momentum --symbols NIFTYBEES.NS,BANKBEES.NS --start 2022-01-01 --end 2023-12-31` |
| `benchmark` | Execute multi-strategy benchmark with DSR correction | `uv run python -m quant benchmark --seed 42 --trials 7` |
| `download` | Ingest market data (`mock`, `yfinance`, `bhavcopy`, `parquet`) | `uv run python -m quant download --symbols NIFTYBEES.NS,BANKBEES.NS --provider mock` |
| `dashboard` | Launch the Streamlit research portal | `uv run python -m quant dashboard --port 8501` |

### Interactive Launchers (`run.bat` / `run.sh`) & `Makefile`

Both `run.bat` (Windows) and `run.sh` (macOS/Linux) resolve `src` on `PYTHONPATH` and auto-detect `uv`, `.venv`, or system Python. Run with no arguments for the 9-option interactive menu, or pass a subcommand directly:

```powershell
.\run.bat cli          # ./run.sh cli        | make cli        — Display sanitized config
.\run.bat test         # ./run.sh test       | make test       — Run pytest suite
.\run.bat lint         # ./run.sh lint       | make lint       — Run Ruff check
.\run.bat benchmark    # ./run.sh benchmark  | make benchmark  — Run cross-strategy benchmark
.\run.bat backtest     # ./run.sh backtest   | make backtest   — Run default backtest
.\run.bat api          # ./run.sh api        | make api        — Start FastAPI server (:8000)
.\run.bat dashboard    # ./run.sh dashboard  | make dashboard  — Start Streamlit portal (:8501)
```

Additional `Makefile` targets include `make qa` (`lint` + `typecheck` + `test`), `make format`, `make cov`, `make test-unit`, `make test-integration`, `make docker-build`, and `make docker-run`.

### Streamlit Research Dashboard

Launch the portal with `uv run python -m quant dashboard --port 8501`:

- **New backtest**: Configure the Indian-market universe, date range, data provider, strategy, portfolio construction, and execution costs. View performance metrics, drawdowns, return distributions, Monte Carlo cones, factor-risk decomposition, and FIFO trade fills.
- **Run history**: Inspect completed and failed runs stored in `data/metadata/experiments.sqlite` and `reports/runs/<run_id>/`, compare up to six completed runs side-by-side, export comparisons to CSV, download run artifacts, or replay a run's settings. Failed data loads or backtests record their error explicitly and never fall back to synthetic results.

### Standalone Workflow Scripts

| Script | Purpose |
| :--- | :--- |
| `scripts/download_data.py` | Download market data directly to local cache |
| `scripts/validate_data.py` | Run the 7-point data quality audit against the NSE calendar |
| `scripts/run_backtest.py` | Execute single-strategy or `--walk-forward` backtest with HTML report export |
| `scripts/run_benchmark.py` | Run the cross-strategy benchmark suite (`official_benchmark_report`) |
| `scripts/run_research.py` | Run SQLite-tracked parameter optimization experiments |
| `scripts/run_walkforward.py` | Execute walk-forward optimization workflows |
| `scripts/run_ml_benchmark.py` | Benchmark ML pipelines across purged time-series folds |
| `scripts/generate_report.py` | Generate standalone HTML/Markdown reports from experiment artifacts |

### End-to-End Python API Example

<details>
<summary>Complete programmatic workflow: data ingestion, constrained backtest, PSR/DSR, and factor risk decomposition</summary>

```python
import pandas as pd
from quant.analytics import (
    calculate_block_bootstrap_ci,
    calculate_cornish_fisher_var,
    calculate_cvar,
    calculate_dsr,
    calculate_max_drawdown,
    calculate_psr,
    calculate_sharpe,
    calculate_sortino,
)
from quant.backtest.engine import BacktestConfig, BacktestEngine
from quant.data import download_data
from quant.portfolio.construction import PortfolioConstraints
from quant.risk.factors import StatisticalFactorRiskModel
from quant.strategies import create_strategy

# 1. Ingest multi-asset Indian ETF data
symbols = ["NIFTYBEES.NS", "BANKBEES.NS", "JUNIORBEES.NS"]
data = download_data(symbols, start_date="2022-01-01", end_date="2023-12-31", provider="mock")

# 2. Configure strategy & backtest with bounded simplex constraints
strategy = create_strategy("momentum", lookback=63, top_n=2, rebalance_freq=21)
config = BacktestConfig(
    initial_capital=100_000.0,
    borrow_fee_bps=50.0,
    cash_interest_bps=150.0,
    margin_interest_bps=450.0,
)
config.portfolio_constraints = PortfolioConstraints(
    max_position=1.0,
    max_gross_exposure=1.0,
    max_net_exposure=1.0,
    long_only=True,
)

# 3. Run backtest
engine = BacktestEngine(config)
engine.set_strategy(strategy)
results = engine.run(data)

equity, returns = results["equity_curve"], results["returns"]

# 4. Analytics, statistical significance & factor risk decomposition
sharpe = calculate_sharpe(returns)
psr_res = calculate_psr(returns, benchmark_sr=0.0)
dsr_res = calculate_dsr(returns, n_trials=7)
sharpe_ci = calculate_block_bootstrap_ci(returns, block_length=20, n_bootstraps=1000)["sharpe"]

close_prices = pd.DataFrame({s: data[s]["close"] for s in symbols}).dropna()
factor_model = StatisticalFactorRiskModel(n_factors=2).fit(close_prices.pct_change().dropna())
decomp = factor_model.decompose_risk(pd.Series(1.0 / len(symbols), index=symbols))

print(f"Final Equity:   ₹{results.get('final_equity', 0):,.2f}")
print(f"Sharpe Ratio:   {sharpe:.2f} (95% CI: [{sharpe_ci.lower_ci:.2f}, {sharpe_ci.upper_ci:.2f}])")
print(f"Sortino / MDD:  {calculate_sortino(returns):.2f} / {calculate_max_drawdown(equity)*100:.2f}%")
print(f"CF-VaR / CVaR:  {calculate_cornish_fisher_var(returns)*100:.2f}% / {calculate_cvar(returns)*100:.2f}%")
print(f"PSR / DSR:      {psr_res.psr*100:.1f}% / {dsr_res.dsr*100:.1f}% (Significant: {dsr_res.is_significant})")
print(f"Factor Risk:    {decomp.systematic_risk_pct:.1f}% systematic, {decomp.idiosyncratic_risk_pct:.1f}% idiosyncratic")
```

</details>

---

## Production REST API & Docker

Start locally (`0.0.0.0:8000`) or via Docker Compose:

```powershell
# Local server
uv run python -m quant.production.api

# Production container (requires QUANT_API_KEY in environment or .env)
docker compose up --build
```

### Security, Hardening & Telemetry

- **Fail-Closed Auth**: When `ENVIRONMENT=production`, startup aborts if `QUANT_API_KEY` is unset. Tokens are verified in constant time via `hmac.compare_digest`.
- **Boundary Sanitization**: Unhandled exceptions are logged internally and returned as `{"error": "Internal server error", "request_id": "<uuid>", "status_code": 500}`.
- **Hardening**: Injects `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection: 1; mode=block`, explicit `ALLOWED_HOSTS` / `CORS_ORIGINS`, and a sliding-window per-client rate limiter (`429 Too Many Requests`).
- **Telemetry**: `/metrics` exports Prometheus counters and histograms (`http_requests_total`, `http_request_duration_seconds`, `backtest_executions_total`, `portfolio_equity_gauge`).

### Endpoints Reference

| Method | Route | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health`, `/health/{check_name}` | Public | System uptime and subsystem health checks |
| `GET` | `/ready`, `/live` | Public | Kubernetes readiness and liveness probes |
| `GET` | `/metrics` | Public | Prometheus text-format scrape endpoint |
| `GET` | `/docs`, `/redoc` | Public | Interactive OpenAPI / Swagger UI |
| `POST` | `/api/v1/backtest` | Protected | Run event-driven backtest with fills, PSR, and DSR |
| `POST` | `/api/v1/portfolio/optimize` | Protected | Optimize weights across 9 models (`hrp`, `black_litterman`, `mean_cvar`, `max_diversification`, etc.) |
| `POST` | `/api/v1/risk/factors` | Protected | PCA/SVD statistical factor decomposition |
| `POST` | `/api/v1/risk/stress` | Protected | Sector and macro stress propagation (`market_shock`, `vol_shock`, `sector_shocks`) |
| `POST` | `/api/v1/ml/experiment` | Protected | Train and evaluate an ML pipeline |
| `POST` | `/api/v1/ml/compare` | Protected | Benchmark multiple ML classifiers/regressors |
| `POST` | `/api/v1/ml/labeling/triple-barrier` | Protected | AFML triple-barrier labeling for supervised ML |
| `POST` | `/api/v1/data/download` | Protected | Ingest and cache market data |
| `GET` | `/api/v1/data/validate/{symbol}` | Protected | Run data quality validation for a symbol |
| `GET` | `/api/v1/config` | Protected | Inspect sanitized configuration (secrets masked) |

<details>
<summary>Sample <code>POST /api/v1/backtest</code> request and response</summary>

```bash
curl -X POST "http://localhost:8000/api/v1/backtest" \
  -H "X-API-Key: <YOUR_QUANT_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "strategy": "momentum",
    "symbols": ["NIFTYBEES.NS", "BANKBEES.NS", "JUNIORBEES.NS"],
    "start_date": "2022-01-01",
    "end_date": "2023-12-31",
    "initial_capital": 100000.0,
    "parameters": {"lookback": 63, "top_n": 2},
    "provider": "mock"
  }'
```

```json
{
  "status": "success",
  "execution_time": 0.428,
  "error": null,
  "results": {
    "final_equity": 118450.20,
    "total_return": 0.1845,
    "sharpe_ratio": 1.32,
    "sortino_ratio": 1.85,
    "annualized_volatility": 0.142,
    "max_drawdown": 0.142,
    "max_drawdown_hit": false,
    "psr": 0.984,
    "dsr": 0.962,
    "expected_max_sharpe": 0.85,
    "num_orders": 42,
    "num_fills": 42
  }
}
```

</details>

---

## Execution Engine & Indian Statutory Cost Stack

### Statutory Cost Schedule (`IndianTradeCostModel`, `v2026.2.0`)

| Cost Component | Equity Delivery | Equity Intraday | Futures | Options (on Premium) |
| :--- | :--- | :--- | :--- | :--- |
| **STT (Buy)** | 0.10% | Nil | Nil | Nil |
| **STT (Sell)** | 0.10% | 0.025% | Effective-dated (`2023/2024/2026`) | Effective-dated (`2023/2024/2026`); intrinsic on exercise |
| **Stamp Duty (Buy Only)** | 0.015% | 0.003% | 0.002% | 0.003% |
| **Exchange Txn (NSE / BSE)** | True-to-Label Oct 2024 (`NSE`/`BSE`) | True-to-Label Oct 2024 (`NSE`/`BSE`) | True-to-Label Oct 2024 (`NSE`/`BSE`) | True-to-Label Oct 2024 (`NSE`/`BSE`) |
| **SEBI Turnover Fee** | ₹10 / crore | ₹10 / crore | ₹10 / crore | ₹10 / crore |
| **GST** | 18% on `(Brokerage + Txn + SEBI + DP)` | 18% on `(Brokerage + Txn + SEBI)` | 18% on `(Brokerage + Txn + SEBI)` | 18% on `(Brokerage + Txn + SEBI)` |
| **DP Charge (Sell Delivery)** | ₹15.34 / scrip / sell day | Nil | Nil | Nil |
| **Brokerage** | ₹0 default (configurable) | Min(₹20, 0.03%) | Min(₹20, 0.03%) | Flat ₹20 / order |

- **Nearest-Rupee STT Rounding**: Rounded per trade to the nearest integer rupee per Indian Income Tax / clearing rules.
- **Primary-Source Audit Registry**: Every active rate in `STATUTORY_RATE_METADATA` cites primary regulatory notices; unverified pre-2023 fallback tiers are flagged `verified=False`.
- **Post-Fill Daily DP Gating**: Debits DP charge strictly once per scrip per calendar sell day only after a delivery sell fill succeeds.
- **Microstructure & Halts**: Enforces 2%, 5%, 10%, or 20% circuit breaker price bands, bid-ask spread crossing, linear slippage, square-root market impact ($\Delta P_{\text{impact}} = \text{sign}(Q) \cdot P_{\text{quote}} \cdot \eta \cdot (|Q| / \text{ADV}_{20})^{0.5}$), `AlmgrenChrissExecutor` schedules, OCO bracket orders, and borrow/margin carry accounting.

---

## Portfolio Construction & Optimization

| Model | Formulation / Objective | Notes |
| :--- | :--- | :--- |
| **Equal Weight** | $w_i = 1/n$ | Baseline projected onto bounded simplex |
| **Inverse Volatility** | $w_i \propto \sigma_i^{-1}$ | Rolling realized volatility scaling |
| **Volatility Targeting** | $w = w_{\text{inv\_vol}} \cdot \min(\sigma_{\text{target}} / \sigma_{\text{port}}, 1.5)$ | Dynamic leverage targeting (default 15% vol) |
| **Equal Risk Parity** | $w_i (\Sigma w)_i = w_j (\Sigma w)_j$ | Equal marginal risk contribution (Spinu 2013) |
| **Minimum Variance** | $\min_w w^T \Sigma w$ | Convex QP under box and simplex bounds |
| **Maximum Sharpe** | $\max_w \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}}$ | Bounded SLSQP optimization |
| **Hierarchical Risk Parity (HRP)** | Tree clustering + Recursive Bisection | Avoids covariance inversion (López de Prado 2016) |
| **Black-Litterman** | Bayesian update of $\Pi = \delta \Sigma w_{\text{mkt}}$ | Combines market equilibrium with views $P, Q, \Omega$ |
| **Mean-CVaR** | $\min_{w, \gamma, u} \gamma + \frac{1}{(1-\alpha)S} \sum u_s$ | Rockafellar-Uryasev (2000) LP |
| **Maximum Diversification** | $\max_w \frac{w^T \sigma}{\sqrt{w^T \Sigma w}}$ | Maximizes Diversification Ratio (Choueifaty 2008) |

Covariance matrices are regularized via **Ledoit-Wolf Analytical Shrinkage** and **Higham (1988) Nearest Correlation Matrix Projection**.

<details>
<summary>Bounded Simplex Projection via Water-Filling (exact KKT solution)</summary>

Naive clipping (`np.clip(w, 0, w_max)`) followed by renormalization violates either the full-investment constraint ($\sum w_i = 1$) or the upper bound ($w_i \le w_{\max}$). AegisQuant solves the exact Euclidean projection:

$$\min_{w \in \mathbb{R}^n} \frac{1}{2} \|w - w_0\|_2^2 \quad \text{s.t.} \quad \sum_{i=1}^n w_i = 1, \quad 0 \le w_i \le w_{\max}$$

By KKT optimality, $w_i^* = \text{clip}(w_{0,i} + \theta^*, 0, w_{\max})$, where the Lagrange multiplier $\theta^*$ is found in at most $n$ steps by water-filling over sorted coordinates until $\sum_i \text{clip}(w_{0,i} + \theta^*, 0, w_{\max}) = 1$.

</details>

---

## Empirical Benchmarks & Statistical Significance

Reproducible synthetic-universe benchmark outputs (`mock` provider — explicitly synthetic, non-live baseline) are committed in [`reports/benchmark/official_benchmark_report.html`](./reports/benchmark/official_benchmark_report.html) and [`reports/benchmark/official_benchmark_report.json`](./reports/benchmark/official_benchmark_report.json) (2018-01-01 to 2024-12-31, `NIFTYBEES.NS`, `JUNIORBEES.NS`, `BANKBEES.NS`, `GOLDBEES.NS`, `LIQUIDBEES.NS`; ₹100,000 initial capital; `next_open` execution; statutory Indian delivery costs; `seed=42`; `B=500` Circular Block Bootstrap):

```powershell
uv run python scripts/run_benchmark.py --provider mock --seed 42 --report-name official_benchmark_report
```

| Strategy | Total Return | Sharpe Ratio [95% CI] | Max Drawdown [95% CI] | PSR ($SR^* > 0$) | DSR ($N=7$) | Significance ($\alpha=0.05$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Breakout** | -30.83% | -0.08 [-0.82, 0.73] | 57.8% [32.3%, 87.4%] | 41.3% | 5.6% | Not Sig (`DSR<0.95`) |
| **Buy & Hold** | +44.66% | 0.53 [-0.26, 1.34] | 27.6% [12.6%, 40.9%] | 92.4% | 52.5% | Not Sig (`DSR<0.95`) |
| **Dual Momentum** | +22.59% | 0.24 [-0.47, 0.94] | 42.4% [23.3%, 68.4%] | 74.0% | 23.3% | Not Sig (`DSR<0.95`) |
| **MACD** | -38.95% | -0.18 [-0.92, 0.52] | 59.0% [32.9%, 85.1%] | 31.9% | 3.3% | Not Sig (`DSR<0.95`) |
| **Mean Reversion** | -56.80% | -0.54 [-1.17, 0.12] | 64.9% [33.8%, 84.6%] | 7.4% | 0.2% | Not Sig (`DSR<0.95`) |
| **Momentum** | -26.22% | -0.10 [-0.83, 0.59] | 51.6% [27.5%, 79.5%] | 39.4% | 5.1% | Not Sig (`DSR<0.95`) |
| **Pair Trading** | +49.79% | 0.38 [-0.30, 1.04] | 26.9% [19.9%, 63.5%] | 84.7% | 36.3% | Not Sig (`DSR<0.95`) |

> [!IMPORTANT]
> None of the 7 strategies clear $DSR \ge 0.95$ on synthetic GBM mock returns after correcting for multiple-testing selection bias ($N=7$), `next_open` execution, and Indian statutory delivery costs. Real NSE/BSE research requires validated historical market data (such as local Bhavcopy CSVs or Parquet archives).

- **Probabilistic Sharpe Ratio (PSR)**: Accounts for sample length $T$, skewness $\widehat{\gamma}_3$, and kurtosis $\widehat{\gamma}_4$ against hurdle $SR^*$.
- **Deflated Sharpe Ratio (DSR)**: Adjusts the hurdle to the expected maximum Sharpe under the null across $N$ strategy trials (Bailey & López de Prado 2014).
- **Circular Block Bootstrap**: 500 overlapping 20-day block resamples (`--bootstraps 500`, configurable) preserving serial correlation and volatility clustering for 95% confidence intervals.

---

## Feature Engineering, Data Validation & Strategies

- **Feature Modules (`quant.features`)**: Microstructure (Roll spread, Kyle's lambda, Amihud ratio, Corwin-Schultz spread, OFI), Volatility (Parkinson, Garman-Klass, Yang-Zhang, Rogers-Satchell), Statistical (Ornstein-Uhlenbeck half-life, Hurst exponent, Z-score), Technical (RSI, MACD, Bollinger Bands, ATR, Stochastics), and Information-Driven Bars (`quant.data.bars`: Volume, Dollar, Tick Imbalance).
- **8-Check Data Validation (`quant.data.validation`)**: OHLC envelope integrity, non-negative prices, zero-price flags, non-negative volumes, duplicate timestamps, missing timestamps against NSE calendar & Muhurat sessions, timezone consistency, and outlier return jumps.
- **Built-in Strategies (`quant.strategies`)**: `buy_and_hold`, `momentum`, `mean_reversion`, `breakout`, `macd`, `dual_momentum`, `pair_trading`, plus cross-sectional Z-score blending with Information Coefficient (IC / Rank IC) tracking.

---

## Machine Learning (AFML) & Risk Analytics

- **Purged & Embargoed Cross-Validation (`quant.ml.TimeSeriesCV`)**: Drops overlapping label horizons (purge) and post-validation autocorrelated samples (embargo) to prevent cross-fold leakage.
- **AFML Protocols (`quant.ml`)**: Triple-barrier labeling (`+1`, `-1`, `0`), meta-labeling trade filtering/sizing, and Fast Fractional Differentiation (`fractional.py`) with ADF stationarity search (`find_optimal_d`).
- **Online Ensembles & Drift (`quant.ml.ensemble`)**: Adaptive weighting over Passive-Aggressive SGD and Random Forest learners, monitored via Kolmogorov-Smirnov (KS) tests and Population Stability Index ($PSI > 0.25$ retraining trigger).
- **Factor Risk & Attribution (`quant.risk`, `quant.analytics`)**: `StatisticalFactorRiskModel` (Truncated SVD / PCA), `MacroFactorRiskModel` (OLS), `RiskEngine` dynamic sector stress propagation, Omega/Tail/Gain-to-Pain/Treynor/Information ratios, Cornish-Fisher & Monte Carlo VaR/CVaR (10,000 paths), and Brinson-Fachler attribution.

---

## Configuration, Security & Look-Ahead Audit

### Environment Variables

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `QUANT_API_KEY` | Secret token for protected FastAPI endpoints | Unset (required in production) |
| `API_KEY_HEADER` | HTTP header name for API key auth | `X-API-Key` |
| `REQUIRE_AUTH` | Enforce API authentication | `true` (in `docker-compose.yml`) |
| `ENVIRONMENT` | Runtime profile (`development` / `production`) | `development` |
| `API_HOST` / `API_PORT` | FastAPI network bind address and port | `0.0.0.0` / `8000` |
| `ALLOWED_HOSTS` | Trusted hosts (explicit list required in production) | `localhost,127.0.0.1` |
| `CORS_ORIGINS` | Comma-separated allowed CORS origins | `http://localhost:3000,http://localhost:8000` |
| `LOG_LEVEL` | Log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | `INFO` |

<details>
<summary>View <code>configs/backtest.yaml</code> key portfolio & execution configuration</summary>

```yaml
backtest:
  start: "2018-01-01"
  end: "2024-12-31"
  timeframe: "1d"
  provider: "mock"
  symbols: ["NIFTYBEES.NS", "JUNIORBEES.NS", "BANKBEES.NS"]
  execution_timing: "next_open"
  initial_capital: 1000000
  base_currency: "INR"

portfolio:
  construction: "equal_weight"
  max_position: 0.10
  max_gross_exposure: 1.0
  max_net_exposure: 1.0
  long_only: true

execution:
  use_indian_costs: true
  commission_bps: 2.0
  spread_bps: 1.0
  slippage_bps: 2.0
  circuit_breaker_band_pct: 0.20
```

</details>

### Secrets Redaction & Look-Ahead Audit

- **Secrets Redaction**: Sensitive config fields (`password`, `secret_key`, `api_key`, `sentry_dsn`) are masked as `***` in `__repr__`, `__str__`, JSON serialization, and structured logs.
- **10-Point Look-Ahead Audit**: Every signal and pipeline is audited for point-in-time data `[0, t]`, `t+1` execution lag, in-sample-only scaler fitting, adjusted corporate actions, validation-only hyperparameter tuning, non-leaking OFI/O-U fits, purged CV, no shuffled K-fold, and period-end timestamps. See [`docs/LOOKAHEAD_AUDIT.md`](./docs/LOOKAHEAD_AUDIT.md).

---

## Testing, Quality Assurance & Docs

```powershell
# Full test suite & coverage
uv run pytest
uv run pytest --cov=src/quant --cov-report=term-missing

# Static linting & type checking (or run `make qa`)
uv run ruff check .
uv run mypy src/quant
```

GitHub Actions (`.github/workflows/ci.yml`) runs tests, Ruff, and Mypy across Ubuntu and Windows on every push and pull request.

### Technical Documentation (`docs/`)

- [`docs/AUDIT_REPORT.md`](./docs/AUDIT_REPORT.md) — Formal V2 audit register (`F-001`..`F-029`) and remediation log
- [`docs/IMPLEMENTATION_PLAN.md`](./docs/IMPLEMENTATION_PLAN.md) — Staged transformation roadmap and risk register
- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — Layered system architecture and event-driven execution flow
- [`docs/QUANTITATIVE_METHODS.md`](./docs/QUANTITATIVE_METHODS.md) — Mathematical formulations for backtesting, KKT optimization, ML validation, and risk
- [`docs/DATA_GOVERNANCE.md`](./docs/DATA_GOVERNANCE.md) — Providers, 8-check validation suite, provenance SHA-256, and corporate actions
- [`docs/INDIAN_COST_MODEL.md`](./docs/INDIAN_COST_MODEL.md) — Effective-dated STT, stamp duty, True-to-Label exchange charges, GST, and DP gating
- [`docs/EXPERIMENT_TRACKING.md`](./docs/EXPERIMENT_TRACKING.md) — Append-only SQLite experiment registry and replay guarantees
- [`docs/TESTING.md`](./docs/TESTING.md) — Test suite structure, CI checks, and quantitative invariants
- [`docs/SECURITY.md`](./docs/SECURITY.md) — API fail-closed auth, rate limits, secret redaction, and live-order prohibition
- [`docs/PAPER_TRADING.md`](./docs/PAPER_TRADING.md) — Simulated-only INR paper trading architecture and IST session gates
- [`docs/KNOWN_LIMITATIONS.md`](./docs/KNOWN_LIMITATIONS.md) — Verified data, regulatory, and infrastructure limitations
- [`docs/LOOKAHEAD_AUDIT.md`](./docs/LOOKAHEAD_AUDIT.md) · [`docs/RESEARCH_STANDARD.md`](./docs/RESEARCH_STANDARD.md) · [`docs/DRIFT_POLICY.md`](./docs/DRIFT_POLICY.md) · [`docs/ALERTING.md`](./docs/ALERTING.md)

---

## Contributing & License

### Development Standards

1. **Static Analysis**: All commits must pass `uv run ruff check .` and `uv run mypy src/quant` cleanly.
2. **Tests**: New features and strategies require unit and integration tests under `tests/`.
3. **No Look-Ahead**: Audit new features and signals against [`docs/LOOKAHEAD_AUDIT.md`](./docs/LOOKAHEAD_AUDIT.md).
4. **No Emojis**: Do not use emojis in code, docstrings, commit messages, or documentation.
5. **Conventional Commits**: Use semantic prefixes (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`).

### License

Proprietary — Internal institutional use only. All rights reserved.
