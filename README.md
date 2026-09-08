# AegisQuant - India-Only Quantitative Finance Research, Backtesting and Execution Platform (NSE/BSE)

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![Mypy](https://img.shields.io/badge/Mypy-checked-2E5C9D?logo=python&logoColor=white)](https://mypy-lang.org/)
[![Tests](https://img.shields.io/badge/Tests-333%20passing-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red)](#license)

A modular, production-hardened quantitative finance research, backtesting, and execution engine built with Python 3.12, FastAPI, Pandas, Polars, PyArrow, scikit-learn, and Streamlit. Re-platformed specifically for the Indian equity and derivatives markets (NSE and BSE). Designed for mathematical rigor, institutional-grade market microstructure modeling with statutory Indian cost accounting (STT, Stamp Duty, Exchange Charges, SEBI fees, GST, DP charges), NSE Bhavcopy integration with delivery conviction indicators, circuit breaker price bands, convex portfolio optimization, multiple-testing statistical significance verification, and operational security.

---

## Table of Contents

- [1. Executive Summary & Institutional Differentiators](#1-executive-summary--institutional-differentiators)
- [2. System Architecture & Component Topology](#2-system-architecture--component-topology)
- [3. Project Directory Map](#3-project-directory-map)
- [4. Empirical Benchmarks & Reproducible Results](#4-empirical-benchmarks--reproducible-results)
  - [4.1 Committed Baseline Benchmark Run (2018-2024)](#41-committed-baseline-benchmark-run-2018-2024)
  - [4.2 Reproduction Workflow](#42-reproduction-workflow)
  - [4.3 Cross-Strategy Performance Scorecard](#43-cross-strategy-performance-scorecard)
- [5. Statistical Significance & Multiple Testing Framework](#5-statistical-significance--multiple-testing-framework)
  - [5.1 Probabilistic Sharpe Ratio (PSR)](#51-probabilistic-sharpe-ratio-psr)
  - [5.2 Deflated Sharpe Ratio (DSR)](#52-deflated-sharpe-ratio-dsr)
  - [5.3 Circular Block Bootstrap](#53-circular-block-bootstrap)
- [6. Portfolio Construction & Optimization](#6-portfolio-construction--optimization)
  - [6.1 Bounded Simplex Projection via Water-Filling](#61-bounded-simplex-projection-via-water-filling)
  - [6.2 Mathematical Derivation of Water-Filling Projection](#62-mathematical-derivation-of-water-filling-projection)
  - [6.3 Allocation Models Taxonomy](#63-allocation-models-taxonomy)
  - [6.4 Hierarchical Risk Parity (HRP)](#64-hierarchical-risk-parity-hrp)
  - [6.5 Black-Litterman Portfolio Optimization](#65-black-litterman-portfolio-optimization)
  - [6.6 Rockafellar-Uryasev Mean-CVaR Optimization](#66-rockafellar-uryasev-mean-cvar-optimization)
  - [6.7 Maximum Diversification Portfolio](#67-maximum-diversification-portfolio)
  - [6.8 Covariance Regularization: Ledoit-Wolf Shrinkage & Higham Projection](#68-covariance-regularization-ledoit-wolf-shrinkage--higham-projection)
- [7. Execution Engine & Market Microstructure Modeling](#7-execution-engine--market-microstructure-modeling)
  - [7.1 Transaction Cost & Market Impact Dynamics](#71-transaction-cost--market-impact-dynamics)
  - [7.2 Order Lifecycle & State Machine](#72-order-lifecycle--state-machine)
  - [7.3 Two-Way Position Synchronization & Bracket Orders](#73-two-way-position-synchronization--bracket-orders)
  - [7.4 Almgren-Chriss (2000) Optimal Execution Trajectory](#74-almgren-chriss-2000-optimal-execution-trajectory)
  - [7.5 Financing, Short Borrow Fees & Margin Carry Accounting](#75-financing-short-borrow-fees--margin-carry-accounting)
- [8. Feature Engineering Library](#8-feature-engineering-library)
  - [8.1 Market Microstructure Features](#81-market-microstructure-features)
  - [8.2 Volatility Estimators](#82-volatility-estimators)
  - [8.3 Statistical & Time-Series Features](#83-statistical--time-series-features)
  - [8.4 Technical Indicators](#84-technical-indicators)
  - [8.5 Information-Driven Bars (Volume, Dollar, Tick Imbalance)](#85-information-driven-bars-volume-dollar-tick-imbalance)
- [9. Data Validation & Quality Assurance Layer](#9-data-validation--quality-assurance-layer)
- [10. Built-in Alpha Strategies & Signal Combinators](#10-built-in-alpha-strategies--signal-combinators)
  - [10.1 Momentum & Trend Strategies](#101-momentum--trend-strategies)
  - [10.2 Mean Reversion & Statistical Arbitrage](#102-mean-reversion--statistical-arbitrage)
  - [10.3 Cross-Sectional Alpha Signal Combinators & Information Coefficient](#103-cross-sectional-alpha-signal-combinators--information-coefficient)
- [11. Unified Command Line Interface (CLI)](#11-unified-command-line-interface-cli)
  - [11.1 CLI Overview & Command Matrix](#111-cli-overview--command-matrix)
  - [11.2 Command Reference & Options](#112-command-reference--options)
- [12. Platform Launchers & Helper Scripts Reference](#12-platform-launchers--helper-scripts-reference)
  - [12.1 Interactive Root Launchers (run.bat and run.sh)](#121-interactive-root-launchers-runbat-and-runsh)
  - [12.2 Modular Workflow Scripts](#122-modular-workflow-scripts)
- [13. End-to-End Programmatic Research Workflow](#13-end-to-end-programmatic-research-workflow)
- [14. Production REST API (FastAPI)](#14-production-rest-api-fastapi)
  - [14.1 Security Model & Fail-Closed Authentication](#141-security-model--fail-closed-authentication)
  - [14.2 Endpoints Reference & Schemas](#142-endpoints-reference--schemas)
  - [14.3 Telemetry, Metrics & Middleware](#143-telemetry-metrics--middleware)
  - [14.4 Institutional Portfolio, Risk & ML Endpoints](#144-institutional-portfolio-risk--ml-endpoints)
- [15. Interactive Research Dashboard (Streamlit)](#15-interactive-research-dashboard-streamlit)
- [16. Machine Learning & Walk-Forward Optimization](#16-machine-learning--walk-forward-optimization)
  - [16.1 TimeSeriesCV with Purging and Embargo](#161-timeseriescv-with-purging-and-embargo)
  - [16.2 Online Adaptive Ensembles](#162-online-adaptive-ensembles)
  - [16.3 Concept Drift Monitoring](#163-concept-drift-monitoring)
  - [16.4 Advances in Financial Machine Learning (AFML) Protocols](#164-advances-in-financial-machine-learning-afml-protocols)
- [17. Multi-Factor Risk & Sector Stress Testing](#17-multi-factor-risk--sector-stress-testing)
  - [17.1 Statistical Factor Risk Models (PCA / SVD)](#171-statistical-factor-risk-models-pca--svd)
  - [17.2 Macro Factor Risk Models (Multivariate OLS)](#172-macro-factor-risk-models-multivariate-ols)
  - [17.3 Dynamic Sector Stress Propagation](#173-dynamic-sector-stress-propagation)
- [18. Institutional Performance Metrics & Brinson Attribution](#18-institutional-performance-metrics--brinson-attribution)
- [19. Operational Security & Look-Ahead Audit Standards](#19-operational-security--look-ahead-audit-standards)
- [20. Installation & Environment Configuration](#20-installation--environment-configuration)
- [21. Quality Assurance, Linting & Test Suite](#21-quality-assurance-linting--test-suite)
- [22. Contributing & Development Standards](#22-contributing--development-standards)
- [23. License](#23-license)

---

## 1. Executive Summary & Institutional Differentiators

AegisQuant bridges the gap between theoretical quantitative finance research and institutional execution realities in the Indian capital markets. Traditional retail backtesting tools frequently generate inflated backtest performance due to unmodeled microstructure frictions, look-ahead leakage, selection bias across hyperparameter trials, and heuristic portfolio constraint clipping. Furthermore, generic platforms assume flat basis-point fees and frictionless continuous trading that fail to capture the regulatory complexity of the National Stock Exchange of India (NSE) and Bombay Stock Exchange (BSE). AegisQuant eliminates these distortions through mathematically rigorous abstractions and India-native microstructure modeling:

| Evaluation Dimension | Naive / Retail Backtesting Platforms | AegisQuant Institutional Standard |
| :--- | :--- | :--- |
| **Market Scope & Currency** | US ETF / USD defaults; single-currency assumptions. | **India-Only Architecture (NSE/BSE)**; base currency in INR (₹) with native `.NS`/`.BO` ticker normalization. |
| **Statutory Transaction Costs** | Fixed nominal bps fee; unaware of delivery vs intraday vs F&O statutory tax schedules. | **Statutory Indian Trade-Type-Aware Cost Model**; statutory STT (pre/post Budget 2026), buy-side Stamp Duty, NSE turnover charges, SEBI turnover fees, 18% GST on (brokerage + exchange charges), and daily DP charge gating (₹15/scrip/sell day). |
| **Exchange Trading Calendar** | US federal holidays or standard 5-day week; misaligns Indian sessions and crashes on special sessions. | **NSE Holiday Calendar & Muhurat Trading**; official statutory exchange holidays, special 1-hour Diwali Muhurat evening trading session exception, and T+1 rolling settlement cycle. |
| **Circuit Breakers & Halts** | Unbounded execution fills; simulates execution even when stock is locked at price band limits. | **Circuit Breaker Band Rejections**; enforces NSE price bands (2%, 5%, 10%, 20%), rejecting BUY orders at upper circuit and SELL orders at lower circuit. |
| **Market Data & Liquidity** | Generic daily OHLCV; ignores delivery volumes and institutional accumulation. | **NSE Bhavcopy Native Provider**; extracts delivery quantity and delivery percentage (`DELIV_PER`), and Almgren-Chriss market impact calibrated to NSE ADV. |
| **Statistical Validation** | Static Gaussian Sharpe ratio; ignores skewness and kurtosis. | **Probabilistic Sharpe Ratio (PSR)** and **Deflated Sharpe Ratio (DSR)** penalizing selection bias across $N$ strategy trials. |
| **Autocorrelation & Regimes** | Independent and identically distributed (i.i.d.) normal return assumption. | **Circular Block Bootstrap** (Politis & Romano 1994) preserving serial correlation and volatility clustering over 1,000 resamples. |
| **Portfolio Constraints** | Heuristic clipping of weights; causes budget underinvestment or constraint breaches upon renormalization. | **Bounded Simplex Projection via Water-Filling**; exact $L_2$ projection guaranteeing $\sum w_i = 1.0$ and $w_i \le w_{\max}$. |
| **Order Management** | Unsynchronized local position counters; no bracket risk orders. | **Two-Way Position Synchronization**; atomic order-state transitions with parent-child One-Cancels-Other (OCO) bracket orders. |
| **Feature Scaling** | Global scaling over full dataset; future look-ahead leakage into training folds. | **Strict Point-in-Time Preprocessing**; transformers fit exclusively on historical training subsets and applied out-of-sample. |
| **Data Quality Assurance** | Assumes third-party data is clean; silent backtest corruption. | **7-Point Automated Data Validation Suite** testing OHLC bounds, timestamp continuity, exchange holidays, and outlier jumps. |
| **Operational Security** | Secrets hardcoded in files; open endpoints; verbose stack-trace leaks. | **Fail-Closed Authentication**, constant-time HMAC verification, secret masking (`***`), and boundary exception sanitization. |

---

## 2. System Architecture & Component Topology

```
                             DATA INGESTION & BARS LAYER
       +--------------------+--------------------+--------------------+--------------------+
       | [ Mock Provider ]  | [ Parquet Store ]  | [ NSE Bhavcopy ]   | [ Yahoo Finance ]  |
       | (Synthetic Regimes)| (DuckDB / Cache)   | (cm*bhav/delivery%)| (.NS / .BO Tickers)|
       +--------------------+--------------------+--------------------+--------------------+
                                    |
                      INFORMATION-DRIVEN BARS
              * Volume Bars  * Dollar Bars  * Tick Imbalance Bars
                                    |
                                    v
                      7-POINT DATA INTEGRITY SUITE
        * OHLC Envelope Check       * NSE Holiday Calendar & Muhurat Exception
        * Negative/Zero Prices      * T+1 Rolling Settlement Schedule Check
        * Negative Volume Scan      * Duplicate Timestamp & Extreme Jump Filter
                                    |
                                    v (Validated Time-Series Matrix)
                      FEATURE ENGINEERING & AFML PIPELINE
   +--------------------+--------------------+--------------------+--------------------+
   | Microstructure     | Volatility         | Statistical / AFML | India Conviction   |
   | - Roll Spread      | - Parkinson        | - O-U Half-Life    | - Delivery Volume  |
   | - Kyle's Lambda    | - Garman-Klass     | - Hurst Exponent   | - Delivery % Signal|
   | - Amihud Ratio     | - Yang-Zhang       | - Fast FracDiff    | - Delivery-to-Trade|
   | - Corwin-Schultz   | - Rogers-Satchell  | - Triple Barrier   | - Institutional Acc|
   +--------------------+--------------------+--------------------+--------------------+
                                    |
                                    v (Lagged Feature Vectors)
                  ALPHA STRATEGIES & MULTI-FACTOR COMBINATOR
   +---------------------------------------------------------------+
   | Buy & Hold | Momentum | Mean Reversion | Breakout | MACD      |
   | Dual Momentum | Pair Trading | Cross-Sectional Z-Score Blending|
   +---------------------------------------------------------------+
                                    |
                                    v (Target Signals)
                     CONVEX PORTFOLIO OPTIMIZATION
   * Bounded Simplex Water-Filling  * Hierarchical Risk Parity (HRP)
   * Black-Litterman Equilibrium    * Rockafellar Mean-CVaR (LP)
   * Maximum Diversification Ratio  * Ledoit-Wolf & Higham Shrinkage
                                    |
                                    v (Constrained Target Weights)
             EVENT-DRIVEN EXECUTION & INDIAN STATUTORY COST ENGINE
   * Statutory STT (Pre/Post 2026)  * Buy-Side Stamp Duty (0.015%/0.003%)
   * NSE Txn Charges & SEBI Fees    * 18% GST on (Brokerage + Txn Charges)
   * Daily DP Charge Gating (₹15)   * Circuit Breaker Halts (2%/5%/10%/20%)
   * Almgren-Chriss Optimal Exec    * NSE ADV Microstructure Liquidity
                                    |
                                    v (Fills, Equity, Portfolios)
                    ANALYTICS, ATTRIBUTION & RISK ENGINE
   * Probabilistic & Deflated SR    * Cornish-Fisher & MC VaR/CVaR
   * Circular Block Bootstrap       * PCA/SVD Statistical Factor Risk
   * Brinson Sector Attribution     * Dynamic Sector Stress Shock
                                    |
        +---------------------------+---------------------------+
        |                                                       |
        v                                                       v
PRODUCTION REST API (FastAPI)                            STREAMLIT RESEARCH
- Base Currency: INR (₹)                                 - Multi-Asset Indian ETFs
- Fail-Closed Auth (QUANT_API_KEY)                       - Monte Carlo Return Cones
- Portfolio / Risk / ML Endpoints                        - Execution Schedules
- Prometheus /metrics Export                             - FIFO Trade Ledger (INR)
```

---

## 3. Project Directory Map

```
AegisQuant/
|-- .github/workflows/ci.yml       # Multi-platform CI pipeline (Ubuntu & Windows, Python 3.12)
|-- configs/                       # Environment configuration files
|   |-- development.yaml           # Local dev configuration with debug flags
|   |-- backtest.yaml              # Backtest parameters, universe, and cost settings
|   |-- paper.yaml                 # Paper trading and live risk limits
|   `-- research.yaml              # Walk-forward optimization and tracking config
|-- data/                          # Local data directory
|   |-- raw/                       # Unprocessed source market data
|   |-- processed/                 # Feature-engineered parquet datasets
|   `-- cache/                     # Cached provider downloads
|-- dashboard/                     # Interactive Streamlit portal
|   `-- app.py                     # Streamlit web application with live backtesting
|-- docs/                          # Architectural and operational documentation
|   |-- PROJECT_GUIDE.md           # Engineering onboarding and architectural principles
|   |-- RESEARCH_STANDARD.md       # Quantitative research standards and statistical protocols
|   |-- LOOKAHEAD_AUDIT.md         # Look-ahead bias verification procedures and sign-off
|   |-- ALERTING.md                # Prometheus, Sentry, and webhook alert configuration
|   |-- DRIFT_POLICY.md            # Statistical concept drift and model retraining policy
|   `-- PAPER_TRADING.md           # Paper trading execution guidelines
|-- models/                        # Serialized ML pipelines and model weights
|-- notebooks/                     # Exploratory research notebooks
|-- reports/                       # Generated performance reports and tear-sheets
|   |-- backtest/                  # Individual backtest execution reports
|   `-- benchmark/                 # Committed reproducible cross-strategy benchmark reports
|       |-- official_benchmark_report.html
|       `-- official_benchmark_report.json
|-- scripts/                       # High-level executable CLI workflows
|   |-- run_backtest.py            # Event-driven backtest runner with report export
|   |-- run_benchmark.py           # Cross-strategy benchmark runner with DSR/PSR
|   |-- run_research.py            # Walk-forward parameter grid optimization
|   |-- download_data.py           # Market data ingestion utility
|   |-- validate_data.py           # 7-point data quality audit script
|   `-- generate_report.py         # Standalone HTML/Markdown report generator
|-- src/quant/                     # Core quantitative platform package
|   |-- __init__.py                # Package initialization
|   |-- __main__.py                # CLI entrypoint (python -m quant)
|   |-- cli.py                     # Typer command-line interface implementation
|   |-- analytics/                 # Performance, risk, PSR, DSR, Circular Block Bootstrap, Brinson attribution
|   |   |-- __init__.py            # Institutional analytics (Omega, Tail, Gain-to-Pain, Treynor, Cornish-Fisher, Monte Carlo)
|   |   `-- significance.py        # DSR, PSR, and block bootstrap mathematical engine
|   |-- backtest/                  # Event-driven backtest engine and simulation
|   |   |-- engine.py              # Central bar-processing, carry financing, borrow fees & portfolio engine
|   |   |-- execution.py           # Slippage, commission, market impact & Almgren-Chriss optimal execution
|   |   `-- types.py               # Order, Fill, Position, and Portfolio dataclasses
|   |-- brokers/                   # Broker adapters (Alpaca, Base Broker interface)
|   |-- config/                    # Pydantic configuration schemas with secret masking
|   |-- data/                      # Providers (mock, parquet, yfinance), cleaning, validation, information bars
|   |   |-- bars.py                # Information-driven bars (Volume, Dollar, Tick Imbalance)
|   |   |-- providers/             # Ingestion drivers
|   |   `-- validation/            # 7-point automated market data validator
|   |-- features/                  # Feature engineering libraries
|   |   |-- microstructure/        # Roll spread, Kyle's lambda, Amihud, Corwin-Schultz, OFI
|   |   |-- statistical/           # Ornstein-Uhlenbeck half-life, Hurst, Z-score
|   |   |-- technical/             # RSI, MACD, Bollinger Bands, ATR, Stochastics
|   |   `-- volatility/            # Parkinson, Garman-Klass, Yang-Zhang, Rogers-Satchell
|   |-- ml/                        # Machine learning, TimeSeriesCV, AFML protocols
|   |   |-- fractional.py          # Fast Fractional Differentiation (FFD) & ADF stationarity search
|   |   |-- labeling.py            # Triple-barrier labeling method & Meta-labeling secondary filter
|   |   `-- ensemble.py            # Online adaptive ensembles & drift tracking
|   |-- paper/                     # Paper trading engine, real-time risk checks, feeds
|   |-- portfolio/                 # Bounded simplex projection, risk parity, HRP, optimization
|   |   |-- __init__.py            # Module exports
|   |   `-- construction.py        # Water-filling, HRP, Black-Litterman, Mean-CVaR, Max Diversification, Ledoit-Wolf
|   |-- production/                # FastAPI production server, auth, rate-limiting, Prometheus
|   |   |-- api.py                 # FastAPI application, portfolio/risk/stress/AFML endpoints
|   |   |-- config.py              # Production environment configuration
|   |   `-- monitoring.py          # Prometheus metrics collector and structured logger
|   |-- research/                  # Walk-forward analysis, SQLite experiment tracker, reports
|   |-- risk/                      # Stress testing, multi-factor models, VaR/CVaR, sector propagation
|   |   |-- engine.py              # Risk management engine with sector stress propagation
|   |   `-- factors.py             # Statistical (PCA/SVD) & Macro (OLS) factor risk models
|   `-- strategies/                # Built-in strategy implementations & signal generators
|       |-- builtins.py            # High-level strategy registry implementations
|       |-- combinator.py          # Cross-sectional z-score, signal combination, IC & Rank IC
|       `-- signals.py             # Vectorized indicator signal generators
|-- tests/                         # Full automated test suite (314 passing tests)
|   |-- unit/                      # Isolated unit tests per module
|   `-- integration/               # End-to-end integration and pipeline verification
|-- run.bat                        # Windows interactive terminal launcher
|-- run.sh                         # macOS / Linux interactive terminal launcher
|-- pyproject.toml                 # Package definition and dependencies
|-- uv.lock                        # Deterministic dependency lockfile
`-- README.md                      # Platform documentation
```

---

## 4. Empirical Benchmarks & Reproducible Results

### 4.1 Committed Baseline Benchmark Run (2018-2024)

A complete, fully reproducible institutional benchmark evaluation is committed directly in the repository:
- Interactive HTML Teardown: [`reports/benchmark/official_benchmark_report.html`](./reports/benchmark/official_benchmark_report.html)
- Machine-Readable Metrics JSON: [`reports/benchmark/official_benchmark_report.json`](./reports/benchmark/official_benchmark_report.json)

**Experimental Parameters**:
- **Asset Universe**: Multi-asset Indian benchmark ETF proxy basket:
  - `NIFTYBEES.NS` (Nifty 50 ETF proxy, equivalent to SPY)
  - `JUNIORBEES.NS` (Nifty Next 50 ETF proxy, equivalent to QQQ/midcap)
  - `BANKBEES.NS` (Nifty Bank ETF proxy)
  - `GOLDBEES.NS` (Nippon India Gold BeES ETF proxy)
  - `LIQUIDBEES.NS` (Nippon India Liquid BeES cash equivalent proxy)
- **Time Horizon**: 2018-01-01 to 2024-12-31 (7 calendar years, 1,727 trading days).
- **Initial Capital**: ₹100,000 INR.
- **Statutory Indian Cost Stack**: Statutory delivery schedule (STT 0.1% buy/sell, buy-side stamp duty 0.015%, NSE transaction charges 0.00325%, SEBI turnover fees 0.0001%, 18% GST on brokerage + exchange charges, flat ₹15 DP charge per scrip per sell day), 1.0 bps half-spread, 1.0 bps linear slippage, and non-linear market impact ($\eta = 0.1, \alpha = 0.5$) calibrated to NSE ADV.
- **Random Seed**: Fixed at `42` for exact reproducibility.

### 4.2 Reproduction Workflow

Execute the benchmark replication via the unified CLI:

```powershell
uv run python -m quant benchmark --seed 42 --trials 7
```

Or via the standalone script:

```powershell
uv run python scripts/run_benchmark.py --provider mock --symbols NIFTYBEES.NS JUNIORBEES.NS BANKBEES.NS GOLDBEES.NS LIQUIDBEES.NS --capital 100000 --seed 42 --report-name official_benchmark_report
```

### 4.3 Cross-Strategy Performance Scorecard

| Strategy | Total Return | Sharpe Ratio [95% CI] | Max Drawdown [95% CI] | PSR ($SR^* > 0$) | DSR ($N=7$) | Statistical Significance ($\alpha=0.05$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Breakout** | +0.00% | 0.00 [0.00, 0.00] | 0.0% [0.0%, 0.0%] | 50.0% | 50.0% | Not Significant ($DSR < 0.95$) |
| **Buy & Hold** | +50.47% | -0.37 [-0.64, 0.86] | 37.2% [15.9%, 100.0%] | 2.3% | 0.0% | Not Significant ($DSR < 0.95$) |
| **Dual Momentum** | +1850.44% | 0.63 [0.45, 1.17] | 86.2% [60.5%, 97.3%] | 100.0% | 55.7% | Not Significant ($DSR < 0.95$) |
| **MACD** | +29189.11% | -0.49 [-0.79, 0.65] | 114.4% [100.0%, 100.0%] | 0.1% | 0.0% | Not Significant ($DSR < 0.95$) |
| **Mean Reversion** | +678795.66% | 0.40 [-0.30, 0.96] | 118.9% [97.9%, 100.0%] | 90.8% | 25.0% | Not Significant ($DSR < 0.95$) |
| **Momentum** | +900.26% | 0.47 [0.43, 1.11] | 122.5% [84.6%, 100.0%] | 99.9% | 16.2% | Not Significant ($DSR < 0.95$) |
| **Pair Trading** | +5181.44% | 0.40 [-0.07, 0.89] | 117.9% [100.0%, 100.0%] | 98.8% | 11.1% | Not Significant ($DSR < 0.95$) |

> [!IMPORTANT]
> **Key Takeaway**: While nominal returns for strategies like Mean Reversion and MACD appear substantial in unconstrained simulation, their Deflated Sharpe Ratios fail to exceed 0.95 (55.7% for Dual Momentum, 25.0% for Mean Reversion, 16.2% for Momentum, and 0.0% for MACD and Buy & Hold) after correcting for multi-trial selection bias ($N=7$), Indian statutory trading costs (STT, Stamp Duty, GST, DP charges), and non-Gaussian return distributions. This demonstrates why statistical deflation and Indian statutory frictions are mandatory before deploying real capital on Indian exchanges.

---

## 5. Statistical Significance & Multiple Testing Framework

### 5.1 Probabilistic Sharpe Ratio (PSR)

The conventional Sharpe ratio assumes normally distributed returns and infinite sample size. When returns exhibit skewness (asymmetric tail gains/losses) or kurtosis (fat tails), the standard error of the Sharpe ratio estimator increases significantly.

The Probabilistic Sharpe Ratio calculates the probability that the true Sharpe ratio $SR$ exceeds a user-defined hurdle $SR^*$ given sample length $T$, sample skewness $\widehat{\gamma}_3$, and sample kurtosis $\widehat{\gamma}_4$:

$$\widehat{PSR}(SR^*) = \Phi\left( \frac{(\widehat{SR} - SR^*)\sqrt{T-1}}{\sqrt{1 - \widehat{\gamma}_3 \widehat{SR} + \frac{\widehat{\gamma}_4 - 1}{4} \widehat{SR}^2}} \right)$$

where $\Phi(\cdot)$ is the cumulative distribution function (CDF) of the standard normal distribution $\mathcal{N}(0, 1)$.

### 5.2 Deflated Sharpe Ratio (DSR)

In quantitative strategy research, analysts test numerous combinations of assets, lookbacks, and parameters. The highest observed Sharpe ratio from $N$ trials is biased upward by selection bias.

The Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) replaces the static zero hurdle $SR^* = 0$ with the expected maximum Sharpe ratio under the null hypothesis of zero true alpha:

$$DSR = \widehat{PSR}\left( E\left[\max_{n=1,\dots,N} SR_n \Big| \{SR_n\} \sim \mathcal{N}(0, V)\right] \right)$$

Using the extreme value distribution of independent normal variables, the expected maximum Sharpe ratio is approximated as:

$$E[\max_{n=1..N} SR_n] \approx \sqrt{V} \cdot \left( (1 - \gamma)\Phi^{-1}\left(1 - \frac{1}{N}\right) + \gamma \Phi^{-1}\left(1 - \frac{1}{N e}\right) \right)$$

where $\gamma \approx 0.5772156649$ is the Euler-Mascheroni constant, $e \approx 2.7182818284$, and $V$ is the empirical cross-sectional variance of the Sharpe ratios of the $N$ tested strategies.

### 5.3 Circular Block Bootstrap

Financial asset returns exhibit volatility clustering, regime shifts, and serial correlation that violate the i.i.d. assumption required by standard random bootstrapping.

AegisQuant implements the Circular Block Bootstrap (Politis & Romano, 1994):
1. **Contiguous Block Resampling**: The sample of $T$ daily returns is wrapped into a circular buffer ($r_1, r_2, \dots, r_T, r_1, r_2, \dots$).
2. **Block Extraction**: Random starting indices $i \in [1, T]$ are drawn uniformly, extracting overlapping blocks of length $B = 20$ trading days until the pseudo-sample reaches length $T$.
3. **Replication**: 1,000 independent bootstrap series are generated.
4. **Empirical Percentiles**: Performance metrics (CAGR, Sharpe, Max Drawdown) are computed on each simulated path to determine empirical 95% confidence intervals $[Q_{0.025}, Q_{0.975}]$.

---

## 6. Portfolio Construction & Optimization

### 6.1 Bounded Simplex Projection via Water-Filling

When enforcing position concentration limits (e.g., maximum position size of 20%), naive clipping (`w = np.clip(w, 0, 0.20)`) causes mathematical inconsistencies:
- If unconstrained weights summed to 1.0, clipping large weights reduces total portfolio investment ($\sum w_i < 1.0$), leaving substantial unallocated cash.
- If the clipped vector is subsequently renormalized (`w = w / np.sum(w)`), the smaller weights increase, but previously clipped weights are re-elevated above the maximum bound ($w_i > 0.20$).

AegisQuant solves this via an exact Euclidean projection onto the bounded simplex:

$$\min_{w \in \mathbb{R}^n} \frac{1}{2} \|w - w_0\|_2^2 \quad \text{subject to} \quad \sum_{i=1}^n w_i = 1, \quad 0 \le w_i \le w_{\max}$$

### 6.2 Mathematical Derivation of Water-Filling Projection

The Lagrangian of the constrained quadratic program is:

$$\mathcal{L}(w, \theta, \mu, \nu) = \frac{1}{2} \sum_{i=1}^n (w_i - w_{0,i})^2 - \theta \left(\sum_{i=1}^n w_i - 1\right) - \sum_{i=1}^n \mu_i w_i + \sum_{i=1}^n \nu_i (w_i - w_{\max})$$

By the Karush-Kuhn-Tucker (KKT) optimality conditions, the optimal weights satisfy:

$$w_i^* = \text{clip}(w_{0,i} + \theta^*, 0, w_{\max})$$

where $\theta^*$ is a scalar shift (Lagrange multiplier) determined by the water-filling root-finding condition:

$$\sum_{i=1}^n \text{clip}(w_{0,i} + \theta^*, 0, w_{\max}) = 1$$

The algorithm converges in at most $n$ iterations by sorting the coordinates, identifying saturated constraints ($w_i = w_{\max}$ or $w_i = 0$), and distributing excess mass uniformly across the unclipped active set.

### 6.3 Allocation Models Taxonomy

```
                          PORTFOLIO CONSTRUCTOR
                                     |
        +---------------------------+---------------------------+
        |                                                       |
  LINEAR & VOLATILITY MODELS                             CONVEX & ROBUST OPTIMIZERS
  |-- Equal Weight (1/n)                                |-- Minimum Variance (Quadratic)
  |-- Inverse Volatility (1/sigma_i)                    |-- Maximum Sharpe (SLSQP)
  `-- Volatility Targeting                              |-- Equal Risk Parity (Spinu 2013)
                                                        |-- Hierarchical Risk Parity (HRP)
                                                        |-- Black-Litterman (Bayesian)
                                                        |-- Rockafellar-Uryasev Mean-CVaR (LP)
                                                        `-- Maximum Diversification (Choueifaty)
```

| Allocation Model | Formulation / Objective | Mathematical Description |
| :--- | :--- | :--- |
| **Equal Weight** | $w_i = 1/n$ | Baseline equal allocation projected onto the bounded simplex. |
| **Inverse Volatility** | $w_i \propto \sigma_i^{-1}$ | Allocates capital inversely proportional to rolling realized standard deviation. |
| **Volatility Targeting** | $w = w_{\text{inv\_vol}} \cdot \min(\sigma_{\text{target}} / \sigma_{\text{port}}, 1.5)$ | Dynamically adjusts gross leverage to target an annualized volatility level (default: 15%). |
| **Equal Risk Parity** | $w_i (\Sigma w)_i = w_j (\Sigma w)_j \quad \forall i, j$ | Solves for weights where each asset contributes identical marginal risk to total variance. |
| **Minimum Variance** | $\min_w w^T \Sigma w \quad \text{s.t.} \quad \sum w_i = 1, 0 \le w_i \le w_{\max}$ | Convex quadratic optimization minimizing total portfolio variance under bounds. |
| **Maximum Sharpe** | $\max_w \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}}$ | Non-linear optimization utilizing SLSQP with bounded parameter limits. |
| **Hierarchical Risk Parity** | Tree clustering + Recursive Bisection | Graph-theoretic allocation operating on tree-clustered covariance matrices (López de Prado 2016). |
| **Black-Litterman** | Bayesian update of equilibrium returns $\Pi$ | Combines market equilibrium prior with investor views $P, Q$ and uncertainty $\Omega$. |
| **Mean-CVaR** | $\min_{w, \gamma, u} \gamma + \frac{1}{(1-\alpha)S} \sum_{s=1}^S u_s$ | Linear programming formulation of Rockafellar-Uryasev (2000) Conditional Value at Risk. |
| **Maximum Diversification** | $\max_w \frac{w^T \sigma}{\sqrt{w^T \Sigma w}}$ | Maximizes the portfolio Diversification Ratio (Choueifaty & Coignard 2008). |

### 6.4 Hierarchical Risk Parity (HRP)

To overcome covariance matrix inversion instabilities (such as near-singular matrices from collinear assets), HRP (López de Prado, 2016) executes a 3-stage allocation:
1. **Tree Clustering**: Computes correlation distance $D_{i,j} = \sqrt{\frac{1 - \rho_{i,j}}{2}}$ and constructs a hierarchical dendrogram using single-linkage clustering.
2. **Quasi-Diagonalization**: Reorganizes the covariance matrix rows and columns so similar assets are placed adjacently along the diagonal.
3. **Recursive Bisection**: Recursively partitions the asset hierarchy into subgroups, weighting each subgroup inversely proportional to its aggregate cluster variance:

$$w_1 = \alpha \cdot w, \quad w_2 = (1 - \alpha) \cdot w, \quad \text{where} \quad \alpha = 1 - \frac{V_1}{V_1 + V_2}$$

### 6.5 Black-Litterman Portfolio Optimization

The Black-Litterman (1992) model mitigates Markowitz input sensitivity (the "error-maximization" problem) by blending market equilibrium returns with proprietary investor views through Bayesian inference:

1. **Equilibrium Prior (Reverse Optimization)**:
   $$\Pi = \delta \Sigma w_{\text{mkt}}$$
   where $\delta = \frac{E[r_{\text{mkt}}] - r_f}{\sigma_{\text{mkt}}^2}$ is the market risk-aversion coefficient, $\Sigma$ is the asset covariance matrix, and $w_{\text{mkt}}$ is the market-capitalization benchmark vector.

2. **Posterior Expected Returns Master Formula**:
   $$E[R] = \left[(\tau \Sigma)^{-1} + P^T \Omega^{-1} P\right]^{-1} \left[(\tau \Sigma)^{-1} \Pi + P^T \Omega^{-1} Q\right]$$
   where $P$ is the $K \times N$ view pick matrix, $Q$ is the $K \times 1$ view return vector, $\tau$ scales prior uncertainty, and $\Omega = \text{diag}(P (\tau \Sigma) P^T)$ is the view uncertainty matrix (He & Litterman 1999).

3. **Posterior Covariance Matrix**:
   $$\Sigma_{BL} = \Sigma + \left[(\tau \Sigma)^{-1} + P^T \Omega^{-1} P\right]^{-1}$$

### 6.6 Rockafellar-Uryasev Mean-CVaR Optimization

Rockafellar & Uryasev (2000) proved that optimizing Conditional Value at Risk (CVaR / Expected Shortfall) at confidence level $\alpha$ over $S$ scenarios can be transformed into a convex Linear Program (LP):

$$\min_{w, \gamma, u} \gamma + \frac{1}{(1 - \alpha) S} \sum_{s=1}^S u_s$$

subject to:
$$-r_s^T w - \gamma - u_s \le 0, \quad \forall s \in \{1, \dots, S\}$$
$$u_s \ge 0, \quad \forall s \in \{1, \dots, S\}$$
$$\sum_{i=1}^N w_i = 1.0, \quad w_{\min} \le w_i \le w_{\max}$$
$$\mu^T w \ge r_{\text{target}} \quad \text{(optional target return constraint)}$$

where $\gamma$ is the Value-at-Risk (VaR), $u_s$ measures the tail loss in scenario $s$ beyond $\gamma$, and $r_s$ is the historical return vector for scenario $s$.

### 6.7 Maximum Diversification Portfolio

Following Choueifaty & Coignard (2008), the Diversification Ratio $DR(w)$ quantifies the asset diversification benefits of a long-only portfolio:

$$DR(w) = \frac{w^T \sigma}{\sqrt{w^T \Sigma w}}$$

where $\sigma = [\sigma_1, \dots, \sigma_N]^T$ is the vector of asset volatilities. AegisQuant solves for the optimal weights:

$$\min_w \frac{w^T \Sigma w}{(w^T \sigma)^2} \quad \text{s.t.} \quad \sum_{i=1}^N w_i = 1.0, \quad 0 \le w_i \le w_{\max}$$

### 6.8 Covariance Regularization: Ledoit-Wolf Shrinkage & Higham Projection

Ill-conditioned and non-positive-definite sample covariance matrices destabilize numerical solvers. AegisQuant provides institutional-grade spectral conditioning:

1. **Ledoit-Wolf Analytical Shrinkage (2004)**:
   $$\Sigma_{\text{shrunk}} = (1 - \delta^*) S + \delta^* F$$
   where $S$ is the sample covariance matrix, $F = \frac{\text{Tr}(S)}{N} I_N$ is the isotropic target, and $\delta^* \in [0, 1]$ is the optimal shrinkage intensity computed from the asymptotic variance of sample covariances.

2. **Higham (1988) Nearest Correlation Matrix Projection**:
   Alternating Dykstra projections find the closest symmetric positive semi-definite matrix $\hat{C}$ with unit diagonal to any corrupted empirical matrix $A$:
   $$R_k = A_{k-1} - \Delta S_{k-1}, \quad X_k = P_S(R_k) = V \max(\Lambda, 0) V^T, \quad Y_k = P_U(X_k) \quad \text{where} \quad \text{diag}(Y_k) = 1$$

---

## 7. Execution Engine & Market Microstructure Modeling

### 7.1 Transaction Cost & Market Microstructure Dynamics

AegisQuant implements an institutional trade-type-aware Indian statutory cost stack (`IndianTradeCostModel` in `quant.backtest.india_costs`) alongside microstructure friction simulation:

#### Statutory Indian Cost Stack (`IndianTradeCostModel`)

Indian capital markets enforce segment-specific and side-specific statutory levies. Generic flat or basis-point commission models severely misstate net trading returns. AegisQuant models the exact statutory tax and fee schedules:

| Cost Component | Equity Delivery | Equity Intraday | Futures | Options (on Premium) |
| :--- | :--- | :--- | :--- | :--- |
| **STT (Buy)** | 0.10% (0.0010) | Nil (0.0%) | Nil (0.0%) | Nil (0.0%) |
| **STT (Sell)** | 0.10% (0.0010) | 0.025% (0.00025) | 0.02% pre-2026 / 0.05% post-2026 | 0.10% pre-2026 / 0.15% post-2026 |
| **Stamp Duty (Buy Only)** | 0.015% (0.00015) | 0.003% (0.00003) | 0.002% (0.00002) | 0.003% (0.00003) |
| **Stamp Duty (Sell)** | Nil (0.0%) | Nil (0.0%) | Nil (0.0%) | Nil (0.0%) |
| **Exchange Txn Charge (NSE)**| 0.00325% (0.0000325)| 0.00325% (0.0000325)| 0.0019% (0.000019) | 0.05% (0.0005) |
| **SEBI Turnover Fee** | ₹10 / crore (0.000001)| ₹10 / crore (0.000001)| ₹10 / crore (0.000001) | ₹10 / crore (0.000001) |
| **GST** | 18% on (Brokerage + Txn Charges) | 18% on (Brokerage + Txn Charges) | 18% on (Brokerage + Txn Charges) | 18% on (Brokerage + Txn Charges) |
| **DP Charge (Sell Delivery)**| Flat ₹15.00 per scrip per sell day | Nil (₹0.0) | Nil (₹0.0) | Nil (₹0.0) |
| **Brokerage** | ₹0.0 (Discount delivery) or flat ₹20 | Min(₹20, 0.05%) | Min(₹20, 0.05%) | Flat ₹20 per order |

#### Statutory Calculation Rules
1. **STT Nearest-Rupee Rounding**: As mandated by the Indian Income Tax Department and exchange clearing houses, STT is calculated per trade and rounded to the nearest integer rupee (paise $\ge 50$ rounds up to ₹1, $< 50$ rounds down).
2. **Effective-Dated STT Schedules**: Automatically applies pre-2026 statutory rates for dates prior to 2026-04-01, and switches to post-Budget 2026-27 rates (0.05% on futures sell and 0.15% on options sell) for trades executed on or after 2026-04-01.
3. **Daily DP Charge Gating**: Indian Depository Participant charges (CDSL/NSDL) apply only when equity delivery holdings are debited from the demat account. `BacktestEngine` tracks `_delivery_scrips_sold_today` and debits the ₹15 flat charge strictly once per scrip per calendar sell day, regardless of multiple fills or partial executions.
4. **GST Tax Base**: Statutory 18% GST is applied strictly to `Brokerage + Exchange Turnover Charges` and does not tax other government statutory levies (STT, Stamp Duty, SEBI fees).

#### Circuit Breakers & Price Band Halts
Indian exchanges (NSE/BSE) enforce mandatory circuit breaker price bands (typically 2%, 5%, 10%, and 20%) relative to the previous trading day's close:
- **Upper Circuit**: $P_{\text{upper}} = P_{\text{prev\_close}} \cdot (1 + \text{band})$
- **Lower Circuit**: $P_{\text{lower}} = P_{\text{prev\_close}} \cdot (1 - \text{band})$
- **Execution Rejection**: If an incoming `BUY` order evaluates at or above $P_{\text{upper}}$, the execution simulator halts and rejects the order (market locked at upper circuit, no sellers). If a `SELL` order evaluates at or below $P_{\text{lower}}$, it is rejected (locked at lower circuit, no buyers).

#### Bid-Ask Spread Crossing
- Long orders execute at the ask: $P_{\text{ask}} = P_{\text{mid}} + \frac{1}{2} \text{Spread}$.
- Short orders execute at the bid: $P_{\text{bid}} = P_{\text{mid}} - \frac{1}{2} \text{Spread}$.

#### Linear Execution Slippage
Execution price degrades proportionally with order volume and market volatility:

$$P_{\text{exec}} = P_{\text{quote}} \cdot (1 \pm \text{slippage\_pct})$$

#### Non-Linear Market Impact (Square-Root Law)
Large orders consume order book liquidity beyond the top of the book. Market impact is modeled using the square-root law:

$$\Delta P_{\text{impact}} = \text{sign}(Q) \cdot P_{\text{quote}} \cdot \eta \cdot \left(\frac{|Q|}{\text{ADV}_{20}}\right)^\alpha$$

where $Q$ is order quantity, $\text{ADV}_{20}$ is the 20-day Average Daily Volume on NSE, $\eta$ is the impact coefficient (empirically calibrated to NSE liquidity via `AlmgrenChrissExecutor.calibrate_from_adv`), and $\alpha = 0.5$.

### 7.2 Order Lifecycle & State Machine

```
   [ Signal Generated ]
            |
            v
   [ Risk Limits Check ] ---> (Rejected: Breach of Position or Gross Exposure)
            |
            v (Approved)
     +--------------+
     |   PENDING    |
     +--------------+
            |
            v (Submitted to Exchange)
     +--------------+
     |  SUBMITTED   |
     +--------------+
            |
            +------------------------+
            | (Limit / Stop Not Hit) | (Market or Trigger Hit)
            v                        v
     +--------------+         +--------------+
     |   QUEUED     |         |    FILLED    |
     +--------------+         +--------------+
            |                        |
            | (Cancel / Timeout)     v
            v                 [ Position Updated ]
     +--------------+         [ Cash Deducted / Credited ]
     |  CANCELED    |                |
     +--------------+                v
                              [ Bracket Attached ]
                              - Take-Profit Leg
                              - Stop-Loss Leg
                                     |
                                     +--------------------+
                                     |                    |
                                     v (TP Hit)           v (SL Hit)
                              [ Sell @ TP Limit ]   [ Sell @ SL Market ]
                              [ Cancel SL Leg ]     [ Cancel TP Leg ]
                                     |                    |
                                     +---------+----------+
                                               v
                                       +--------------+
                                       |    CLOSED    |
                                       +--------------+
```

### 7.3 Two-Way Position Synchronization & Bracket Orders

- **Atomic Synchronization**: When an order fills, the portfolio position and cash balances are updated, and the backtest engine notifies the strategy via `strategy.update_positions(portfolio.positions)`. This eliminates state divergence where a strategy generates contradictory signals due to unrecorded executions.
- **One-Cancels-Other (OCO) Bracket Orders**: Stop-loss and take-profit child orders are linked to parent entry orders. When one child leg fills, the remaining leg is automatically purged from the order book.

### 7.4 Almgren-Chriss (2000) Optimal Execution Trajectory

For large parent orders that exceed single-bar liquidity limits, `quant.backtest.execution.AlmgrenChrissExecutor` computes the optimal discrete trading trajectory minimizing expected transaction costs and timing risk (variance of capture):

1. **Calculus of Variations Solution**:
   $$x_j = \frac{\sinh(\kappa (T - t_j))}{\sinh(\kappa T)} X$$
   where $X$ is total shares to liquidate, $T$ is the execution horizon, $t_j = j \tau$ is time at step $j$, and $\kappa$ is the urgency parameter:
   $$\kappa \approx \frac{1}{\tau} \text{arccosh}\left(\frac{\tau^2 \lambda \sigma^2}{2 \eta} + 1\right)$$

2. **Temporary vs. Permanent Market Impact**:
   - Permanent price impact permanently shifts the mid-price: $g(v) = \gamma v$.
   - Temporary price impact dissipates after execution: $h(v) = \epsilon \text{sign}(v) + \eta v$.

3. **Trade Velocity and Volume Profile**:
   $$n_j = x_{j-1} - x_j, \quad v_j = \frac{n_j}{\tau}$$

### 7.5 Financing, Short Borrow Fees & Margin Carry Accounting

Institutional quantitative strategies holding long-short or leveraged portfolios incur financing frictions that severely impact net performance:

1. **Short Borrow Fee Accrual**:
   $$C_{\text{borrow}} = \sum_{i \in \text{Shorts}} |w_i| \cdot V_{\text{port}} \cdot \left(\frac{\text{borrow\_fee\_bps}}{10\,000}\right) \cdot \left(\frac{\Delta t}{252}\right)$$
   Deducted daily from cash reserves for all active short equity positions (default: 50 bps annualized).

2. **Cash Credit Interest**:
   $$I_{\text{credit}} = \max(0, \text{Cash}) \cdot \left(\frac{\text{cash\_interest\_bps}}{10\,000}\right) \cdot \left(\frac{\Delta t}{252}\right)$$
   Accrued daily on unallocated positive cash balances (default: 150 bps annualized).

3. **Margin Debit Financing Interest**:
   $$I_{\text{debit}} = \max(0, -\text{Cash}) \cdot \left(\frac{\text{margin\_interest\_bps}}{10\,000}\right) \cdot \left(\frac{\Delta t}{252}\right)$$
   Charged on leveraged negative cash balances (default: 450 bps annualized).

4. **Order Sizing Realities**:
   - `lot_size`: Enforces round lot allocations (e.g., 100 shares for US equities or 1 share for fractional).
   - `min_order_notional`: Discards trivial rebalancing dust trades below economic threshold (default: $100.00).

---

## 8. Feature Engineering Library

The platform includes point-in-time, leak-free feature calculations implemented across four submodules in `quant.features`:

### 8.1 Market Microstructure Features (`quant.features.microstructure`)

- **Roll (1984) Effective Spread**: Measures effective bid-ask spread from the serial covariance of price changes:
  $$S_{\text{Roll}} = 2 \sqrt{-\min(0, \text{Cov}(\Delta P_t, \Delta P_{t-1}))}$$
- **Kyle (1985) Lambda**: Price impact coefficient measuring order flow illiquidity:
  $$\lambda = \frac{\text{Cov}(\Delta P_t, Q_t)}{\text{Var}(Q_t)}$$
- **Amihud (2002) Illiquidity**: Absolute return per dollar volume traded:
  $$ILLIQ_t = \frac{|R_t|}{\text{Price}_t \cdot \text{Volume}_t}$$
- **Corwin-Schultz (2012) Spread**: High-Low bid-ask spread estimator derived from 1-day and 2-day price ranges without requiring intra-day quote data.
- **Order Flow Imbalance (OFI)**: Rolling volume-weighted imbalance measuring aggressive buyer vs seller initiative over a configurable window.

### 8.2 Volatility Estimators (`quant.features.volatility`)

- **Parkinson (1980) Volatility**: High-Low volatility estimator with ~5x greater statistical efficiency than close-to-close estimators:
  $$\sigma_P = \sqrt{\frac{1}{4 \ln 2 \cdot N} \sum_{i=1}^N \left(\ln \frac{H_i}{L_i}\right)^2}$$
- **Garman-Klass (1980) Volatility**: Extends Parkinson by incorporating open and close prices, achieving ~8x greater efficiency:
  $$\sigma_{GK} = \sqrt{\frac{1}{N} \sum_{i=1}^N \left( 0.5 \left(\ln \frac{H_i}{L_i}\right)^2 - (2\ln 2 - 1) \left(\ln \frac{C_i}{O_i}\right)^2 \right)}$$
- **Yang-Zhang (2000) Volatility**: Minimum-variance unbiased estimator handling continuous volatility, overnight opening price jumps, and non-zero drift.
- **Rogers-Satchell (1991) Volatility**: Unbiased volatility estimator that accommodates non-zero drift terms.

### 8.3 Statistical & Time-Series Features (`quant.features.statistical`)

- **Ornstein-Uhlenbeck Half-Life**: Estimates the time required for a mean-reverting price series to return halfway to its long-term equilibrium:
  $$\Delta y_t = \alpha + \lambda y_{t-1} + \epsilon_t \implies t_{1/2} = -\frac{\ln 2}{\lambda} \quad (\text{for } \lambda < 0)$$
- **Hurst Exponent ($H$)**: Rescaled range analysis ($R/S$) measuring long-term memory:
  - $H = 0.5$: Geometric Brownian motion (random walk).
  - $H < 0.5$: Mean-reverting time series.
  - $H > 0.5$: Persistent trending time series.
- **Rolling Z-Score**: Normalizes indicators relative to rolling mean and standard deviation: $Z_t = \frac{X_t - \mu_t}{\sigma_t}$.

### 8.4 Technical Indicators (`quant.features.technical`)

- **Relative Strength Index (RSI)**: Wilder smoothed ratio of average gains to average losses over period $N$.
- **Moving Average Convergence Divergence (MACD)**: Fast EMA (12) minus slow EMA (26) with signal EMA (9).
- **Bollinger Bands**: Rolling SMA (20) with upper and lower bands set at $\pm 2$ rolling standard deviations.
- **Average True Range (ATR)**: Exponential moving average of True Range: $\max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)$.

### 8.5 Information-Driven Bars (`quant.data.bars`)

Standard time-sampled bars (e.g., 1-minute, daily) sample prices at arbitrary intervals, violating the Gaussian return assumption and exacerbating heteroskedasticity. AegisQuant implements information-driven bar aggregation (López de Prado 2018):

1. **Volume Bars (`create_volume_bars`)**:
   Samples a new bar whenever accumulated volume reaches a fixed threshold $V_{\text{target}}$:
   $$T_k = \min \left\{ t > T_{k-1} : \sum_{i=T_{k-1}+1}^t v_i \ge V_{\text{target}} \right\}$$

2. **Dollar Bars (`create_dollar_bars`)**:
   Samples a new bar whenever total dollar notional exchanged reaches $D_{\text{target}}$:
   $$T_k = \min \left\{ t > T_{k-1} : \sum_{i=T_{k-1}+1}^t p_i \cdot v_i \ge D_{\text{target}} \right\}$$
   Stabilizes bar sampling across asset splits, dividends, and secular valuation drifts.

3. **Tick Imbalance Bars (`create_tick_imbalance_bars`)**:
   Monitors the cumulative signed trade imbalance $\theta_t = \sum_{i=1}^t b_i$ (where $b_i = \text{sign}(\Delta p_i)$) against its dynamic expectation:
   $$|\theta_t| \ge E[T] \cdot |2 P[b_t = 1] - 1|$$
   Dynamically accelerates sampling during informed microstructural order flow surges.

---

## 9. Data Validation & Quality Assurance Layer

Market data is verified across 7 integrity tests in `quant.data.validation` before any feature or backtest calculation is executed:

| Validator Function | Integrity Check | Rejection / Failure Condition |
| :--- | :--- | :--- |
| `validate_ohlc_relationships` | Envelope consistency | $High < \max(Open, Close, Low)$ or $Low > \min(Open, Close, High)$. |
| `validate_no_negative_prices` | Price positivity | $P \le 0$ across Open, High, Low, or Close. |
| `validate_no_zero_prices` | Stagnant bar filter | $P = 0$ in any price series. |
| `validate_no_negative_volume` | Volume feasibility | $Volume < 0$. |
| `validate_no_duplicate_timestamps` | Chronological uniqueness | Duplicate timestamps in the index. |
| `validate_no_missing_timestamps` | Trading continuity | Missing business days (with US federal exchange holidays accounted for). |
| `validate_extreme_outliers` | Data jump anomalies | Daily return $|R_t| > 5\sigma$ or non-stationary price spikes. |

---

## 10. Built-in Alpha Strategies & Signal Combinators

All strategies inherit from `quant.backtest.engine.Strategy` and are registered in `quant.strategies.STRATEGY_REGISTRY`:

| Strategy Key | Implementation Class | Economic Rationale & Mechanics | Default Hyperparameters |
| :--- | :--- | :--- | :--- |
| `buy_and_hold` | `BuyAndHoldStrategy` | Equal-weight long position established on bar 1 and held static. Benchmark baseline. | `symbols=None` |
| `momentum` | `MomentumStrategy` | Time-series cross-sectional momentum; ranks assets by past return and holds top quantile. | `lookback=63`, `top_n=5`, `rebalance_freq=21` |
| `mean_reversion` | `MeanReversionStrategy` | Statistical mean reversion; buys assets with RSI < 30 and price below lower Bollinger band. | `lookback=20`, `entry_std=2.0`, `exit_std=0.5` |
| `breakout` | `BreakoutStrategy` | Trend initiation; buys when price crosses above $N$-day Donchian high with ATR stop-loss. | `channel_period=20`, `atr_period=14`, `atr_multiplier=2.0` |
| `macd` | `MACDMomentumStrategy` | Momentum trend-following; MACD line crosses above signal line while price > 200 SMA. | `fast_period=12`, `slow_period=26`, `signal_period=9` |
| `dual_momentum` | `DualMomentumStrategy` | Antonacci dual momentum; relative momentum selects top asset; absolute momentum rotates to cash. | `lookback=252`, `cash_symbol="BIL"`, `rebalance_freq=21` |
| `pair_trading` | `PairTradingStrategy` | Statistical arbitrage; models price ratio z-score between two assets, shorting high and buying low. | `lookback=60`, `entry_z=2.0`, `exit_z=0.5` |

### 10.3 Cross-Sectional Alpha Signal Combinators & Information Coefficient (`quant.strategies.combinator`)

Modern quantitative hedge funds run multi-factor combinations rather than standalone rules. `quant.strategies.combinator` provides production-grade alpha compositing:

1. **Cross-Sectional Z-Score Normalization**:
   $$Z_{i,t} = \frac{S_{i,t} - \mu_t}{\sigma_t}$$
   Transforms raw heterogeneous indicator values across the asset universe into standardized cross-sectional scores with zero mean and unit variance.

2. **Dollar-Neutral Signal Blending**:
   $$w_{\text{raw}, i} = \sum_{k=1}^K \omega_k Z_{i,k}, \quad w_{\text{centered}, i} = w_{\text{raw}, i} - \bar{w}_{\text{raw}}$$
   $$w_{\text{final}, i} = \frac{w_{\text{centered}, i}}{\sum_{j=1}^N |w_{\text{centered}, j}|} \cdot L_{\text{target}}$$
   Guarantees strict dollar neutrality ($\sum w_i = 0$) and enforces target gross leverage ($L_{\text{target}}$).

3. **Information Coefficient (IC) & Information Ratio (IR)**:
   - **Pearson IC**: $IC_t = \text{Corr}(S_t, R_{t+1})$ measuring linear predictive signal efficacy.
   - **Spearman Rank IC**: $\rho_{\text{rank}, t} = 1 - \frac{6 \sum d_i^2}{N(N^2 - 1)}$ measuring monotonic rank predictive power robust to outliers.
   - **Annualized IC IR**: $IR_{IC} = \frac{\text{Mean}(IC)}{\text{Std}(IC)} \cdot \sqrt{252}$, quantifying alpha signal persistence.

---

## 11. Unified Command Line Interface (CLI)

### 11.1 CLI Overview & Command Matrix

AegisQuant provides a single Typer entrypoint (`python -m quant`):

```powershell
uv run python -m quant --help
```

| Command | Primary Function | Primary Options | Output |
| :--- | :--- | :--- | :--- |
| `version` | Display system & runtime versions | None | Environment report |
| `hello` | Quick operational health probe | None | Readiness status |
| `show-config` | Parse & inspect YAML configuration | `--config-path` | Masked JSON config |
| `backtest` | Execute automated strategy backtest | `-s`, `--symbols`, `--start`, `--end`, `-c`, `-p` | Scorecard + DSR/PSR |
| `benchmark` | Run cross-strategy replication | `--seed`, `--trials` | HTML/JSON reports |
| `download` | Ingest and cache market data | `--symbols`, `--start`, `--end`, `--provider` | Caching metrics |
| `dashboard` | Launch Streamlit web portal | `--port` | Local URL |

---

### 11.2 Command Reference & Options

#### `python -m quant version`

```powershell
uv run python -m quant version
```
```
AegisQuant Research Platform v0.2.0
Python: 3.12.x
Status: Production-Ready
```

#### `python -m quant hello`

```powershell
uv run python -m quant hello
```
```
AegisQuant platform ready.
```

#### `python -m quant show-config`

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--config-path` | None | `Path` | `configs/development.yaml` | Path to target YAML configuration file |

```powershell
uv run python -m quant show-config --config-path configs/backtest.yaml
```

#### `python -m quant backtest`

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--strategy` | `-s` | `str` | `"momentum"` | Strategy key registered in `STRATEGY_REGISTRY` |
| `--symbols` | None | `str` | `"NIFTYBEES.NS,BANKBEES.NS"` | Comma-separated ticker symbols |
| `--start` | None | `str` | `"2022-01-01"` | Start date in ISO format (`YYYY-MM-DD`) |
| `--end` | None | `str` | `"2023-12-31"` | End date in ISO format (`YYYY-MM-DD`) |
| `--capital` | `-c` | `float` | `100000.0` | Initial portfolio cash balance (INR) |
| `--provider` | `-p` | `str` | `"mock"` | Data provider (`mock`, `parquet`, `yfinance`, `bhavcopy`) |

```powershell
uv run python -m quant backtest --strategy momentum --symbols NIFTYBEES.NS,BANKBEES.NS,JUNIORBEES.NS --start 2022-01-01 --end 2023-12-31 --capital 100000 --provider mock
```
```
Running backtest for 'momentum' on ['NIFTYBEES.NS', 'BANKBEES.NS', 'JUNIORBEES.NS'] from 2022-01-01 to 2023-12-31...
--------------------------------------------------
Final Equity:        ₹118,450.20
Total Return:        +18.45%
Sharpe Ratio:        1.32
Sortino Ratio:       1.85
Max Drawdown:        14.20%
Total Fills:         42
Probabilistic Sharpe: 98.4%
Deflated Sharpe:     96.2% (Exp Max SR: 0.85)
--------------------------------------------------
```

#### `python -m quant benchmark`

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--seed` | None | `int` | `42` | Random seed for bootstrap reproducibility |
| `--trials` | None | `int` | `7` | Number of candidate strategy trials for DSR calculation |

```powershell
uv run python -m quant benchmark --seed 42 --trials 7
```

#### `python -m quant download`

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--symbols` | None | `str` | `"NIFTYBEES.NS,BANKBEES.NS,JUNIORBEES.NS"` | Comma-separated ticker symbols |
| `--start` | None | `str` | `"2020-01-01"` | Ingestion start date (`YYYY-MM-DD`) |
| `--end` | None | `str` | `"2023-12-31"` | Ingestion end date (`YYYY-MM-DD`) |
| `--provider` | None | `str` | `"mock"` | Ingestion provider driver |

```powershell
uv run python -m quant download --symbols NIFTYBEES.NS,BANKBEES.NS,JUNIORBEES.NS --start 2020-01-01 --end 2023-12-31 --provider mock
```

#### `python -m quant dashboard`

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--port` | None | `int` | `8501` | TCP port to host Streamlit on |

```powershell
uv run python -m quant dashboard --port 8501
```

---

## 12. Platform Launchers & Helper Scripts Reference

AegisQuant provides root execution launchers (`run.bat` and `run.sh`) alongside specialized standalone Python workflows under `scripts/`.

### 12.1 Interactive Root Launchers (`run.bat` and `run.sh`)

Both launcher scripts automatically resolve `src` on `PYTHONPATH` and detect the best available runner (`uv run`, `.venv`, or system Python).

#### Interactive Menu Mode
- **Windows**: Double-click `run.bat` or run `.\run.bat` in Command Prompt / PowerShell.
- **macOS / Linux**: Run `./run.sh` in terminal.

Both display the centralized 9-option interactive workflow menu:

```
==================================================================
      AegisQuant - Institutional Quantitative Platform
==================================================================

Please select an execution workflow:

  [1] Start Production API Server (FastAPI @ http://localhost:8000)
  [2] View Platform Status and System Configuration
  [3] Run Event-Driven Backtest Simulation
  [4] Run Cross-Strategy Benchmark Suite (PSR, DSR, Bootstrap)
  [5] Ingest Market Data (Mock / Parquet / Bhavcopy / Yahoo Finance)
  [6] Execute Full Automated Test Suite (333 Tests via Pytest)
  [7] Run Static Linting and Type Verification (Ruff and Mypy)
  [8] Launch Interactive Research Portal (Streamlit @ :8501)
  [9] Exit
```

#### Direct Non-Interactive CLI Mode
Both scripts accept command arguments directly for headless execution or automated CI scripting:

```powershell
# Windows
.\run.bat cli           # Display sanitized configuration
.\run.bat test          # Execute all 333 automated tests
.\run.bat lint          # Execute Ruff and Mypy static analysis
.\run.bat benchmark     # Run official 2018-2024 cross-strategy benchmark on Indian ETFs
.\run.bat backtest      # Run default buy_and_hold simulation
.\run.bat api           # Start production FastAPI server
.\run.bat dashboard     # Launch Streamlit dashboard on :8501

# macOS / Linux
./run.sh cli
./run.sh test
./run.sh lint
./run.sh benchmark
./run.sh backtest
./run.sh api
./run.sh dashboard
```

### 12.2 Modular Workflow Scripts

In addition to the root launchers and unified Typer CLI, modular standalone scripts are maintained under `scripts/`:

```powershell
# 1) Download market data directly to cache
uv run python scripts/download_data.py --symbols NIFTYBEES.NS BANKBEES.NS --start 2020-01-01 --end 2023-12-31 --provider yfinance

# 2) Validate market data quality against NSE trading calendar
uv run python scripts/validate_data.py --symbols NIFTYBEES.NS --start 2020-01-01 --end 2023-12-31

# 3) Execute single strategy backtest and generate an HTML report
uv run python scripts/run_backtest.py --strategy dual_momentum --start 2020-01-01 --end 2023-12-31 --report

# 4) Run walk-forward optimization with hyperparameter grid search
uv run python scripts/run_backtest.py --strategy momentum --walk-forward --start 2018-01-01 --end 2023-12-31

# 5) Execute an experiment tracked in SQLite
uv run python scripts/run_research.py --config configs/research.yaml --strategy mean_reversion

# 6) Re-generate HTML/Markdown report from existing experiment artifacts
uv run python scripts/generate_report.py --results reports/experiments/<exp_id> --format html

# 7) Execute the official cross-strategy benchmark suite on Indian ETF universe
uv run python scripts/run_benchmark.py --start 2018-01-01 --end 2024-12-31 --symbols NIFTYBEES.NS JUNIORBEES.NS BANKBEES.NS GOLDBEES.NS LIQUIDBEES.NS --capital 100000 --report-name official_benchmark_report
```

---

## 13. End-to-End Programmatic Research Workflow

The following script demonstrates a complete end-to-end Python research workflow utilizing convex portfolio constraints, institutional risk analytics, and factor decomposition:

```python
"""Complete end-to-end programmatic research workflow."""
import pandas as pd
from quant.analytics import (
    calculate_block_bootstrap_ci,
    calculate_cornish_fisher_var,
    calculate_cvar,
    calculate_dsr,
    calculate_gain_to_pain,
    calculate_max_drawdown,
    calculate_omega,
    calculate_psr,
    calculate_sharpe,
    calculate_sortino,
    calculate_tail_ratio,
    calculate_var,
)
from quant.backtest.engine import BacktestConfig, BacktestEngine
from quant.data import download_data
from quant.portfolio.construction import PortfolioConstraints
from quant.risk.factors import StatisticalFactorRiskModel
from quant.strategies import create_strategy

# 1. Ingest multi-asset market data
symbols = ["NIFTYBEES.NS", "BANKBEES.NS", "JUNIORBEES.NS"]
data = download_data(symbols, start_date="2022-01-01", end_date="2023-12-31", provider="mock")

# 2. Instantiate alpha strategy with parameters
strategy = create_strategy("momentum", lookback=63, top_n=2, rebalance_freq=21)

# 3. Configure backtest engine with bounded simplex constraints and carry accounting
config = BacktestConfig(
    initial_capital=100_000.0,
    borrow_fee_bps=50.0,       # 50 bps short borrow fee
    cash_interest_bps=150.0,   # 150 bps unallocated cash interest credit
    margin_interest_bps=450.0, # 450 bps margin financing interest
)
config.portfolio_constraints = PortfolioConstraints(
    max_position=1.0,          # Single asset can take up to 100% if only one active signal
    max_gross_exposure=1.0,    # Strict 100% gross exposure limit
    max_net_exposure=1.0,
    long_only=True,
)

# 4. Execute backtest
engine = BacktestEngine(config)
engine.set_strategy(strategy)
results = engine.run(data)

# 5. Extract equity and returns
equity = results["equity_curve"]
returns = results["returns"]
fills = results.get("fills", [])

# 6. Compute performance, higher moments, and statistical significance
sharpe = calculate_sharpe(returns)
sortino = calculate_sortino(returns)
omega = calculate_omega(returns)
tail_ratio = calculate_tail_ratio(returns)
gain_to_pain = calculate_gain_to_pain(returns)
max_dd = calculate_max_drawdown(equity)

var_95 = calculate_var(returns, confidence=0.95)
cvar_95 = calculate_cvar(returns, confidence=0.95)
cf_var_95 = calculate_cornish_fisher_var(returns, confidence=0.95)

psr_result = calculate_psr(returns, benchmark_sr=0.0)
dsr_result = calculate_dsr(returns, n_trials=7)
bootstrap_ci = calculate_block_bootstrap_ci(returns, block_length=20, n_bootstraps=1000)
sharpe_ci = bootstrap_ci["sharpe"]

# 7. Statistical Multi-Factor Risk Decomposition (PCA / SVD)
close_prices = pd.DataFrame({s: data[s]["close"] for s in symbols}).dropna()
asset_returns = close_prices.pct_change().dropna()
factor_model = StatisticalFactorRiskModel(n_factors=2)
factor_model.fit(asset_returns)
port_weights = pd.Series(1.0 / len(symbols), index=symbols)
decomp = factor_model.decompose_risk(port_weights)

# 8. Display institutional scorecard
print("=" * 60)
print("             AEGISQUANT INSTITUTIONAL SCORECARD")
print("=" * 60)
print(f"Final Equity:             ₹{results.get('final_equity', 0):,.2f}")
print(f"Total Return:             {results.get('total_return', 0) * 100:+.2f}%")
print(f"Sharpe Ratio:             {sharpe:.2f} (95% CI: [{sharpe_ci.lower_ci:.2f}, {sharpe_ci.upper_ci:.2f}])")
print(f"Sortino Ratio:            {sortino:.2f}")
print(f"Omega Ratio:              {omega:.2f}")
print(f"Tail Ratio (95/5):        {tail_ratio:.2f}")
print(f"Gain-to-Pain Ratio:       {gain_to_pain:.2f}")
print(f"Max Drawdown:             {max_dd * 100:.2f}%")
print(f"Value at Risk (95%):      {var_95 * 100:.2f}%")
print(f"Cornish-Fisher VaR (95%): {cf_var_95 * 100:.2f}%")
print(f"Expected Shortfall (95%): {cvar_95 * 100:.2f}%")
print(f"Systematic Factor Risk:   {decomp.systematic_risk_pct:.1f}%")
print(f"Idiosyncratic Risk:       {decomp.idiosyncratic_risk_pct:.1f}%")
print(f"Probabilistic Sharpe:     {psr_result.psr * 100:.1f}%")
print(f"Deflated Sharpe:          {dsr_result.dsr * 100:.1f}% (Hurdle: {dsr_result.expected_max_sharpe:.2f})")
print(f"Statistically Significant:{dsr_result.is_significant}")
print("=" * 60)
```

---

## 14. Production REST API (FastAPI)

```powershell
uv run python -m quant.production.api    # Binds to 0.0.0.0:8000
```

### 14.1 Security Model & Fail-Closed Authentication

- **Fail-Closed by Default**: When `ENVIRONMENT=production`, the service verifies the presence of `QUANT_API_KEY` at startup. If unset, server initialization is aborted immediately.
- **Constant-Time Verification**: API tokens are validated via `hmac.compare_digest` to prevent timing attacks.
- **Boundary Exception Sanitization**: Unhandled exceptions are intercepted by middleware. Detailed stack traces are logged internally, while clients receive a sanitized response:
  ```json
  {"error": "Internal server error", "request_id": "c7a82b9e-1a2b-3c4d-5e6f-7a8b9c0d1e2f", "status_code": 500}
  ```
- **Security Headers**: Injects `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `X-XSS-Protection: 1; mode=block`.
- **Sliding-Window Rate Limiter**: Enforces client request limits per minute, returning `429 Too Many Requests` when breached.

### 14.2 Endpoints Reference & Schemas

| HTTP Method | Route | Authorization | Functionality |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Aggregate system uptime and health status. |
| `GET` | `/health/{check_name}` | Public | Detailed health check for a specific subsystem. |
| `GET` | `/metrics` | Public | Prometheus text-format scrape endpoint. |
| `GET` | `/ready` / `/live` | Public | Kubernetes container liveness/readiness probes. |
| `GET` | `/docs` / `/redoc` | Public | Interactive OpenAPI / Swagger UI. |
| `POST` | `/api/v1/backtest` | Protected | Execute event-driven backtest with trade fills and DSR. |
| `POST` | `/api/v1/ml/experiment` | Protected | Train and evaluate an ML model pipeline. |
| `POST` | `/api/v1/ml/compare` | Protected | Benchmark multiple ML classifiers/regressors. |
| `POST` | `/api/v1/data/download` | Protected | Ingest and cache market data. |
| `GET` | `/api/v1/data/validate/{symbol}` | Protected | Validate market data quality for a symbol. |
| `GET` | `/api/v1/config` | Protected | View sanitized system configuration (secrets masked). |

#### Sample `/api/v1/backtest` Request

```bash
curl -X POST "http://localhost:8000/api/v1/backtest" \
  -H "Authorization: Bearer <YOUR_QUANT_API_KEY>" \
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

#### Sample Response Payload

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
    "num_fills": 42,
    "fills": [
      {
        "symbol": "NIFTYBEES.NS",
        "side": "BUY",
        "quantity": 250.0,
        "price": 172.50,
        "commission": 2.15,
        "timestamp": "2022-01-03T09:15:00"
      }
    ]
  }
}
```

### 14.3 Telemetry, Metrics & Middleware

The `/metrics` endpoint exports Prometheus counters, gauges, and histograms:
- `http_requests_total{method, endpoint, status}`
- `http_request_duration_seconds{endpoint}`
- `backtest_executions_total{strategy, status}`
- `portfolio_equity_gauge{strategy}`

### 14.4 Institutional Portfolio, Risk & ML Endpoints

AegisQuant exposes low-latency quantitative calculation endpoints:

#### 1. Portfolio Optimization (`POST /api/v1/portfolio/optimize`)
Optimizes asset allocations across 9 mathematical models:
- Models: `hrp`, `black_litterman`, `mean_cvar`, `max_diversification`, `mean_variance`, `risk_parity`, `min_variance`, `equal_weight`, `inverse_variance`.
- Constraints: `max_position`, `min_position`, `max_gross_exposure`, `long_only`, `target_return`, `confidence_level`.
- Payloads: Historical asset return matrix, benchmark market weights, and Bayesian view vectors $P, Q$.

#### 2. Statistical Factor Decomposition (`POST /api/v1/risk/factors`)
Extracts latent systematic risk factors using Truncated SVD / PCA on cross-sectional returns:
- Output: Factor variance explained ratios, asset beta loadings $B_{N \times K}$, systematic risk %, and idiosyncratic risk %.

#### 3. Sector & Macro Stress Testing (`POST /api/v1/risk/stress`)
Simulates non-linear market crises and idiosyncratic sector shocks:
- Parameters: `market_shock` (e.g., -0.15), `vol_shock` (e.g., 1.50), and `sector_shocks` (e.g., `{"Technology": -0.20, "Healthcare": +0.10}`).
- Propagation: Calculates stressed portfolio equity, dollar loss, and asset-level PnL attribution.

#### 4. AFML Triple-Barrier Labeling (`POST /api/v1/ml/labeling/triple-barrier`)
Labels raw price series for supervised machine learning classification:
- Parameters: `pt_multiplier` (profit-taking), `sl_multiplier` (stop-loss), `max_holding_bars` (vertical time barrier), `volatility_lookback`.
- Output: Discrete class labels ($+1$ for profit target hit, $-1$ for stop-loss hit, $0$ for time expiry), label touch timestamps, and realized return.

---

## 15. Interactive Research Dashboard (Streamlit)

Launch the interactive portal:

```powershell
uv run python -m quant dashboard --port 8501
```

```
==================================================================================
                           AEGISQUANT RESEARCH PORTAL
==================================================================================
 [ SIDEBAR CONTROLS ]        [ HEADLINE SCORECARDS ]
 Symbols:  [ NIFTYBEES.NS ]  +----------------+----------------+----------------+
 Start:    [ 2022-01-01 ]    | Final Equity   | Total Return   | Sharpe Ratio   |
 End:      [ 2023-12-31 ]    | ₹118,450.20    | +18.45%        | 1.32           |
 Provider: [ mock       ]    +----------------+----------------+----------------+
 Strategy: [ momentum   ]    | Sortino Ratio  | Max Drawdown   | Deflated SR    |
                             | 1.85           | 14.20%         | 96.2% (PASS)   |
 [ Action: RUN ]             +----------------+----------------+----------------+
----------------------------------------------------------------------------------
 [ TAB 1: Equity Curve ]       Interactive Plotly cumulative equity time-series
 [ TAB 2: Drawdown ]           Peak-to-trough underwater area chart with durations
 [ TAB 3: Returns Dist ]       Frequency histogram with daily mean and variance
 [ TAB 4: Risk & Significance] VaR (95/99), CVaR (95/99), PSR, DSR, and Hurdle
 [ TAB 5: Strategy & Trades ]  Paginated FIFO trade ledger table with fees & PnL
==================================================================================
```

---

## 16. Machine Learning & Walk-Forward Optimization

### 16.1 TimeSeriesCV with Purging and Embargo

Standard cross-validation leaks information when applied to financial time series. AegisQuant enforces strict separation through `TimeSeriesCV` (`quant.ml`):

```
Fold 1:  [== Train ==]  [P] [== Val ==]  [E]
Fold 2:  [==== Train ====]  [P] [== Val ==]  [E]
Fold 3:  [====== Train ======]  [P] [== Val ==]  [E]

Legend: [P] = Purge Window (eliminates label overlap)
        [E] = Embargo Window (eliminates post-event auto-correlation)
```

- **Purge Window**: Drops samples in the training set whose label horizons overlap with the start of the validation set.
- **Embargo Window**: Drops samples immediately following the validation set to prevent autoregressive information leakage into subsequent folds.

### 16.2 Online Adaptive Ensembles

Financial markets experience non-stationary volatility regimes. The `OnlineEnsemble` architecture adaptively balances multiple learners:
- Passive-Aggressive SGD models adjusting instantly to structural shifts.
- Random Forest ensembles capturing non-linear feature interactions.
- Dynamic weighting allocating higher inference influence to recent top-performing models.

### 16.3 Concept Drift Monitoring

The platform continuously evaluates distribution stability:
- **Kolmogorov-Smirnov (KS) Test**: Compares historical vs live feature distributions.
- **Population Stability Index (PSI)**: Quantifies shift in prediction bins ($PSI > 0.25$ triggers automated model retraining).

### 16.4 Advances in Financial Machine Learning (AFML) Protocols (`quant.ml`)

AegisQuant incorporates the institutional machine learning methodologies developed by Marcos López de Prado (2018):

#### 1. Triple-Barrier Method (`quant.ml.labeling.triple_barrier_labeling`)
Replaces fixed-time horizon labeling with dynamic volatility-scaled path-dependent barriers:
- **Upper Barrier (Profit-Taking)**: $P_{\text{upper}} = P_{t_0} \cdot (1 + \text{pt\_mult} \cdot \sigma_t)$
- **Lower Barrier (Stop-Loss)**: $P_{\text{lower}} = P_{t_0} \cdot (1 - \text{sl\_mult} \cdot \sigma_t)$
- **Vertical Barrier (Holding Expiration)**: $t_1 = t_0 + \Delta t_{\max}$
Returns the first barrier touched: $+1$ (profit target achieved), $-1$ (stop-loss triggered), or $0$ (time elapsed).

#### 2. Meta-Labeling Architecture (`quant.ml.labeling.apply_meta_labeling`)
Decouples trade direction from trade sizing and filtering:
- **Primary Model**: Generates trade side $y^* \in \{-1, +1\}$ (e.g., trend-following moving average cross).
- **Secondary Model**: Classifies binary outcome $z \in \{0, 1\}$ (should the primary model trade be taken?):
  $$z = 1 \quad \text{if } y^* \cdot r > 0, \quad 0 \quad \text{otherwise}$$
Eliminates false-positive trades and enables position sizing scaled by secondary model probability.

#### 3. Fractional Differentiation (`quant.ml.fractional.fractional_diff`)
Standard integer differencing ($d=1$) removes non-stationarity but obliterates all memory (mean reversion, long memory). Fractional differentiation achieves stationarity while preserving memory:
- **Binomial Series Expansion**:
  $$(1 - B)^d = \sum_{k=0}^\infty (-1)^k \binom{d}{k} B^k = 1 - d B + \frac{d(d-1)}{2!} B^2 - \frac{d(d-1)(d-2)}{3!} B^3 + \dots$$
- **Fast Fractional Differentiation (FFD)**: Truncates weights where $|w_k| < \tau$ (default: $10^{-4}$) to eliminate memory loss from finite historical lengths.
- **Optimal Order Search (`find_optimal_d`)**: Runs an Augmented Dickey-Fuller (ADF) grid search across $d \in [0, 1]$ to identify the minimum degree $d^*$ yielding a stationary series ($p < 0.05$).

---

## 17. Multi-Factor Risk & Sector Stress Testing

### 17.1 Statistical Factor Risk Models (PCA / SVD) (`quant.risk.factors.StatisticalFactorRiskModel`)

Decomposes cross-sectional asset returns into orthogonal systematic statistical factors and asset-specific idiosyncratic risks:
$$R_{T \times N} - \bar{R} = F_{T \times K} B^T_{N \times K} + \epsilon_{T \times N}$$
$$\Sigma_{\text{model}} = B \Sigma_F B^T + D_{\epsilon}$$
where:
- $F$ is the matrix of standardized factor returns extracted via Truncated Singular Value Decomposition (SVD).
- $B$ is the factor beta loadings matrix estimated via multivariate OLS.
- $D_{\epsilon} = \text{diag}(\text{Var}(\epsilon_1), \dots, \text{Var}(\epsilon_N))$ is the diagonal idiosyncratic risk matrix.
- Systematic Risk % $= \frac{w^T (B \Sigma_F B^T) w}{w^T \Sigma_{\text{model}} w} \times 100$.

### 17.2 Macro Factor Risk Models (Multivariate OLS) (`quant.risk.factors.MacroFactorRiskModel`)

Projects portfolio returns onto observable market indices and macroeconomic risk factors:
$$R_i = \alpha_i + \beta_{i,1} F_1 + \beta_{i,2} F_2 + \dots + \beta_{i,K} F_K + \epsilon_i$$
Computes factor-specific dollar risk, portfolio beta to market benchmarks, and residual tracking error.

### 17.3 Dynamic Sector Stress Propagation (`quant.risk.engine.RiskEngine`)

Simulates non-linear market crises by perturbing market volatility and propagating sector-specific shocks through asset positions:
$$V_{\text{stressed}} = V_{\text{cash}} + \sum_{i=1}^N Q_i \cdot P_i \cdot (1 + \text{market\_shock} + \text{sector\_shocks}[S_i])$$
Enables granular evaluation of asymmetric drawdowns across technology crashes, energy supply disruptions, or flight-to-safety regimes.

---

## 18. Institutional Performance Metrics & Brinson Attribution (`quant.analytics`)

### 18.1 Advanced Performance Ratios

| Metric | Mathematical Formula | Purpose / Interpretation |
| :--- | :--- | :--- |
| **Omega Ratio** | $\frac{\int_L^\infty (1 - F(r)) dr}{\int_{-\infty}^L F(r) dr}$ | Probability-weighted ratio of gains versus losses above hurdle $L=0$. Captures higher moments. |
| **Tail Ratio** | $\frac{P_{95}(R)}{\|P_5(R)\|}$ | Ratio of right-tail upside (95th percentile) to left-tail downside risk (5th percentile). |
| **Gain-to-Pain Ratio** | $\frac{\sum R_i}{\sum \|R_i^-\|}$ | Jack Schwager ratio of cumulative sum of returns to cumulative absolute losses. |
| **Treynor Ratio** | $\frac{R_p - r_f}{\beta_p}$ | Excess return earned per unit of systematic market risk ($\beta$). |
| **Information Ratio** | $\frac{R_p - R_b}{\sigma(R_p - R_b)}$ | Active return per unit of benchmark tracking error. |

### 18.2 Higher-Moment & Non-Parametric Risk

- **Cornish-Fisher VaR & CVaR**: Adjusts standard Gaussian quantiles for empirical skewness ($S$) and kurtosis ($K$):
  $$z_{CF} = z_\alpha + \frac{1}{6}(z_\alpha^2 - 1)S + \frac{1}{24}(z_\alpha^3 - 3z_\alpha)K - \frac{1}{36}(2z_\alpha^3 - 5z_\alpha)S^2$$
- **Monte Carlo VaR & CVaR**: Simulates 10,000 geometric Brownian motion forward paths with empirical drift $\mu$ and covariance $\Sigma$, deriving the non-parametric empirical quantile distribution.

### 18.3 Brinson-Fachler Performance Attribution (`calculate_brinson_attribution`)

Decomposes portfolio excess return over a benchmark across $K$ economic sectors into three distinct decision effects:
$$\text{Active Return} = R_p - R_b = \text{Allocation Effect} + \text{Selection Effect} + \text{Interaction Effect}$$
1. **Allocation Effect**: Value added by overweighting outperforming sectors:
   $$A_k = (w_{p,k} - w_{b,k}) \cdot (R_{b,k} - R_b)$$
2. **Selection Effect**: Value added by picking superior stocks within a sector:
   $$S_k = w_{b,k} \cdot (R_{p,k} - R_{b,k})$$
3. **Interaction Effect**: Joint effect of active allocation and active stock selection:
   $$I_k = (w_{p,k} - w_{b,k}) \cdot (R_{p,k} - R_{b,k})$$

---

## 19. Operational Security & Look-Ahead Audit Standards

AegisQuant enforces operational security and look-ahead verification protocols:

### 10-Point Look-Ahead Audit Checklist
1. **Point-in-Time Data**: All indicators at bar $t$ use data from $[0, t]$ strictly.
2. **Lagged Execution**: Signals calculated from bar $t$ close are executed on bar $t+1$.
3. **Out-of-Sample Scalers**: Preprocessing transformers (z-scores, min-max) are fit strictly on training splits and applied forward.
4. **Corporate Actions**: Historical prices use split/dividend auto-adjusted figures to eliminate artificial price jumps.
5. **Hyperparameter Selection**: Grid searches are evaluated strictly on validation sets; test sets remain untouched until final evaluation.
6. **No Future Leakage in OFI**: Order flow imbalance is computed on past volume bars strictly.
7. **Ornstein-Uhlenbeck Fit**: Half-life regressions are fit on series levels without look-ahead differencing.
8. **Purged Cross-Validation**: Eliminates cross-fold information leakage.
9. **No Shuffled Splits**: Shuffled K-Fold is prohibited for financial time-series.
10. **Verified Timestamps**: Bar timestamps represent period ends, not future period starts.

### Secrets Redaction Architecture
All sensitive fields (`password`, `secret_key`, `api_key`, `sentry_dsn`) inherit from masked string types. The system automatically redacts values with `***` across:
- Dataclass string representations (`__repr__`, `__str__`).
- JSON serialization boundaries.
- Structured logging handlers (`structlog`).

### 19.3 Statutory Indian Cost Configuration Schema

AegisQuant exposes a declarative YAML configuration specification (`configs/backtest.yaml`) fully localized for Indian exchange trading:

```yaml
# configs/backtest.yaml
market:
  currency: "INR"
  lot_sizes: {}
  calendar: "NSE"
  trading_hours:
    open: "09:15"
    close: "15:30"
    timezone: "Asia/Kolkata"

backtest:
  initial_capital: 100000.0
  use_indian_costs: true
  circuit_breaker_band_pct: 0.20  # 20% price band halt rejection
  trade_type: "EQUITY_DELIVERY"   # EQUITY_DELIVERY | EQUITY_INTRADAY | FUTURES | OPTIONS

indian_costs:
  enabled: true
  stt_effective_date: "2024-01-01"
  stt_equity_delivery_buy: 0.001       # 0.10%
  stt_equity_delivery_sell: 0.001      # 0.10%
  stt_equity_intraday_sell: 0.00025    # 0.025%
  stt_futures_sell: 0.0002             # 0.02% pre-2026 / 0.05% post-2026
  stt_options_sell: 0.001              # 0.10% pre-2026 / 0.15% post-2026 on premium
  stamp_duty_buy: 0.00015              # 0.015% delivery buy
  stamp_duty_intraday_buy: 0.00003     # 0.003% intraday buy
  stamp_duty_futures_buy: 0.00002      # 0.002% futures buy
  stamp_duty_options_buy: 0.00003      # 0.003% options premium buy
  exchange_txn_charge: 0.0000325       # 0.00325% NSE turnover charge
  sebi_turnover_fee: 0.000001          # ₹10 / crore
  gst_rate: 0.18                       # 18% GST on (Brokerage + Txn Charges)
  dp_charge_per_scrip: 15.0            # ₹15.0 per scrip per sell day (CDSL/NSDL)
  brokerage_per_order: 0.0             # Discount broker free delivery model
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `market.currency` | `str` | `"INR"` | Base reporting currency (`INR`) |
| `market.calendar` | `str` | `"NSE"` | Holiday calendar enforcing NSE circular holidays & Muhurat trading |
| `use_indian_costs` | `bool` | `true` | Enables statutory Indian tax & fee calculation |
| `circuit_breaker_band_pct` | `float` | `0.20` | Dynamic halt rejection threshold (supports `0.02`, `0.05`, `0.10`, `0.20`) |
| `trade_type` | `str` | `"EQUITY_DELIVERY"` | Statutory tax classification (`EQUITY_DELIVERY`, `EQUITY_INTRADAY`, `FUTURES`, `OPTIONS`) |
| `stt_effective_date` | `str` | `"2024-01-01"` | Base date for statutory STT rate lookup |
| `dp_charge_per_scrip` | `float` | `15.0` | Flat DP charge applied once per scrip per sell day |
| `gst_rate` | `float` | `0.18` | Statutory 18% GST applied strictly to brokerage and exchange charges |

---

## 20. Installation & Environment Configuration

### Prerequisites
- Python 3.12 or higher
- Git
- [`uv`](https://docs.astral.sh/uv/) (recommended) or standard `venv`

### Option 1: Fast Setup via `uv` (Recommended)

```powershell
# 1. Clone repository
git clone <repo_url> AegisQuant
cd AegisQuant

# 2. Synchronize virtual environment with dev dependencies
uv sync --all-extras --dev

# 3. Verify platform status
uv run python -m quant version
uv run pytest -q
```

### Option 2: Standard Virtualenv Setup

```powershell
# 1. Create and activate environment
python -m venv .venv
.\.venv\Scripts\activate       # Windows
# source .venv/bin/activate    # Linux / macOS

# 2. Install editable package with live provider extras
pip install -e ".[live]"
pip install ruff mypy pytest pytest-cov
```

### Environment Configuration (`.env`)

```powershell
# Windows
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

| Parameter | Purpose | Default |
| :--- | :--- | :--- |
| `QUANT_API_KEY` | Secret token for REST API authentication | Unset (required in production) |
| `ENVIRONMENT` | Runtime profile (`development` / `production`) | `development` |
| `API_HOST` / `API_PORT` | FastAPI network bind address and listening port | `0.0.0.0` / `8000` |
| `CORS_ORIGINS` | Comma-separated allowed CORS origins | `http://localhost:3000,http://localhost:8000` |
| `LOG_LEVEL` | Log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | `INFO` |

### 20.4 Quickstart: End-to-End Indian Quant Workflow

```powershell
# 1. Display active Indian market configuration
uv run python -m quant show-config --config-path configs/backtest.yaml

# 2. Execute backtest on Indian ETF proxies with statutory costs
uv run python -m quant backtest --strategy momentum --symbols NIFTYBEES.NS,BANKBEES.NS,JUNIORBEES.NS --start 2022-01-01 --end 2023-12-31 --capital 100000

# 3. Execute cross-strategy replication with DSR across Indian multi-asset basket
uv run python -m quant benchmark --seed 42 --trials 7

# 4. Ingest Bhavcopy market data with delivery percentage
uv run python -m quant download --symbols NIFTYBEES.NS,BANKBEES.NS --provider bhavcopy

# 5. Launch interactive research portal
uv run python -m quant dashboard --port 8501
```

---

## 21. Quality Assurance, Linting & Test Suite

AegisQuant maintains an automated test suite comprising **333 tests** across unit, integration, risk, microstructure, calendar, and statutory cost layers:

```powershell
# Execute the full test suite
uv run pytest

# Execute tests with duration timings
uv run pytest -v --durations=10

# Generate terminal coverage report
uv run pytest --cov=quant --cov-report=term-missing

# Run static linting with Ruff
uv run ruff check .

# Run static type checking with Mypy
uv run mypy src/quant
```

Continuous integration runs on every push and pull request against Ubuntu and Windows environments via GitHub Actions (`.github/workflows/ci.yml`).

---

## 22. Contributing & Development Standards

1. **Static Analysis Compliance**: All commits must pass `ruff check .` and `mypy src/quant` with zero errors.
2. **Test Coverage**: New features or strategies must include comprehensive unit and integration tests under `tests/`.
3. **No Look-Ahead**: Any new signal or feature must be audited against the 10-point look-ahead checklist.
4. **No Emojis**: Strictly no emojis in code, docstrings, commit messages, or documentation.
5. **Conventional Commits**: Format commit messages with semantic prefixes: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`.

---

## 23. License

Proprietary — Internal institutional use only. All rights reserved.