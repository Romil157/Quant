#!/usr/bin/env bash
# AegisQuant Platform Launcher (macOS / Linux).
# Mirrors run.bat — executes workflows using uv, .venv, or system Python.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/src:${PYTHONPATH:-}"

run_python () {
    if command -v uv >/dev/null 2>&1; then
        uv run python "$@"
        return $?
    fi
    if [ -x "${SCRIPT_DIR}/.venv/bin/python" ]; then
        "${SCRIPT_DIR}/.venv/bin/python" "$@"
        return $?
    fi
    if command -v python3 >/dev/null 2>&1; then
        python3 "$@"
        return $?
    fi
    if command -v python >/dev/null 2>&1; then
        python "$@"
        return $?
    fi
    echo "No Python interpreter found. Please install uv or configure .venv." >&2
    return 1
}

api () {
  echo "Starting Production API Server..."
  echo "API Documentation: http://localhost:8000/docs (Ctrl+C to stop)"
  run_python -m quant.production.api
}

cli () {
  echo "Retrieving Quant System Configuration and Status..."
  run_python -m quant show-config
}

backtest () {
  echo "Executing Event-Driven Backtest Simulation (buy_and_hold)..."
  run_python scripts/run_backtest.py --config configs/backtest.yaml --strategy buy_and_hold
}

benchmark () {
  echo "Executing Cross-Strategy Benchmark Suite with DSR and PSR..."
  run_python scripts/run_benchmark.py --start 2018-01-01 --end 2024-12-31 --symbols NIFTYBEES.NS JUNIORBEES.NS BANKBEES.NS GOLDBEES.NS LIQUIDBEES.NS
}

download () {
  echo "Ingesting Sample Market Data (mock)..."
  run_python scripts/download_data.py --symbols RELIANCE.NS TCS.NS INFY.NS \
      --start 2023-01-01 --end 2023-12-31 --provider mock
}

tests () {
  echo "Executing Full Automated Test Suite (Pytest)..."
  run_python -m pytest
}

lint () {
  echo "Executing Static Analysis (Ruff and Mypy)..."
  run_python -m ruff check .
  run_python -m mypy src/quant
}

dashboard () {
  echo "Launching Interactive Streamlit Portal at http://localhost:8501 ..."
  run_python -m streamlit run dashboard/app.py
}

menu () {
  clear
  cat <<EOF
==================================================================
      AegisQuant - Institutional Quantitative Platform
==================================================================

Please select an execution workflow:

  [1] Start Production API Server (FastAPI @ http://localhost:8000)
  [2] View Platform Status and System Configuration
  [3] Run Event-Driven Backtest Simulation
  [4] Run Cross-Strategy Benchmark Suite (PSR, DSR, Bootstrap)
  [5] Ingest Market Data (Mock / Parquet / Yahoo Finance)
  [6] Execute Full Automated Test Suite (314 Tests via Pytest)
  [7] Run Static Linting and Type Verification (Ruff and Mypy)
  [8] Launch Interactive Research Portal (Streamlit @ :8501)
  [9] Exit
EOF
  printf "Enter choice [1-9]: "
  if ! read -r choice; then
    echo
    exit 0
  fi
  case "$choice" in
    1) api ;;
    2) cli ;;
    3) backtest ;;
    4) benchmark ;;
    5) download ;;
    6) tests ;;
    7) lint ;;
    8) dashboard ;;
    9) exit 0 ;;
    *) echo "Invalid choice."; sleep 1 ;;
  esac
  echo
  echo "=================================================================="
  echo "Execution completed. Press Enter to return to menu..."
  read -r || exit 0
  menu
}

if [ $# -gt 0 ]; then
  case "$1" in
    api|1) api ;;
    cli|config|2) cli ;;
    backtest|3) backtest ;;
    benchmark|4) benchmark ;;
    download|5) download ;;
    test|tests|6) tests ;;
    lint|7) lint ;;
    dashboard|8) dashboard ;;
    exit|9) exit 0 ;;
    *) echo "Unknown command: $1. Usage: ./run.sh [api|cli|backtest|benchmark|download|test|lint|dashboard]"; exit 1 ;;
  esac
  exit 0
fi

menu
