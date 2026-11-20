# AegisQuant developer task runner
#
# Works on Linux/macOS (and Windows via `make` from Git Bash / WSL).
# Requires `uv` on PATH. Run `make help` to list targets.

SHELL := /bin/sh
PYTHON := uv run python

.DEFAULT_GOAL := help
.PHONY: help install install-dev test test-unit test-integration lint format typecheck \
        backtest benchmark dashboard api cli docker-build docker-run clean cov

help:  ## Show this help
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Sync runtime dependencies
	uv sync --frozen

install-dev:  ## Sync runtime + dev dependencies
	uv sync --frozen --dev

test:  ## Run the full test suite
	$(PYTHON) -m pytest -q --tb=short

test-unit:  ## Run unit tests only
	$(PYTHON) -m pytest tests/unit -q --tb=short

test-integration:  ## Run integration tests only
	$(PYTHON) -m pytest tests/integration -q --tb=short

cov:  ## Run tests with coverage report
	$(PYTHON) -m pytest -q --cov=src/quant --cov-report=term-missing

lint:  ## Ruff lint
	uv run ruff check .

format:  ## Auto-format (ruff --fix + trailing whitespace) and re-lint
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## Mypy type check
	uv run mypy src/quant

qa: lint typecheck test  ## Full quality gate (lint + types + tests)

backtest:  ## Run a mock backtest (buy & hold)
	$(PYTHON) -m quant backtest --strategy buy_and_hold --provider mock

benchmark:  ## Run the cross-strategy benchmark suite
	$(PYTHON) scripts/run_benchmark.py

api:  ## Start the production API server
	$(PYTHON) -m quant.production.api

cli:  ## Show platform config/status
	$(PYTHON) -m quant show-config

dashboard:  ## Launch the Streamlit research dashboard
	$(PYTHON) -m streamlit run dashboard/app.py

docker-build:  ## Build the production container image
	docker build -t aegisquant:latest .

docker-run:  ## Build and run the container image (requires QUANT_API_KEY)
	docker run --rm -p 8000:8000 -e QUANT_API_KEY=$$QUANT_API_KEY aegisquant:latest

clean:  ## Remove build/test artifacts and caches
	rm -rf .pytest_cache .mypy_cache htmlcov .coverage coverage.xml
	find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
