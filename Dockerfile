# AegisQuant Production Dockerfile
#
# Build:  docker build -t aegisquant .
# Run:    docker run -p 8000:8000 -e QUANT_API_KEY=... aegisquant
#
# Multi-stage: dependency layer is cached separately from application code.

# ---------------------------------------------------------------
# Stage 1: dependencies (cached when pyproject.toml/uv.lock change)
# ---------------------------------------------------------------
FROM python:3.12-slim-bookworm AS deps

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /bin/

WORKDIR /app

# Install runtime dependencies only (no dev tools in the image)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-editable

# ---------------------------------------------------------------
# Stage 2: runtime
# ---------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8000 \
    ENVIRONMENT=production

WORKDIR /app

# Non-root user for security
RUN groupadd -r quant && useradd -r -g quant -s /sbin/nologin quant

# Copy synced virtualenv from deps stage
COPY --from=deps /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy application code
COPY src ./src
COPY configs ./configs
COPY dashboard ./dashboard
COPY scripts ./scripts
COPY pyproject.toml README.md ./

# Ensure runtime data, reports, models, and logs directories are writable by non-root user
RUN mkdir -p /app/data/raw /app/data/processed /app/data/cache /app/data/paper /app/reports /app/models /app/logs && \
    chown -R quant:quant /app

# Package is importable directly via PYTHONPATH=/app/src (src copied above).
# No editable install needed in production.

# Healthcheck: the API exposes /health and /live
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('API_PORT', os.getenv('PORT', '8000')); urllib.request.urlopen(f'http://127.0.0.1:{port}/live', timeout=3)" || exit 1

EXPOSE ${PORT}

USER quant

# Default command: production API server. Override with docker run args for CLI/dashboard.
CMD ["python", "-m", "quant.production.api", "--host", "0.0.0.0"]
