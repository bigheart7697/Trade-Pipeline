# =============================================================================
# STAGE 1: Builder
# =============================================================================
FROM python:3.11-slim-bookworm AS builder

# Prevent Python from writing bytecode and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POETRY_VERSION=1.7.1 \
    POETRY_HOME=/opt/poetry \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN curl -sSL https://install.python-poetry.org | python3 - \
    && ln -s /opt/poetry/bin/poetry /usr/local/bin/poetry

WORKDIR /app

# Copy only dependency files first for better layer caching
COPY pyproject.toml poetry.lock* ./

# Install production dependencies only (no dev dependencies)
# Creates .venv in /app/.venv
RUN poetry install --only main --no-root --no-directory

# Copy the application source code
COPY src/ ./src/
COPY config/ ./config/

# Install the project itself
RUN poetry install --only main


# =============================================================================
# STAGE 2: Runtime
# =============================================================================
FROM python:3.11-slim-bookworm AS runtime

# Security: Never run as root
# Timezone: Force UTC for consistent trading timestamps
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    TZ=UTC \
    PATH="/app/.venv/bin:$PATH"

# Install minimal runtime dependencies and set timezone
RUN apt-get update && apt-get install -y --no-install-recommends \
    tzdata \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user for security
RUN groupadd --gid 1000 trader \
    && useradd --uid 1000 --gid trader --shell /bin/bash --create-home trader

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv

# Copy application code from builder
COPY --from=builder /app/src /app/src
COPY --from=builder /app/config /app/config

# Create logs directory and set ownership
RUN mkdir -p /app/logs \
    && chown -R trader:trader /app

# Switch to non-root user
USER trader

# Health check (optional but recommended for production)
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import sys; sys.exit(0)" || exit 1

# Expose no ports by default (trading bot connects outbound)
# Add EXPOSE directive if your service needs to accept connections

ENTRYPOINT ["python", "src/main.py"]

