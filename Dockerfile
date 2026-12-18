# App image. Qdrant runs as its own service (see docker-compose.yml), so the
# store survives restarts and the API and eval can run at the same time.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install dependencies first, in their own layer, so a source change doesn't
# reinstall the (large) ML wheels.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["uvicorn", "docops.api:app", "--host", "0.0.0.0", "--port", "8000"]
