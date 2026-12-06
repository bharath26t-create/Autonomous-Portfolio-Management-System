# syntax=docker/dockerfile:1.7

FROM python:3.13-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /usr/local/bin/uv

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN groupadd --system --gid 10001 yubi \
    && useradd --system --uid 10001 --gid yubi --no-create-home yubi

WORKDIR /app

COPY --from=builder --chown=yubi:yubi /app/.venv /app/.venv
COPY --from=builder --chown=yubi:yubi /app/src /app/src

USER yubi

ENTRYPOINT ["python", "-m", "src.main"]
CMD ["run", "--accounts", "50", "--days", "504", "--seed", "2026"]
