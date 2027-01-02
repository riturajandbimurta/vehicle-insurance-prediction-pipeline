FROM python:3.10-slim

# uv binary (fast installer; uses uv.lock for exact versions)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# 1) dependencies first → cached until pyproject.toml / uv.lock change
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) then the code
COPY . .
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    APP_HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["python", "app.py"]