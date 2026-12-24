FROM python:3.14-slim

# Copy uv binaries from the official Astral image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Enable bytecode compilation and copy mode for Docker layers
# ENV UV_COMPILE_BYTECODE=1 \
#     UV_LINK_MODE=copy \
#     PYTHONUNBUFFERED=1 \
#     HF_HOME=/data/hf_cache \
#     PATH="/app/.venv/bin:$PATH"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf_cache

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt


# Install dependencies first (cached unless pyproject.toml or uv.lock changes)
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Copy application code
COPY main.py .

EXPOSE 7997

# Single worker ensures the ~2.3 GB model is loaded only once in RAM
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7997", "--workers", "1"]

