FROM python:3.14-slim

# Pin uv to match host version (0.13.12) which allows amdclang++ console_scripts in rocm-sdk-core
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

WORKDIR /app

# Install minimal runtime libraries required by self-contained ROCm/HIP wheels on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libatomic1 \
    libgomp1 \
    libnuma1 \
    libdrm2 \
    libdrm-amdgpu1 \
    libelf1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Enable bytecode compilation, copy mode, and GPU defaults for R9700
# ENV UV_COMPILE_BYTECODE=1 \
#     UV_LINK_MODE=copy \
#     PYTHONUNBUFFERED=1 \
#     HF_HOME=/data/hf_cache \
#     DEVICE=cuda:0 \
#     USE_FP16=true \
#     HIP_VISIBLE_DEVICES=0 \
#     PATH="/app/.venv/bin:$PATH"

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf_cache \
    DEVICE=cuda:0 \
    USE_FP16=true \
    HIP_VISIBLE_DEVICES=0

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt


# Install dependencies first (cached unless pyproject.toml or uv.lock changes)
# COPY pyproject.toml uv.lock README.md LICENSE ./
# RUN --mount=type=cache,target=/root/.cache/uv \
#     uv sync --frozen --no-install-project --no-dev

# Copy application code
COPY main.py .

EXPOSE 7997

# Single worker ensures the ~2.3 GB model is loaded only once in VRAM
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7997", "--workers", "1"]

