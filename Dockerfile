FROM nvcr.io/nvidia/pytorch:25.10-py3

# Environment configuration for DGX Spark (Blackwell sm_121)
ENV TORCH_CUDA_ARCH_LIST="12.0"
ENV DEBIAN_FRONTEND=noninteractive
ENV UV_LINK_MODE=copy
ENV HF_HUB_ENABLE_HF_TRANSFER=1
ENV PYTHONUNBUFFERED=1

# Install uv from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace

# Copy dependency files first for layer caching
COPY pyproject.toml uv.lock python-version ./

# Create venv inheriting system site-packages (torch, triton from base image)
RUN uv venv --system-site-packages

# Install all dependencies (including xformers from source — slow first build)
RUN uv sync --extra gpu

# Upgrade transformers to v5 for Qwen3.5 support (qwen3_5_moe arch)
# Must be AFTER uv sync which would otherwise downgrade to the locked version.
# v5.2.0 is the latest stable that works with Unsloth 2026.3.4
# (v5.3.0.dev0 breaks unsloth due to auto_docstring changes).
RUN uv pip install --python .venv/bin/python "transformers==5.2.0"

# Put the venv at the front of PATH so `python` resolves to the venv python
ENV PATH="/workspace/.venv/bin:$PATH"

# Copy training script and sample data
COPY train.py ./
COPY data/ ./data/

CMD ["python", "train.py", "--dataset", "/workspace/data/train.jsonl"]
