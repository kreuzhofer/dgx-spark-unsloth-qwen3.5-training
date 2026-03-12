#!/usr/bin/env bash
# Fine-tune Qwen3.5-35B-A3B on a single DGX Spark via docker run.
#
# Usage:
#   ./run_train.sh                                    # defaults
#   ./run_train.sh --dataset /workspace/data/my.jsonl  # custom dataset
#   ./run_train.sh --max_steps 5 --batch_size 1        # quick smoke test
#
# Environment variables:
#   IMAGE          Docker image name (default: dgx-spark-qwen3.5:latest)
#   WANDB_API_KEY  Weights & Biases API key (optional)
#   HF_TOKEN       HuggingFace token for gated models (optional)
set -euo pipefail

IMAGE="${IMAGE:-dgx-spark-qwen3.5:latest}"

# Flush page cache to reclaim unified memory held by stale buffer cache.
# On DGX Spark, CUDA and system RAM share the same 128 GB pool, so stale
# page cache directly reduces memory available for model loading.
if [ -w /proc/sys/vm/drop_caches ]; then
  sync && echo 3 > /proc/sys/vm/drop_caches
  echo "Page cache flushed."
fi

docker run --rm \
  --gpus all \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --shm-size=1g \
  -v "$(pwd)/data:/workspace/data" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  -v "$(pwd)/model:/workspace/model" \
  -e "WANDB_API_KEY=${WANDB_API_KEY:-}" \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -e "HF_HUB_ENABLE_HF_TRANSFER=1" \
  -e "HF_HOME=/workspace/model" \
  -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
  "$IMAGE" \
  python train.py --dataset /workspace/data/train.jsonl "$@"
