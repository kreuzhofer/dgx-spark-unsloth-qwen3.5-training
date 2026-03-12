# Fine-Tuning Qwen3.5-35B-A3B on a Single DGX Spark

bf16 LoRA fine-tuning of [Qwen3.5-35B-A3B](https://huggingface.co/unsloth/Qwen3.5-35B-A3B) (a 35B-total / 3B-active Mixture-of-Experts vision-language model) on a single NVIDIA DGX Spark — without quantization.

This repo exists because **loading a 67 GB bf16 model on DGX Spark's 128 GB unified memory is not straightforward**. The default safetensors loading path OOMs at 66% through weight materialization. NVIDIA's own playbooks sidestep the problem by using 4-bit quantization for anything above 8B parameters. We solved it differently.

## Quick Start

```bash
# Build the image (first build is slow — xformers compiles from source)
docker build -t dgx-spark-qwen3.5:latest .

# Run a 5-step smoke test
./run_train.sh --max_steps 5 --batch_size 1

# Full training run with your own data
./run_train.sh --dataset /workspace/data/your_data.jsonl --num_train_epochs 3

# With W&B logging
WANDB_API_KEY=your_key ./run_train.sh
```

Training data goes in `./data/` as JSONL in [ShareGPT/ChatML format](https://huggingface.co/docs/trl/dataset_formats#sharegpt-format). A 5-example sample is included at `data/train.jsonl`.

## The Problem: OOM at 66%

DGX Spark uses a **unified memory architecture (UMA)** — the CPU and GPU share the same 128 GB LPDDR5x pool. The Linux kernel sees ~119 GB (the GPU firmware reserves ~9 GB). PyTorch reports 119.6 GB of CUDA memory.

Qwen3.5-35B-A3B is 67 GB on disk in bf16. It should comfortably fit in 119 GB, leaving ~52 GB for LoRA adapters, optimizer states, gradients, and activations (Unsloth estimates ~74 GB total for bf16 LoRA training).

But it doesn't load. It dies at exactly 66% every time:

```
Loading weights:  66%|██████▋   | 680/1026 [02:45<00:38]
Killed  (exit code 137)
```

### Why: The mmap double-allocation

HuggingFace transformers loads safetensors files using memory-mapped I/O (`mmap`). Here's what happens on a normal discrete-GPU system:

1. `safe_open()` memory-maps all 14 shard files into the CPU's address space
2. The kernel lazily faults pages into the **page cache** as tensors are read
3. Each tensor is materialized into **GPU VRAM**
4. Two separate memory pools — no conflict

On DGX Spark's UMA, steps 2 and 3 compete for the **same physical memory**:

```
Page cache (mmap'd shards):   ~67 GB  ← lives in the shared pool
CUDA tensors (materialized):  ~67 GB  ← lives in the SAME shared pool
                              -------
Total needed:                 ~134 GB
Available:                    ~119 GB  ← OOM at 119/134 = 66% ✓
```

The math checks out perfectly: 66% of 1026 parameters = 677 weights, which is exactly where the OOM killer fires.

### What doesn't work

We tried everything before arriving at the solution:

| Approach | Result |
|---|---|
| `device_map="sequential"` | Same OOM at 66% — doesn't change mmap behavior |
| `device_map={"": 0}` | Same OOM — forces all weights to GPU immediately, worse |
| `offload_state_dict=True` | Same OOM — Unsloth's loading path ignores it |
| `SAFETENSORS_FAST_GPU=1` | Same OOM — safetensors still mmaps internally |
| `load_in_4bit=True` (QLoRA) | OOM even earlier at 4% — BnB quantization creates large intermediate buffers on top of the mmap |
| Moving env var manipulation after loading | Same OOM — loading behavior unchanged |
| Eager loading to CPU + `posix_fadvise` | Same OOM — CPU tensors are in the same UMA pool |

### What NVIDIA recommends

NVIDIA's official [DGX Spark Playbooks](https://github.com/NVIDIA/dgx-spark-playbooks) use **4-bit quantization** for any model above 8B parameters:

- The [Unsloth playbook](https://build.nvidia.com/spark/unsloth) uses `load_in_4bit=True` with a small model (Phi-3.5-mini)
- The [PyTorch fine-tune playbook](https://build.nvidia.com/spark/pytorch-fine-tune) uses a pre-quantized `unsloth/Meta-Llama-3.1-70B-bnb-4bit` (~35 GB on disk)

This works because a 4-bit model is small enough that `mmap + CUDA < 119 GB`. But Unsloth [explicitly warns](https://docs.unsloth.ai/basics/qwen3-how-to-run-and-fine-tune#fine-tuning) against QLoRA for Qwen3.5 MoE models due to quality degradation.

## The Solution: `_EagerSafeOpen`

We monkey-patch `transformers.modeling_utils.safe_open` with a wrapper that changes the loading strategy:

```python
class _EagerSafeOpen:
    def __init__(self, filename, framework="pt", device="cpu"):
        target = "cuda:0" if device == "cpu" else device
        with original_safe_open(filename, framework=framework, device=target) as f:
            self._keys = list(f.keys())
            for k in self._keys:
                self._tensors[k] = f.get_tensor(k)   # eager load to CUDA
        drop_page_cache(filename)                      # evict mmap pages
        gc.collect()
```

**What changed:**

1. **Direct-to-CUDA loading**: Instead of loading to CPU (which on UMA is the same pool as GPU), we load each tensor directly to `cuda:0`. The safetensors library reads from the mmap'd file and writes directly into CUDA-allocated memory.

2. **Eager per-shard loading**: Instead of keeping all 14 shard file handles open (holding ~67 GB of mmap pages hostage), we eagerly load all tensors from each shard, then close it.

3. **Page cache eviction**: After closing each shard, we call `posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED)` to advise the kernel that those pages are no longer needed. The kernel is free to reclaim them immediately.

**Memory profile:**

```
One shard's mmap (transient):    ~5 GB   ← evicted after each shard
CUDA tensors (accumulated):     ~67 GB   ← the only persistent copy
                                -------
Peak:                           ~72 GB   ← fits in 119 GB ✓
```

After loading, the model uses ~67 GB, leaving ~52 GB for LoRA adapters (~0.5 GB), AdamW 8-bit optimizer states (~1 GB), gradients + activations with gradient checkpointing (~3-5 GB), and plenty of headroom.

## Additional Workarounds

### `fix_untrained_tokens` crash

Unsloth's `fix_untrained_tokens` scans the embedding matrix for untrained token rows. On large MoE models, the embeddings start on the `meta` device (a PyTorch placeholder with no storage) and crash with `NotImplementedError: Cannot copy out of meta tensor`. We monkey-patch it to a no-op — safe for Qwen3.5 since its tokenizer vocabulary is fully trained.

### VL tokenizer text-only path

Qwen3.5-35B-A3B is a vision-language model. Its "tokenizer" is actually a `Qwen3VLProcessor` that wraps a text tokenizer. Calling the processor directly on text triggers image-processing code that crashes with `PIL.UnidentifiedImageError`. For text-only fine-tuning, we access the underlying text tokenizer:

```python
text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
ids = text_tokenizer.encode(text, truncation=True, max_length=max_seq_length)
```

### transformers version pin

- **v4.x**: Doesn't recognize the `qwen3_5_moe` architecture (`KeyError: 'qwen3_5_moe'`)
- **v5.2.0**: Works correctly with Unsloth 2026.3.4
- **v5.3.0.dev0**: Breaks Unsloth due to `auto_docstring` changes (`NameError`)

The Dockerfile installs transformers v5.2.0 after `uv sync` (which would otherwise downgrade to the locked v4.x version).

## Hardware

| | |
|---|---|
| **System** | NVIDIA DGX Spark |
| **GPU** | 1x Blackwell (GB10 Grace Blackwell Superchip) |
| **CPU** | 20-core ARM Grace |
| **Memory** | 128 GB unified LPDDR5x (shared CPU/GPU, 273 GB/s) |
| **CUDA arch** | sm_121 / compute_121 |
| **OS visible RAM** | ~119 GB (9 GB reserved by GPU firmware) |
| **CUDA reported** | 119.635 GB max, ~124 GB free at idle |

## Model

| | |
|---|---|
| **Name** | [Qwen3.5-35B-A3B](https://huggingface.co/unsloth/Qwen3.5-35B-A3B) |
| **Architecture** | Mixture-of-Experts (MoE) with early-fusion vision |
| **Total parameters** | ~35B |
| **Active parameters** | ~3B per token |
| **Disk size** | 67 GB (14 safetensors shards, bf16) |
| **Training method** | bf16 LoRA (rank 16, all attention + MLP projections) |
| **Framework** | Unsloth 2026.3.4 + TRL SFTTrainer + transformers 5.2.0 |

## Training Configuration

Default settings in `train.py` (all overridable via CLI):

| Parameter | Default | Notes |
|---|---|---|
| Precision | bf16 | NOT QLoRA — Unsloth recommends against 4-bit for Qwen3.5 |
| LoRA rank | 16 | Applied to q/k/v/o_proj + gate/up/down_proj |
| Batch size | 2 | Per-device |
| Gradient accumulation | 4 | Effective batch size = 8 |
| Optimizer | AdamW 8-bit | Via bitsandbytes |
| Learning rate | 2e-4 | Linear schedule |
| Sequence length | 2048 | |
| Gradient checkpointing | Unsloth | Memory-efficient implementation |

## Project Structure

```
.
├── train.py              # Training script with all UMA workarounds
├── run_train.sh          # Docker run wrapper with correct flags
├── Dockerfile            # Based on nvcr.io/nvidia/pytorch:25.10-py3
├── pyproject.toml        # Dependencies managed by uv
├── uv.lock               # Locked dependency versions
├── data/
│   └── train.jsonl       # 5-example sample dataset (ShareGPT format)
├── model/                # HuggingFace model cache (auto-created, gitignored)
└── outputs/              # Checkpoints and LoRA adapters (auto-created, gitignored)
```

## Volume Mounts

`run_train.sh` mounts three directories into the container:

| Host | Container | Purpose |
|---|---|---|
| `./data/` | `/workspace/data/` | Training data (JSONL) |
| `./model/` | `/workspace/model/` | HuggingFace model cache (set as `HF_HOME`) |
| `./outputs/` | `/workspace/outputs/` | Checkpoints and final LoRA adapter |

The model cache persists across runs — the 67 GB download only happens once.

## Dataset Format

Training data is JSONL with ShareGPT-style conversations:

```json
{"conversations": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "What is 2+2?"},
  {"role": "assistant", "content": "4."}
]}
```

Each line is one training example. The `system` message is optional.

## Environment Variables

| Variable | Purpose |
|---|---|
| `IMAGE` | Docker image name (default: `dgx-spark-qwen3.5:latest`) |
| `WANDB_API_KEY` | Weights & Biases logging (optional — disabled if unset) |
| `HF_TOKEN` | HuggingFace token for gated models (optional) |
| `PYTORCH_CUDA_ALLOC_CONF` | Set to `expandable_segments:True` by `run_train.sh` |

## References

- [NVIDIA Forum: mmap slowness on DGX Spark](https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark-that-affects-model-loading-questions-to-nvidia/349886) — NVIDIA engineer confirms mmap overhead on UMA
- [NVIDIA Forum: DGX Spark zombie on OOM](https://forums.developer.nvidia.com/t/dgx-spark-becomes-unresponsive-zombie-instead-of-throwing-cuda-oom/353752) — PyTorch allocator requests memory indefinitely on UMA
- [ComfyUI #10896](https://github.com/comfyanonymous/ComfyUI/issues/10896) — "safetensor is first loaded in RAM, and then in VRAM, which on the Spark is also RAM"
- [PyTorch #174358](https://github.com/pytorch/pytorch/issues/174358) — PyTorch unbounded allocation on unified memory
- [DGX Spark Porting Guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html) — `cudaMemGetInfo` underreports on UMA
- [NVIDIA DGX Spark Playbooks](https://github.com/NVIDIA/dgx-spark-playbooks) — Official training recipes
- [Unsloth Qwen3.5 docs](https://docs.unsloth.ai/basics/qwen3-how-to-run-and-fine-tune) — "QLoRA 4-bit is not recommended for Qwen3.5 MoE"
- [fastsafetensors](https://arxiv.org/html/2505.23072v1) — Zero-copy GPUDirect loading (future alternative)

## License

Apache 2.0
