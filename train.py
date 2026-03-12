"""Fine-tune Qwen3.5-35B-A3B (MoE) on a single DGX Spark using Unsloth.

Requires the _EagerSafeOpen workaround below for DGX Spark's unified memory
architecture.  See README.md for a full explanation of why this is necessary.
"""

import os

# ---------------------------------------------------------------------------
# Workaround 0: Force single-process mode
# ---------------------------------------------------------------------------
# The NVIDIA base image may set WORLD_SIZE / RANK / LOCAL_RANK env vars that
# cause accelerate to detect a distributed environment.  The Trainer then
# refuses to run with device_map='auto'.  Remove them so accelerate falls
# back to single-process (non-distributed) mode.
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_var, None)

import argparse
import gc
from datasets import load_dataset
from unsloth import FastModel
from unsloth.chat_templates import standardize_sharegpt, get_chat_template
from trl import SFTTrainer, SFTConfig

# ---------------------------------------------------------------------------
# Workaround 1: fix_untrained_tokens crash on meta tensors
# ---------------------------------------------------------------------------
# Unsloth's fix_untrained_tokens scans the embedding matrix for untrained
# token rows (all-zero) and reinitializes them.  On large MoE models the
# embeddings start on the `meta` device (a placeholder with no storage) and
# are only materialized during weight loading.  fix_untrained_tokens runs
# before materialization completes, hits `NotImplementedError: Cannot copy
# out of meta tensor; no data!`, and crashes.
#
# Safe to disable for Qwen3.5 — its tokenizer vocabulary is fully trained
# (no untrained rows exist).
import unsloth_zoo.tokenizer_utils as _tu
_tu.fix_untrained_tokens = lambda *a, **kw: None

# ---------------------------------------------------------------------------
# Workaround 2: DGX Spark unified memory OOM during model loading
# ---------------------------------------------------------------------------
# The Problem:
#   DGX Spark has 128 GB of unified LPDDR5x shared between CPU and GPU.
#   The OS sees ~119 GB (the rest is reserved by GPU firmware).
#
#   HuggingFace transformers loads safetensors via mmap: it opens all 14
#   shard files (~67 GB total) and memory-maps them into the process address
#   space.  The Linux kernel lazily faults pages into the page cache as
#   tensors are read.  Simultaneously, transformers materializes each tensor
#   into the CUDA allocator (also backed by the same physical memory on UMA).
#
#   At ~66% through loading (~44 GB of CUDA tensors + ~67 GB of page cache),
#   the combined footprint exceeds available memory and the OOM killer fires.
#
# The Fix:
#   _EagerSafeOpen replaces transformers' default safe_open with a wrapper
#   that:
#     1. Opens one safetensors shard
#     2. Eagerly reads ALL tensors directly to cuda:0 (no CPU intermediate)
#     3. Closes the file handle
#     4. Calls posix_fadvise(POSIX_FADV_DONTNEED) to evict that shard's
#        pages from the page cache
#
#   This way, only one shard's mmap pages (~5 GB) exist transiently at a
#   time.  The CUDA tensors (~67 GB total) are the only persistent copy.
#   Peak memory: ~72 GB instead of ~134 GB.
#
# References:
#   - https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark/349886
#   - https://github.com/comfyanonymous/ComfyUI/issues/10896
#   - https://github.com/pytorch/pytorch/issues/174358
# ---------------------------------------------------------------------------
import transformers.modeling_utils as _mu
from safetensors import safe_open as _orig_safe_open

POSIX_FADV_DONTNEED = 4


def _drop_page_cache(filepath):
    """Tell the kernel to evict page-cache pages for *filepath*."""
    try:
        fd = os.open(str(filepath), os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


class _EagerSafeOpen:
    """Drop-in replacement for safetensors.safe_open that eagerly loads all
    tensors then closes the underlying file and drops its page-cache pages.

    transformers calls safe_open -> get_slice for lazy loading.  We replace
    get_slice with the eagerly-loaded tensor (which is duck-type compatible
    since convert_and_load_state_dict_in_model handles both tensors and
    slices).
    """

    def __init__(self, filename, framework="pt", device="cpu"):
        self._filename = str(filename)
        self._tensors = {}
        # Load directly to CUDA — on UMA this is the only copy we need.
        # The mmap pages used internally by safetensors are transient and
        # get evicted after we close the file handle.
        target = "cuda:0" if device == "cpu" else device
        with _orig_safe_open(filename, framework=framework, device=target) as f:
            self._keys = list(f.keys())
            for k in self._keys:
                self._tensors[k] = f.get_tensor(k)
        # File handle is now closed — evict mmap pages from page cache
        _drop_page_cache(self._filename)
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def keys(self):
        return self._keys

    def get_slice(self, key):
        return self._tensors[key]

    def get_tensor(self, key):
        return self._tensors[key]


_mu.safe_open = _EagerSafeOpen


# ---------------------------------------------------------------------------
# CLI + Training
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3.5-35B-A3B with Unsloth LoRA on DGX Spark"
    )
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen3.5-35B-A3B",
                        help="HuggingFace model name or local path")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to JSONL training data in ShareGPT/ChatML format")
    parser.add_argument("--output_dir", type=str, default="/workspace/outputs",
                        help="Directory for checkpoints and final model")
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Max training steps (-1 = use num_train_epochs)")
    parser.add_argument("--num_train_epochs", type=int, default=1,
                        help="Number of training epochs (ignored if max_steps > 0)")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Per-device training batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--save_merged", action="store_true",
                        help="Save merged 16-bit model after training")
    return parser.parse_args()


def main():
    args = parse_args()

    # ---- Model ----
    # bf16 LoRA (NOT QLoRA) — Unsloth explicitly recommends against 4-bit
    # quantization for Qwen3.5 MoE models due to quality degradation.
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=False,
        load_in_16bit=True,
    )

    model = FastModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # ---- Chat template ----
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    # ---- Dataset ----
    dataset = load_dataset("json", data_files=args.dataset, split="train")
    dataset = standardize_sharegpt(dataset)

    def apply_template(examples):
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in examples["conversations"]
        ]
        return {"text": texts}

    dataset = dataset.map(apply_template, batched=True)

    # Workaround 3: VL tokenizer text-only path
    # Qwen3.5-35B-A3B is a vision-language model.  Its tokenizer is a
    # Qwen3VLProcessor that wraps a text tokenizer.  Calling the processor
    # directly on text triggers image-processing code that crashes.
    # We access the underlying text tokenizer for encoding.
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def tokenize(examples):
        all_ids = []
        all_masks = []
        for text in examples["text"]:
            ids = text_tokenizer.encode(
                text, truncation=True, max_length=args.max_seq_length
            )
            all_ids.append(ids)
            all_masks.append([1] * len(ids))
        return {"input_ids": all_ids, "attention_mask": all_masks, "labels": all_ids}

    dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    # ---- Training ----
    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        bf16=True,
        fp16=False,
        optim="adamw_8bit",
        warmup_steps=5,
        logging_steps=1,
        save_strategy="steps",
        save_steps=100,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        max_seq_length=args.max_seq_length,
        packing=False,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    print(f"Training on {len(dataset)} examples, max_seq_length={args.max_seq_length}")
    trainer.train()

    # ---- Save ----
    model.save_pretrained(f"{args.output_dir}/lora_adapter")
    tokenizer.save_pretrained(f"{args.output_dir}/lora_adapter")
    print(f"LoRA adapter saved to {args.output_dir}/lora_adapter")

    if args.save_merged:
        model.save_pretrained_merged(
            f"{args.output_dir}/merged_model",
            tokenizer,
            save_method="merged_16bit",
        )
        print(f"Merged model saved to {args.output_dir}/merged_model")


if __name__ == "__main__":
    main()
