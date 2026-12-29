"""Colab L4 (24 GB) & Local Smoke-Test LoRA SFT Trainer using HF PEFT + TRL SFTTrainer.

Locked architecture & verified invariants:
- Base model: Qwen/Qwen3.5-0.8B @ pinned revision, loaded strictly via AutoModelForCausalLM
  (Qwen3_5ForCausalLM) in bfloat16 ONLY (never fp16, never ForConditionalGeneration).
- Colab L4 stack: TRL SFTTrainer + liger-kernel (apply_liger_kernel_to_qwen3_5) +
  flash-linear-attention (for packing=True).
- Shared LoRA policy: r=16, lora_alpha=32, lora_dropout=0.05, 12 language-path linear
  suffixes from configs/*.yaml. Exports adapter strictly in bf16 (~21.6 MB) + env_manifest.json.
- Completion-only loss masking via prompt/completion dataset split (`completion_only_loss=True`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets as hf_datasets
import peft
import torch
import transformers
import trl
import yaml
from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CACHE_DIR = str(ROOT / ".hf_cache")


def _get_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return os.getenv("GIT_SHA") or os.getenv("GITHUB_SHA") or "unknown"


def _resolve_checkpoint(value: str | None, output_dir: Path) -> str | None:
    if value == "auto":
        checkpoint = get_last_checkpoint(str(output_dir))
        if not checkpoint:
            raise FileNotFoundError(f"No checkpoint-* directory found in {output_dir}")
        return checkpoint
    if value is None:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")
    return str(path)


def _maybe_apply_liger_kernel(use_liger: bool) -> dict[str, Any]:
    """Apply Liger Kernel patches for Qwen3.5 when requested and available."""
    if not use_liger:
        return {"requested": False, "applied": False, "reason": "disabled_by_flag"}
    try:
        import liger_kernel
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5

        apply_liger_kernel_to_qwen3_5()
        version = getattr(liger_kernel, "__version__", None)
        if not version:
            try:
                version = importlib.metadata.version("liger-kernel")
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
        return {
            "requested": True,
            "applied": True,
            "version": version,
        }
    except ImportError as exc:
        return {
            "requested": True,
            "applied": False,
            "reason": f"import_error: {exc}",
        }


def _check_fla_available() -> tuple[bool, str | None]:
    try:
        import fla  # type: ignore

        return True, getattr(fla, "__version__", "installed")
    except Exception:
        return False, None


def _render_prompt_completion(
    row: dict[str, Any],
    tokenizer: Any,
    enable_thinking: bool = False,
) -> dict[str, str] | None:
    """Convert a JSONL row into exact (`prompt`, `completion`) strings for TRL completion_only_loss.

    Supports:
    - `messages` format (optionally with `tools` list for native Qwen3.5 tool calling)
    - Pre-split `prompt` + `completion` string fields
    """
    if "prompt" in row and "completion" in row and isinstance(row["prompt"], str) and isinstance(row["completion"], str):
        if not row["completion"].strip():
            return None
        return {"prompt": row["prompt"], "completion": row["completion"]}

    messages = row.get("messages")
    if not messages or not isinstance(messages, list):
        return None
    if messages[-1].get("role") != "assistant":
        return None

    prompt_msgs = messages[:-1]
    assistant_msg = messages[-1]
    assistant_content = assistant_msg.get("content") or ""
    assistant_tool_calls = assistant_msg.get("tool_calls") or []
    if not (isinstance(assistant_content, str) and assistant_content.strip()) and not assistant_tool_calls:
        return None

    tools = row.get("tools")
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "enable_thinking": enable_thinking,
    }
    if tools:
        template_kwargs["tools"] = tools

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs,
        add_generation_prompt=True,
        **template_kwargs,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        **template_kwargs,
    )

    if full_text.startswith(prompt_text):
        completion_text = full_text[len(prompt_text) :]
    else:
        # Fallback if template slightly differs on prefix
        completion_text = assistant_content + (tokenizer.eos_token or "<|im_end|>")

    # Qwen3.5 apply_chat_template appends `<|im_end|>\n`; strip the trailing newline so
    # completion ends cleanly at eos_token and TRL does not append a second EOS after `\n`.
    eos_tok = tokenizer.eos_token or "<|im_end|>"
    if completion_text.endswith(eos_tok + "\n"):
        completion_text = completion_text[:-1]

    if not completion_text.strip():
        return None
    return {"prompt": prompt_text, "completion": completion_text}


def _stratified_sample(rows: list[dict], limit: int, seed: int = 42) -> list[dict]:
    """Allocate the exact cap by largest remainder, breaking ties reproducibly."""
    if limit >= len(rows):
        return rows
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in ("source", "domain", "direction", "task"))].append(row)
    rng = random.Random(seed)
    quotas = [(*divmod(limit * len(group), len(rows)), group) for group in groups.values()]
    rng.shuffle(quotas)
    quotas.sort(key=lambda q: q[1], reverse=True)
    extra = limit - sum(q[0] for q in quotas)
    sample = []
    for i, (quota, _, group) in enumerate(quotas):
        sample.extend(rng.sample(group, quota + int(i < extra)))
    rng.shuffle(sample)
    return sample


def _fit_summary(row: dict, rendered: dict[str, str], tokenizer: Any, max_length: int) -> bool:
    """Trim only document content, retaining the prompt wrapper and entire target including EOS."""
    prompt, target = rendered["prompt"], rendered["completion"]

    def length(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    excess = length(prompt + target) - max_length
    if excess <= 0:
        return False
    document = row.get("source_text")
    if not document or prompt.count(document) != 1:
        raise ValueError(f"{row.get('id')}: cannot isolate source document for truncation")
    before, after = prompt.split(document)
    offsets = tokenizer(document, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    # Meeting decisions often come at the end. Keep both ends with more room
    # for the opening context in conversations than in meeting transcripts.
    meeting = row.get("domain") in {"ami", "meetingbank"}
    keep = len(offsets) - excess
    while keep >= 2:
        tail = max(1, keep // (2 if meeting else 3))
        head_end = offsets[keep - tail - 1][1]
        tail_start = offsets[-tail][0]
        candidate = before + document[:head_end] + "\n[...]\n" + document[tail_start:] + after
        excess = length(candidate + target) - max_length
        if excess <= 0:
            rendered["prompt"] = candidate
            return True
        keep -= excess
    raise ValueError(f"{row.get('id')}: cannot fit summary and prompt in {max_length} tokens")


def load_prompt_completion_dataset(
    jsonl_path: Path,
    tokenizer: Any,
    enable_thinking: bool = False,
    max_rows: int | None = None,
    stratified: bool = False,
    summary_max_length: int | None = None,
) -> tuple[hf_datasets.Dataset, dict[str, Any]]:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("Row limits must be positive")
    digest = hashlib.sha256()
    raw_count = truncated = 0
    records: list[dict[str, str]] = []
    sample_pool = []

    def add(row: dict) -> None:
        nonlocal raw_count, truncated
        raw_count += 1
        rendered = _render_prompt_completion(row, tokenizer, enable_thinking=enable_thinking)
        if rendered is None:
            return
        if summary_max_length is not None:
            truncated += _fit_summary(row, rendered, tokenizer, summary_max_length)
        records.append(rendered)

    with jsonl_path.open("rb") as fh:
        for line in fh:
            digest.update(line)
            if not line.strip():
                continue
            if stratified and max_rows is not None:
                sample_pool.append(json.loads(line))
            elif max_rows is None or raw_count < max_rows:
                add(json.loads(line))
    if sample_pool:
        for row in _stratified_sample(sample_pool, max_rows):
            add(row)

    if not records:
        raise RuntimeError(f"No valid training/validation records loaded from {jsonl_path}")

    return hf_datasets.Dataset.from_list(records), {
        "raw_rows": raw_count,
        "kept_rows": len(records),
        "dropped_rows": raw_count - len(records),
        "truncated_documents": truncated,
        "sha256": digest.hexdigest(),
        "path": str(jsonl_path),
    }


def export_adapter_bf16(model: PeftModel, adapter_dir: Path) -> dict[str, Any]:
    """Cast all trainable LoRA adapter weights to bfloat16 and save to adapter_dir."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cast_tensors = 0
    for name, param in model.named_parameters():
        if "lora_" in name and param.dtype != torch.bfloat16:
            param.data = param.data.to(torch.bfloat16)
            cast_tensors += 1
    model.save_pretrained(str(adapter_dir))

    safetensors_path = adapter_dir / "adapter_model.safetensors"
    size_mb = round(safetensors_path.stat().st_size / (1024**2), 3) if safetensors_path.exists() else None
    return {
        "adapter_dir": str(adapter_dir),
        "cast_lora_tensors_to_bf16": cast_tensors,
        "adapter_model_safetensors_mb": size_mb,
    }


def build_env_manifest(
    *,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    liger_info: dict[str, Any],
    fla_info: tuple[bool, str | None],
    train_stats: dict[str, Any],
    val_stats: dict[str, Any],
    export_info: dict[str, Any],
    train_metrics: dict[str, Any],
    eval_metrics: dict[str, Any],
    elapsed_sec: float,
    best_model_checkpoint: str | None,
    best_metric: float | None,
) -> dict[str, Any]:
    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        gpu_info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
            }
        )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "task": cfg["task"],
        "base_model_id": cfg["base_model_id"],
        "base_revision": cfg["base_revision"],
        "loader_class": "AutoModelForCausalLM",
        "precision": "bfloat16",
        "enable_thinking": bool(cfg.get("enable_thinking", False)),
        "smoke": bool(args.smoke),
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "best_model_checkpoint": best_model_checkpoint,
        "best_metric": best_metric,
        "packages": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
            "datasets": hf_datasets.__version__,
            "liger_kernel": liger_info,
            "flash_linear_attention": {"available": fla_info[0], "version": fla_info[1]},
        },
        "hardware": gpu_info,
        "hyperparameters": {
            "num_train_epochs": args.epochs,
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.micro_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "gradient_checkpointing": args.gradient_checkpointing,
            "packing": args.packing,
            "per_device_eval_batch_size": args.eval_batch_size,
            "use_kernels": args.use_kernels,
            "eval_steps": args.eval_steps,
            "save_steps": args.save_steps,
            "save_total_limit": args.save_total_limit,
            "skip_final_eval": args.skip_final_eval,
            "max_train_rows": args.max_train_rows,
            "max_val_rows": args.max_val_rows,
            "stratified_val": args.stratified_val and args.max_val_rows is not None,
            "optim": args.optim,
            "learning_rate": args.lr,
            "max_length": args.max_seq_len,
            "completion_only_loss": True,
            "load_best_model_at_end": not args.no_load_best,
        },
        "lora": cfg["lora"],
        "data_stats": {"train": train_stats, "val": val_stats},
        "export": export_info,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrated-LoRA v2 TRL SFTTrainer entrypoint (Colab L4 + local smoke)")
    parser.add_argument("--config", type=str, required=True, help="Path to configs/<task>.yaml")
    parser.add_argument("--train-path", type=str, default=None, help="Override data.train_path")
    parser.add_argument("--val-path", type=str, default=None, help="Override data.val_path")
    parser.add_argument("--output-dir", type=str, default=None, help="Override run output directory")
    parser.add_argument("--adapter-dir", type=str, default=None, help="Override final bf16 adapter export dir")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR, help="HF cache directory")
    parser.add_argument("--local-files-only", action="store_true", help="Load base model strictly from local cache")

    # Colab L4 defaults (override for local 8GB smoke tests)
    parser.add_argument("--epochs", type=float, default=2.0, help="Number of training epochs")
    parser.add_argument("--max-steps", type=int, default=-1, help="Max optimizer steps (-1 = full epochs)")
    parser.add_argument("--micro-batch-size", type=int, default=4, help="Per-device train batch size")
    parser.add_argument("--eval-batch-size", type=int, default=4, help="Per-device eval batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate from YAML")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Override max_seq_len from YAML")
    parser.add_argument("--optim", type=str, default="adamw_torch_fused", help="Optimizer name")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing (False by default on Colab L4; set True for 8GB local GPU)",
    )
    parser.add_argument("--packing", dest="packing", action="store_true", default=True, help="Enable sequence packing")
    parser.add_argument("--no-packing", dest="packing", action="store_false", help="Disable sequence packing")
    parser.add_argument("--liger", dest="use_liger", action="store_true", default=True, help="Apply Liger Kernel")
    parser.add_argument("--no-liger", dest="use_liger", action="store_false", help="Disable Liger Kernel")
    parser.add_argument("--use-kernels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-from-checkpoint", help="Checkpoint directory or 'auto' for latest in output-dir")
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--skip-final-eval", action="store_true", help="Skip post-training evaluation")
    parser.add_argument(
        "--stratified-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample capped validation data proportionally across strata (seed 42)",
    )
    parser.add_argument("--eval-steps", type=int, default=100, help="Evaluate every N steps")
    parser.add_argument("--save-steps", type=int, default=100, help="Save checkpoint every N steps")
    parser.add_argument("--logging-steps", type=int, default=10, help="Log every N steps")
    parser.add_argument("--no-load-best", action="store_true", help="Disable load_best_model_at_end")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Cap train rows (useful for smoke tests)")
    parser.add_argument("--max-val-rows", type=int, default=None, help="Cap val rows (useful for smoke tests)")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Local 8GB smoke-test preset: max_steps=50, micro_batch_size=1, grad_accum=4, gradient_checkpointing=True, no-packing if fla missing",
    )
    return parser.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if cfg.get("precision", "bfloat16") != "bfloat16":
        raise ValueError("Locked constraint: precision MUST be bfloat16 (fp16 causes NaN grad norms on Qwen3.5).")

    if args.lr is None:
        args.lr = float(cfg.get("training", {}).get("learning_rate", 2.0e-4))
    if args.max_seq_len is None:
        args.max_seq_len = int(cfg.get("data", {}).get("max_seq_len", 1024))

    fla_available, fla_version = _check_fla_available()

    if args.smoke:
        if args.max_steps <= 0:
            args.max_steps = 50
        args.micro_batch_size = min(args.micro_batch_size, 1)
        args.eval_batch_size = min(args.eval_batch_size, 1)
        args.grad_accum = 4
        args.gradient_checkpointing = True
        args.eval_steps = 25
        args.save_steps = 25
        args.logging_steps = 5
        if not fla_available:
            args.packing = False

    if args.packing and not fla_available:
        raise RuntimeError(
            "packing=True requires flash-linear-attention (`fla`) on Qwen3.5 Gated DeltaNet layers "
            "(otherwise TRL/transformers raises ValueError). Install flash-linear-attention or pass --no-packing."
        )

    liger_info = _maybe_apply_liger_kernel(args.use_liger)
    print(f"[train_trl] Liger kernel status: {liger_info}")
    print(f"[train_trl] flash-linear-attention: available={fla_available} version={fla_version}")

    train_path = Path(args.train_path or cfg["data"]["train_path"])
    val_path = Path(args.val_path or cfg["data"]["val_path"])
    if not train_path.is_absolute():
        train_path = ROOT / train_path
    if not val_path.is_absolute():
        val_path = ROOT / val_path

    default_run_dir = cfg["outputs"]["smoke_run_dir"] if args.smoke else cfg["outputs"]["run_dir"]
    output_dir = Path(args.output_dir or default_run_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    args.resume_from_checkpoint = _resolve_checkpoint(args.resume_from_checkpoint, output_dir)

    adapter_dir = Path(args.adapter_dir or (output_dir / "adapter" if args.smoke else cfg["outputs"]["adapter_dir"]))
    if not adapter_dir.is_absolute():
        adapter_dir = ROOT / adapter_dir

    model_id = cfg["base_model_id"]
    revision = cfg["base_revision"]
    enable_thinking = bool(cfg.get("enable_thinking", False))

    print(f"[train_trl] Loading tokenizer & AutoModelForCausalLM: {model_id} @ {revision} (bf16)")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=args.cache_dir,
        dtype=torch.bfloat16,
        local_files_only=args.local_files_only,
        use_kernels=args.use_kernels,
    )
    model.config.use_cache = False

    if type(model).__name__ != "Qwen3_5ForCausalLM":
        raise RuntimeError(f"Expected Qwen3_5ForCausalLM, got {type(model).__name__}")

    summary_max_length = args.max_seq_len if cfg["task"] == "summarize" else None
    train_ds, train_stats = load_prompt_completion_dataset(
        train_path,
        tokenizer,
        enable_thinking=enable_thinking,
        max_rows=args.max_train_rows,
        summary_max_length=summary_max_length,
    )
    val_ds, val_stats = load_prompt_completion_dataset(
        val_path,
        tokenizer,
        enable_thinking=enable_thinking,
        max_rows=args.max_val_rows,
        stratified=args.stratified_val,
        summary_max_length=summary_max_length,
    )
    print(f"[train_trl] Datasets loaded: train={train_stats}, val={val_stats}")

    lora_cfg_dict = cfg["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        lora_dropout=float(lora_cfg_dict["lora_dropout"]),
        bias=str(lora_cfg_dict.get("bias", "none")),
        target_modules=list(lora_cfg_dict["target_modules"]),
    )

    # Build SFTConfig dynamically respecting TRL 1.20.0 parameter names
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": int(cfg.get("seed", 42)),
        "num_train_epochs": float(args.epochs),
        "max_steps": int(args.max_steps),
        "per_device_train_batch_size": int(args.micro_batch_size),
        "per_device_eval_batch_size": int(args.eval_batch_size),
        "gradient_accumulation_steps": int(args.grad_accum),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "learning_rate": float(args.lr),
        "lr_scheduler_type": str(cfg.get("training", {}).get("lr_scheduler", "cosine")),
        "warmup_ratio": float(cfg.get("training", {}).get("warmup_ratio", 0.05)),
        "weight_decay": float(cfg.get("training", {}).get("weight_decay", 0.01)),
        "max_grad_norm": float(cfg.get("training", {}).get("max_grad_norm", 1.0)),
        "optim": str(args.optim),
        "bf16": True,
        "fp16": False,
        "packing": bool(args.packing),
        "completion_only_loss": True,
        "logging_steps": int(args.logging_steps),
        "eval_strategy": "steps",
        "eval_steps": int(args.eval_steps),
        "save_strategy": "steps",
        "save_steps": int(args.save_steps),
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": not args.no_load_best,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "dataloader_pin_memory": True,
    }
    if "max_length" in sft_sig:
        sft_kwargs["max_length"] = int(args.max_seq_len)
    elif "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = int(args.max_seq_len)

    if "eval_strategy" not in sft_sig and "evaluation_strategy" in sft_sig:
        sft_kwargs["evaluation_strategy"] = sft_kwargs.pop("eval_strategy")

    if "warmup_steps" in sft_sig and "warmup_ratio" not in sft_sig:
        sft_kwargs.pop("warmup_ratio", None)
        sft_kwargs["warmup_steps"] = 10

    # Filter out any unsupported keys cleanly
    filtered_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_sig}
    dropped_keys = sorted(set(sft_kwargs) - set(filtered_kwargs))
    if dropped_keys:
        print(f"[train_trl] Note: dropped unsupported SFTConfig keys for trl {trl.__version__}: {dropped_keys}")

    training_args = SFTConfig(**filtered_kwargs)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.model.print_trainable_parameters()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    eval_metrics = {} if args.skip_final_eval else trainer.evaluate()

    export_info = export_adapter_bf16(trainer.model, adapter_dir)
    elapsed_sec = time.time() - t0

    manifest = build_env_manifest(
        cfg=cfg,
        args=args,
        liger_info=liger_info,
        fla_info=(fla_available, fla_version),
        train_stats=train_stats,
        val_stats=val_stats,
        export_info=export_info,
        train_metrics=dict(train_result.metrics),
        eval_metrics=dict(eval_metrics),
        elapsed_sec=elapsed_sec,
        best_model_checkpoint=trainer.state.best_model_checkpoint,
        best_metric=trainer.state.best_metric,
    )
    manifest_path = output_dir / "env_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (adapter_dir / "env_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[train_trl] Done in {elapsed_sec:.1f}s. Exported bf16 adapter to {adapter_dir}")
    print(f"[train_trl] Manifest written to {manifest_path}")
    print(json.dumps({"train_metrics": train_result.metrics, "eval_metrics": eval_metrics, "export": export_info}, indent=2))


if __name__ == "__main__":
    main()
