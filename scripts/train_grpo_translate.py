#!/usr/bin/env python3
"""Integrated-LoRA v2.2 GRPO RLVR Polish Trainer for `translate` (TRL 1.20.0).

Locked architecture & TRL 1.20.0 verified recipe:
- Base model: Qwen/Qwen3.5-0.8B @ pinned revision, AutoModelForCausalLM, bfloat16 ONLY.
- Warm-started from archived SFT adapter loaded as `adapter_name="default"` (`is_trainable=True`);
  TRL 1.20 auto-clones it into frozen `"ref"` when `beta > 0` (do NOT manually pre-add `"ref"`).
- Required TRL 1.20 flags: `disable_dropout=True`, `cast_lm_head_to_fp32=False`,
  `use_liger_kernel=False`, `loss_type="dr_grpo"`, `chat_template_kwargs={"enable_thinking": False}`,
  `steps_per_generation == gradient_accumulation_steps`.
- Purely deterministic verifiable translation rewards (RLVR):
    * Primary: sentence `chrF++` (`sacrebleu.metrics.CHRF(word_order=2)`) in [0, 1]
    * Secondary: target-script fidelity + applicable normalized digit preservation (only when
      source contains digits)
    * Penalties: source copying, empty output, wrong script / cross-Indic contamination,
      `<document_data>` / special-token leaks, 5-gram repetition loops, length extremes / truncation
- Exports single flat bf16 adapter (`372` tensors, ~20.691 MB) after calling `delete_adapter("ref")`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets as hf_datasets
import peft
import sacrebleu
import torch
import transformers
import trl
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CACHE_DIR = str(ROOT / ".hf_cache")
BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

_CHRF = sacrebleu.metrics.CHRF(word_order=2)
_WS_RE = re.compile(r"\s+")
_DIGIT_TRANSLATION = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_PREAMBLE_RE = re.compile(
    r"^\s*(translation|translated text|here(?:'s| is)|output|answer|note)\s*[:\-]",
    re.IGNORECASE,
)


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def _norm_digits(text: str) -> Counter[str]:
    return Counter(
        _NUMBER_TOKEN_RE.findall(_THOUSANDS_COMMA_RE.sub("", (text or "").translate(_DIGIT_TRANSLATION)))
    )


def _script_purity(text: str, lang: str) -> float:
    alpha = 0
    match = 0
    for ch in text:
        if "\u0900" <= ch <= "\u097f":
            alpha += 1
            if lang == "HI":
                match += 1
        elif "\u0c00" <= ch <= "\u0c7f":
            alpha += 1
            if lang == "TE":
                match += 1
        elif ch.isalpha():
            alpha += 1
            if lang == "EN" and ch.isascii():
                match += 1
    if alpha == 0:
        return 0.0
    return match / float(alpha)


def _has_wrong_indic_script(text: str, lang: str) -> bool:
    for ch in text:
        if "\u0900" <= ch <= "\u097f" and lang != "HI":
            return True
        if "\u0c00" <= ch <= "\u0c7f" and lang != "TE":
            return True
    return False


def _dup5_rate(text: str) -> float:
    toks = _norm_ws(text).split()
    if len(toks) < 10:
        return 0.0
    grams = [tuple(toks[i : i + 5]) for i in range(len(toks) - 4)]
    counts = Counter(grams)
    if max(counts.values(), default=0) < 3:
        return 0.0
    return 1.0 - len(set(grams)) / max(1, len(grams))


def _is_source_copy(src: str, pred: str) -> bool:
    s, p = _norm_ws(src), _norm_ws(pred)
    if not s or not p:
        return False
    if s == p:
        return True
    st, pt = set(s.split()), set(p.split())
    return len(st & pt) / max(1, len(st | pt)) >= 0.85


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "").strip()
        return str(last).strip()
    return str(completion or "").strip()


def translate_rlvr_reward(
    prompts: list[Any],
    completions: list[Any],
    src_lang: list[str],
    tgt_lang: list[str],
    source_text: list[str],
    reference: list[str],
    **kwargs: Any,
) -> list[float]:
    """Deterministic verifiable reward for EN/HI/TE translation."""
    rewards: list[float] = []
    for comp, sl, tl, src, ref in zip(completions, src_lang, tgt_lang, source_text, reference, strict=True):
        pred = _extract_text(comp)
        # Hard structural / empty / tag-leak gates
        if not pred or "<document_data>" in pred or "</document_data>" in pred or "<|im_" in pred:
            rewards.append(-1.25)
            continue
        if _is_source_copy(src, pred):
            rewards.append(-1.00)
            continue

        purity = _script_purity(pred, tl)
        wrong_indic = _has_wrong_indic_script(pred, tl)
        if purity < 0.70 or wrong_indic:
            rewards.append(-1.00)
            continue

        dup5 = _dup5_rate(pred)
        if dup5 > 0.15:
            rewards.append(float(max(-1.50, -0.80 - 2.0 * dup5)))
            continue

        # Primary verifiable signal: sentence chrF++ in [0, 1]
        chrf_01 = float(_CHRF.sentence_score(pred, [ref]).score) / 100.0

        # Secondary: script fidelity bonus (rewards >=0.95 purity)
        script_bonus = 0.08 * max(0.0, (purity - 0.80) / 0.20)

        # Secondary: normalized digit preservation (ONLY when source contains digits)
        src_digs = _norm_digits(src)
        digit_term = 0.0
        if src_digs:
            pred_digs = _norm_digits(pred)
            if pred_digs == src_digs:
                digit_term = 0.12
            else:
                # Partial/missing/hallucinated digit penalty
                digit_term = -0.25

        # Length & truncation / preamble guard
        ref_w = max(1, len(ref.split()))
        pred_w = len(pred.split())
        ratio = pred_w / float(ref_w)
        lo, hi = (0.45, 1.75) if ref_w >= 5 else (0.35, 2.25)
        len_pen = 0.35 * (max(0.0, (lo - ratio) / lo) + max(0.0, (ratio - hi) / hi))

        pre_pen = 0.35 if _PREAMBLE_RE.match(pred) else 0.0
        # Penalize abrupt unpunctuated truncation when reference ends with sentence punctuation
        trunc_pen = 0.0
        if ref and ref[-1] in ".?!।" and pred and pred[-1] not in ".?!।\"'”’)" and pred_w >= 8:
            trunc_pen = 0.08

        r = chrf_01 + script_bonus + digit_term - len_pen - 1.5 * dup5 - pre_pen - trunc_pen
        rewards.append(float(max(-1.5, min(1.5, r))))
    return rewards


def export_flat_bf16_adapter(peft_model: PeftModel, adapter_dir: Path) -> dict[str, Any]:
    """Delete frozen `ref` adapter, cast trainable `default` LoRA weights to bf16, export flat, verify."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    if "ref" in peft_model.peft_config:
        peft_model.delete_adapter("ref")
    peft_model.set_adapter("default")

    cast_count = 0
    for name, param in peft_model.named_parameters():
        if "lora_" in name and param.dtype != torch.bfloat16:
            param.data = param.data.to(torch.bfloat16)
            cast_count += 1

    peft_model.save_pretrained(str(adapter_dir))
    st_path = adapter_dir / "adapter_model.safetensors"
    assert st_path.exists(), f"Flat export failed — {st_path} not found"

    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        dtypes = sorted({str(fh.get_tensor(k).dtype) for k in keys})
        bad_prefixes = [k for k in keys if not k.startswith("base_model.model.model.layers.")]
    assert len(keys) == 372, f"Expected 372 tensors, got {len(keys)}"
    assert dtypes == ["torch.bfloat16"], f"Expected bf16 only, got {dtypes}"
    assert not bad_prefixes, f"Unexpected key prefixes: {bad_prefixes[:5]}"

    return {
        "adapter_dir": str(adapter_dir),
        "cast_lora_tensors_to_bf16": cast_count,
        "adapter_model_safetensors_mb": round(st_path.stat().st_size / (1024**2), 3),
        "tensor_count": len(keys),
        "dtypes": dtypes,
        "adapter_sha256": hashlib.sha256(st_path.read_bytes()).hexdigest(),
    }


def _get_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Integrated-LoRA v2.2 GRPO RLVR polish for `translate`")
    p.add_argument("--data-path", default="data/v2/translate/grpo_train.jsonl")
    p.add_argument("--sft-adapter", required=True, help="Archived SFT parent adapter dir")
    p.add_argument("--output-dir", default="runs/v22_grpo_translate")
    p.add_argument("--adapter-dir", default="adapters/translate_v22_grpo")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--use-kernels", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--beta", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--per-device-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=160)
    p.add_argument("--save-steps", type=int, default=40)
    p.add_argument("--save-total-limit", type=int, default=6)
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--resume-from-checkpoint", default=None)
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()

    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    sft_adapter = Path(args.sft_adapter)
    if not sft_adapter.is_absolute():
        sft_adapter = ROOT / sft_adapter
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.is_absolute():
        adapter_dir = ROOT / adapter_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt == "auto":
        resume_ckpt = get_last_checkpoint(str(output_dir))
        if not resume_ckpt:
            raise FileNotFoundError(f"No checkpoint-* found in {output_dir}")

    print(f"[grpo-translate] Loading tokenizer & AutoModelForCausalLM ({BASE_MODEL_ID} @ {BASE_REVISION}, bf16)", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, revision=BASE_REVISION, cache_dir=args.cache_dir, local_files_only=args.local_files_only
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        cache_dir=args.cache_dir,
        dtype=torch.bfloat16,
        local_files_only=args.local_files_only,
        use_kernels=args.use_kernels,
    )
    if type(base_model).__name__ != "Qwen3_5ForCausalLM":
        raise RuntimeError(f"Expected Qwen3_5ForCausalLM, got {type(base_model).__name__}")
    base_model.config.use_cache = True

    print(f"[grpo-translate] Loading SFT adapter from {sft_adapter} as trainable 'default' (TRL 1.20 auto-clones 'ref')", flush=True)
    model = PeftModel.from_pretrained(base_model, str(sft_adapter), adapter_name="default", is_trainable=True)
    model.set_adapter("default")
    model.print_trainable_parameters()

    rows = [json.loads(line) for line in data_path.open(encoding="utf-8") if line.strip()]
    train_ds = hf_datasets.Dataset.from_list(rows)
    print(f"[grpo-translate] Loaded {len(train_ds):,} GRPO prompts from {data_path}", flush=True)

    grpo_args = GRPOConfig(
        output_dir=str(output_dir),
        seed=42,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(2, min(15, args.max_steps // 10)),
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        bf16=True,
        fp16=False,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        steps_per_generation=args.grad_accum,
        num_generations=args.num_generations,
        num_iterations=1,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        beta=args.beta,
        epsilon=0.2,
        loss_type="dr_grpo",
        scale_rewards="group",
        disable_dropout=True,
        cast_lm_head_to_fp32=False,
        mask_truncated_completions=False,
        shuffle_dataset=False,
        use_liger_kernel=False,
        use_vllm=False,
        remove_unused_columns=False,
        gradient_checkpointing=args.gradient_checkpointing,
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        dataloader_pin_memory=True,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[translate_rlvr_reward],
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=None,
    )

    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    assert trainer.ref_model is None, "Expected trainer.ref_model=None (using dual-adapter 'ref')"
    assert "ref" in unwrapped.peft_config, "TRL did not auto-create 'ref' adapter!"
    for name, param in unwrapped.named_parameters():
        if ".ref." in name:
            param.requires_grad = False
    unwrapped.set_adapter("default")
    unwrapped.print_trainable_parameters()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    export_info = export_flat_bf16_adapter(trainer.accelerator.unwrap_model(trainer.model), adapter_dir)
    elapsed = time.time() - t0

    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        gpu_info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
            }
        )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _get_git_sha(),
        "task": "translate",
        "version": "v2.2_grpo",
        "sft_parent": str(sft_adapter),
        "packages": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
            "sacrebleu": sacrebleu.__version__,
        },
        "hardware": gpu_info,
        "hyperparameters": {
            "max_steps": args.max_steps,
            "lr": args.lr,
            "beta": args.beta,
            "temperature": args.temperature,
            "num_generations": args.num_generations,
            "per_device_batch_size": args.per_device_batch_size,
            "grad_accum": args.grad_accum,
            "max_completion_length": args.max_completion_length,
            "loss_type": "dr_grpo",
        },
        "export": export_info,
        "train_metrics": dict(train_result.metrics),
        "elapsed_sec": round(elapsed, 2),
    }
    (output_dir / "env_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (adapter_dir / "env_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[grpo-translate] Done in {elapsed:.1f}s -> {adapter_dir}")
    print(json.dumps({"export": export_info, "train_metrics": train_result.metrics, "hardware": gpu_info}, indent=2))


if __name__ == "__main__":
    main()
