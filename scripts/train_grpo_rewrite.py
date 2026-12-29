#!/usr/bin/env python3
"""Integrated-LoRA v2.2 GRPO RLVR Polish Trainer for `rewrite` (TRL 1.20.0).

Locked architecture invariants preserved:
- Base model: Qwen/Qwen3.5-0.8B @ pinned revision, AutoModelForCausalLM (Qwen3_5ForCausalLM), bf16 ONLY.
- Thinking mode: enable_thinking=False via GRPOConfig.chat_template_kwargs.
- Dual-adapter KL anchoring: loads v2.1 SFT adapter twice — "default" (trainable policy) and
  "ref" (frozen SFT reference, TRL 1.20 native convention in grpo_trainer.py).
  KL(policy || SFT) == 0 at step 0 with only +20.7 MB VRAM; exports a single flat r=16 bf16
  adapter (372 tensors, ~20.69 MB) after deleting "ref".
- Length-bucketed rollouts: dynamically sets max_new_tokens=112 on pure-short batches
  (simplify/gec/paradetox) and max_new_tokens=384 on pure-Cochrane batches (~3x L4 speedup).
- Purely deterministic verifiable rewards (RLVR): SARI, GLEU, ROUGE-L, anti-copy, dup5 loop penalty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import torch
import transformers
import trl
from peft import PeftModel
from rouge_score import rouge_scorer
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

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_PREAMBLE_RE = re.compile(
    r"^\s*(here(?:'s| is)|rewritten|simplified|corrected|output|answer|sure[,!]|certainly[,!])\s*[:\-]?",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    "a an the and or but if then else for of to in on at by with from as is are was were be been being "
    "have has had do does did will would shall should can could may might must this that these those it its "
    "they them their he him his she her we us our you your i me my not no nor so than too very just".split()
)

_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


# ---------------------------------------------------------------------------
# Fast, self-contained deterministic metrics (SARI, sentence-GLEU, dup5/dup3)
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", (text or "")).strip().lower()


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", (text or "").lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_sari_sentence(source: str, prediction: str, references: list[str]) -> tuple[float, float, float, float]:
    """Sentence-level SARI (Xu et al. 2016, EASSE add/delete parity), returning (sari, keep, add, delete) in [0, 100]."""
    src_toks = _tokenize_words(source)
    sys_toks = _tokenize_words(prediction)
    ref_toks_list = [_tokenize_words(r) for r in references if r and r.strip()]
    if not ref_toks_list:
        return 0.0, 0.0, 0.0, 0.0
    n_refs = len(ref_toks_list)

    keep_scores, add_scores, del_scores = [], [], []
    for n in range(1, 5):
        src_ng = _ngrams(src_toks, n)
        sys_ng = _ngrams(sys_toks, n)
        ref_ngs = [_ngrams(rt, n) for rt in ref_toks_list]

        # Average reference counts (EASSE / Xu et al. 2016)
        ref_avg: dict[tuple[str, ...], float] = {}
        all_ref_keys: set[tuple[str, ...]] = set()
        for rng_c in ref_ngs:
            all_ref_keys.update(rng_c.keys())
        for k in all_ref_keys:
            ref_avg[k] = sum(rng_c.get(k, 0) for rng_c in ref_ngs) / n_refs

        # KEEP
        src_and_sys = {k: min(src_ng[k], sys_ng[k]) for k in src_ng if k in sys_ng}
        src_and_ref = {k: min(src_ng[k], ref_avg[k]) for k in src_ng if k in ref_avg}
        keep_match = sum(min(src_and_sys.get(k, 0), src_and_ref.get(k, 0)) for k in src_and_sys)
        keep_sys_tot = sum(src_and_sys.values())
        keep_ref_tot = sum(src_and_ref.values())
        kp = keep_match / keep_sys_tot if keep_sys_tot > 0 else (1.0 if keep_ref_tot == 0 else 0.0)
        kr = keep_match / keep_ref_tot if keep_ref_tot > 0 else (1.0 if keep_sys_tot == 0 else 0.0)
        keep_scores.append((2 * kp * kr / (kp + kr)) if (kp + kr) > 0 else 0.0)

        # ADD (binary presence per EASSE)
        sys_add = {k for k in sys_ng if k not in src_ng}
        ref_add = {k for k in all_ref_keys if k not in src_ng}
        add_match = len(sys_add & ref_add)
        ap = add_match / len(sys_add) if sys_add else (1.0 if not ref_add else 0.0)
        ar = add_match / len(ref_add) if ref_add else (1.0 if not sys_add else 0.0)
        add_scores.append((2 * ap * ar / (ap + ar)) if (ap + ar) > 0 else 0.0)

        # DELETE (precision-only per Xu et al. 2016 / EASSE)
        src_del_sys = {k: src_ng[k] - min(src_ng[k], sys_ng.get(k, 0)) for k in src_ng}
        src_del_sys = {k: v for k, v in src_del_sys.items() if v > 0}
        src_del_ref = {k: src_ng[k] - min(src_ng[k], ref_avg.get(k, 0.0)) for k in src_ng}
        src_del_ref = {k: v for k, v in src_del_ref.items() if v > 0}
        del_match = sum(min(src_del_sys.get(k, 0), src_del_ref.get(k, 0.0)) for k in src_del_sys)
        del_sys_tot = sum(src_del_sys.values())
        del_ref_tot = sum(src_del_ref.values())
        dp = del_match / del_sys_tot if del_sys_tot > 0 else (1.0 if del_ref_tot == 0 else 0.0)
        del_scores.append(dp)

    keep = 100.0 * sum(keep_scores) / 4.0
    add = 100.0 * sum(add_scores) / 4.0
    delete = 100.0 * sum(del_scores) / 4.0
    sari = (keep + add + delete) / 3.0
    return sari, keep, add, delete


def compute_sentence_gleu(source: str, prediction: str, references: list[str]) -> float:
    """Fast smoothed sentence-level GLEU (Napoles et al. 2015) in [0, 1] across 1..4-grams."""
    src_toks = _tokenize_words(source)
    hyp_toks = _tokenize_words(prediction)
    if not hyp_toks:
        return 0.0
    best = 0.0
    for ref in references:
        ref_toks = _tokenize_words(ref)
        if not ref_toks:
            continue
        log_sum = 0.0
        for n in range(1, 5):
            s_ng = _ngrams(src_toks, n)
            h_ng = _ngrams(hyp_toks, n)
            r_ng = _ngrams(ref_toks, n)
            # Numerator: hyp-ref matches minus unedited source-only hyp n-grams
            hr_match = sum(min(h_ng[k], r_ng[k]) for k in h_ng if k in r_ng)
            sh_not_r = sum(max(0, min(h_ng[k], s_ng[k]) - r_ng.get(k, 0)) for k in h_ng if k in s_ng)
            num = max(0.0, hr_match - sh_not_r) + 0.5
            den = max(1, sum(h_ng.values())) + 0.5
            log_sum += math.log(num / den)
        bp = 1.0 if len(hyp_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / max(1, len(hyp_toks)))
        score = bp * math.exp(log_sum / 4.0)
        if score > best:
            best = score
    return best


def rep_ngram_rate(text: str, n: int = 5) -> float:
    """Exact repeated n-gram fraction (matches our Cochrane repetition-loop metric)."""
    words = text.lower().split()
    if len(words) < max(20, n + 4):
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def content_f1(source: str, prediction: str) -> float:
    s_words = {w.lower() for w in _WORD_RE.findall(source) if w.lower() not in _STOPWORDS and len(w) > 2}
    p_words = {w.lower() for w in _WORD_RE.findall(prediction) if w.lower() not in _STOPWORDS and len(w) > 2}
    if not s_words or not p_words:
        return 0.0
    inter = len(s_words & p_words)
    prec = inter / len(p_words)
    rec = inter / len(s_words)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def word_edit_rate(source: str, prediction: str) -> float:
    s_toks = Counter(_tokenize_words(source))
    p_toks = Counter(_tokenize_words(prediction))
    total = sum(s_toks.values()) + sum(p_toks.values())
    if total == 0:
        return 0.0
    overlap = sum(min(s_toks[k], p_toks[k]) for k in s_toks if k in p_toks)
    return 1.0 - (2.0 * overlap / total)


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "").strip()
        return str(last).strip()
    return str(completion or "").strip()


def _degeneracy_check(src: str, pred: str) -> float | None:
    """Return a hard negative reward if completion violates structural/language integrity."""
    if not pred:
        return -1.0
    if "<document_data>" in pred or "</document_data>" in pred or "<|im_" in pred:
        return -1.0
    # Reject non-ASCII / CJK language drift when source is ASCII English
    src_ascii = sum(ord(c) < 128 for c in src) / max(1, len(src))
    pred_ascii = sum(ord(c) < 128 for c in pred) / max(1, len(pred))
    if src_ascii > 0.95 and pred_ascii < 0.85:
        return -1.0
    return None


def _preamble_penalty(pred: str) -> float:
    return 0.4 if _PREAMBLE_RE.match(pred) else 0.0


def _len_violation(ratio: float, lo: float, hi: float) -> float:
    return max(0.0, (lo - ratio) / lo) + max(0.0, (ratio - hi) / hi)


# ---------------------------------------------------------------------------
# Task-gated verifiable reward function (logs per-domain diagnostics)
# ---------------------------------------------------------------------------


def rewrite_rlvr_reward(
    prompts: list[Any],
    completions: list[Any],
    task_group: list[str],
    source_text: list[str],
    references: list[list[str]],
    log_metric: Any = None,
    **kwargs: Any,
) -> list[float]:
    rewards: list[float] = []
    simp_copies, simp_saris = [], []
    coch_dup5s, coch_saris, coch_rouges = [], [], []
    gec_gleus, para_saris = [], []

    for comp, tg, src, refs in zip(completions, task_group, source_text, references, strict=True):
        pred = _extract_text(comp)
        deg = _degeneracy_check(src, pred)
        if deg is not None:
            rewards.append(deg)
            continue

        pre_pen = _preamble_penalty(pred)
        src_w = max(1, len(src.split()))
        pred_w = len(pred.split())
        dup5 = rep_ngram_rate(pred, 5)

        if tg == "simplify":
            sari, _keep, _add, _delete = compute_sari_sentence(src, pred, refs)
            sari_01 = sari / 100.0
            is_copy = _norm(pred) == _norm(src)
            simp_copies.append(1.0 if is_copy else 0.0)
            simp_saris.append(sari)

            ratio = pred_w / src_w
            if is_copy:
                rewards.append(-0.50)
                continue
            if ratio < 0.35 or dup5 > 0.25:
                rewards.append(-0.80)
                continue

            edit = word_edit_rate(src, pred)
            lazy_pen = 0.25 if edit < 0.08 else 0.0
            lviol = _len_violation(ratio, lo=0.50, hi=1.15)
            cf1 = min(content_f1(src, pred), 0.75)
            r = sari_01 + 0.15 * cf1 - 0.50 * lviol - 0.50 * dup5 - lazy_pen - pre_pen
            rewards.append(float(max(-1.0, min(1.5, r))))

        elif tg == "cochrane":
            sari = compute_sari_sentence(src, pred, refs)[0] / 100.0
            ref0 = refs[0] if refs else ""
            rouge_l = _ROUGE.score(ref0, pred)["rougeL"].fmeasure if ref0 else 0.0
            dup3 = rep_ngram_rate(pred, 3)
            coch_dup5s.append(dup5)
            coch_saris.append(sari * 100.0)
            coch_rouges.append(rouge_l * 100.0)

            if dup5 > 0.20:
                rewards.append(float(max(-1.5, -0.80 - dup5)))
                continue

            ref_w = max(1, len(ref0.split()))
            ratio = pred_w / ref_w
            lviol = _len_violation(ratio, lo=0.45, hi=1.55)
            trunc_pen = 0.20 if (pred and pred[-1] not in ".!?\"')") else 0.0
            r = (
                0.60 * sari
                + 0.60 * rouge_l
                - 2.00 * dup5
                - 0.50 * max(0.0, dup3 - 0.15)
                - 0.40 * lviol
                - trunc_pen
                - pre_pen
            )
            rewards.append(float(max(-1.5, min(1.5, r))))

        elif tg == "gec":
            gleu = compute_sentence_gleu(src, pred, refs)
            sari = compute_sari_sentence(src, pred, refs)[0] / 100.0
            gec_gleus.append(gleu * 100.0)
            ratio = pred_w / src_w
            if ratio < 0.50 or dup5 > 0.25:
                rewards.append(-0.80)
                continue
            lviol = _len_violation(ratio, lo=0.72, hi=1.28)
            r = 0.70 * gleu + 0.30 * sari - 0.50 * lviol - 0.50 * dup5 - pre_pen
            rewards.append(float(max(-1.0, min(1.5, r))))

        elif tg == "paradetox":
            sari = compute_sari_sentence(src, pred, refs)[0] / 100.0
            ref0 = refs[0] if refs else ""
            rouge_l = _ROUGE.score(ref0, pred)["rougeL"].fmeasure if ref0 else 0.0
            para_saris.append(sari * 100.0)
            if _norm(pred) == _norm(src):
                rewards.append(-0.50)
                continue
            ratio = pred_w / src_w
            if ratio < 0.30 or dup5 > 0.25:
                rewards.append(-0.80)
                continue
            lviol = _len_violation(ratio, lo=0.50, hi=1.40)
            r = 0.65 * sari + 0.35 * rouge_l - 0.40 * lviol - 0.50 * dup5 - pre_pen
            rewards.append(float(max(-1.0, min(1.5, r))))

        else:
            sari = compute_sari_sentence(src, pred, refs)[0] / 100.0
            rewards.append(float(sari - pre_pen))

    if callable(log_metric):
        if simp_copies:
            log_metric("rlvr/simplify_copy_rate", sum(simp_copies) / len(simp_copies))
            log_metric("rlvr/simplify_sari", sum(simp_saris) / len(simp_saris))
        if coch_dup5s:
            log_metric("rlvr/cochrane_dup5", sum(coch_dup5s) / len(coch_dup5s))
            log_metric("rlvr/cochrane_loop_rate", sum(x > 0.25 for x in coch_dup5s) / len(coch_dup5s))
            log_metric("rlvr/cochrane_sari", sum(coch_saris) / len(coch_saris))
            log_metric("rlvr/cochrane_rougeL", sum(coch_rouges) / len(coch_rouges))
        if gec_gleus:
            log_metric("rlvr/gec_gleu", sum(gec_gleus) / len(gec_gleus))
        if para_saris:
            log_metric("rlvr/paradetox_sari", sum(para_saris) / len(para_saris))

    return rewards


# ---------------------------------------------------------------------------
# Length-bucketed GRPOTrainer subclass (112 tok for short blocks, 384 Cochrane)
# ---------------------------------------------------------------------------


class LengthAwareGRPOTrainer(GRPOTrainer):
    def __init__(self, *args: Any, short_max_new_tokens: int = 112, long_max_new_tokens: int = 384, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.short_max_new_tokens = short_max_new_tokens
        self.long_max_new_tokens = long_max_new_tokens

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        is_long = any(x.get("task_group") == "cochrane" for x in inputs)
        target_cap = self.long_max_new_tokens if is_long else self.short_max_new_tokens
        # Note: in TRL 1.20 dr_grpo, max_completion_length also acts as the loss normalization
        # denominator, intentionally scaling short (112) vs. long (384) per-token loss weights.
        self.max_completion_length = target_cap
        if getattr(self, "generation_config", None) is not None:
            self.generation_config.max_new_tokens = target_cap
        return super()._generate_and_score_completions(inputs)


def _get_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def export_flat_bf16_adapter(peft_model: PeftModel, adapter_dir: Path) -> dict[str, Any]:
    """Delete frozen `ref` adapter, cast trainable `default` LoRA weights to bf16, export flat, and verify."""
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
    assert st_path.exists(), f"Flat export failed — {st_path} not found! Contents: {list(adapter_dir.iterdir())}"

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Integrated-LoRA v2.2 GRPO RLVR polish for rewrite")
    p.add_argument("--data-path", default="data/v2/rewrite/grpo_train.jsonl")
    p.add_argument("--sft-adapter", default="adapters/rewrite_v21", help="Archived v2.1 SFT parent adapter (never warm-start from already-GRPO-polished adapters/rewrite)")
    p.add_argument("--output-dir", default="runs/v22_grpo_rewrite")
    p.add_argument("--adapter-dir", default="adapters/rewrite_v22_grpo")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--use-kernels", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.02)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--per-device-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--short-max-new-tokens", type=int, default=112)
    p.add_argument("--long-max-new-tokens", type=int, default=384)
    p.add_argument("--save-steps", type=int, default=40)
    p.add_argument("--save-total-limit", type=int, default=4)
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--smoke", action="store_true", help="5-step local RTX 5060 smoke preset")
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()

    if args.smoke:
        args.max_steps = 5
        args.num_generations = 4
        args.per_device_batch_size = 4
        args.grad_accum = 2
        args.short_max_new_tokens = 64
        args.long_max_new_tokens = 128
        args.save_steps = 5
        args.logging_steps = 1
        args.gradient_checkpointing = True
        args.use_kernels = False
        args.local_files_only = True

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

    print(f"[grpo] Loading tokenizer & AutoModelForCausalLM ({BASE_MODEL_ID} @ {BASE_REVISION}, bf16)", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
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

    # Warm-start PeftModel with "default" trainable; TRL 1.20 automatically clones it into frozen "ref" when beta > 0.
    print(f"[grpo] Warm-starting PeftModel from {sft_adapter} ('default' trainable; TRL 1.20 auto-clones 'ref')", flush=True)
    model = PeftModel.from_pretrained(
        base_model, str(sft_adapter), adapter_name="default", is_trainable=True
    )
    model.set_adapter("default")
    assert model.active_adapter == "default", f"Expected active_adapter='default', got {model.active_adapter}"
    model.print_trainable_parameters()

    # Load pre-bucketed GRPO dataset
    raw_rows = [json.loads(line) for line in data_path.open(encoding="utf-8") if line.strip()]
    if args.smoke:
        # Include 1 short block + 1 Cochrane block so smoke test verifies BOTH paths!
        short_ex = [r for r in raw_rows if r["task_group"] != "cochrane"][:12]
        coch_ex = [r for r in raw_rows if r["task_group"] == "cochrane"][:4]
        raw_rows = short_ex[:4] + coch_ex[:4] + short_ex[4:12]
    train_ds = hf_datasets.Dataset.from_list(raw_rows)
    print(f"[grpo] Loaded {len(train_ds)} prompts (task_groups={dict(Counter(r['task_group'] for r in raw_rows))})", flush=True)

    # steps_per_generation == grad_accum skips redundant old_per_token_logps pass when num_iterations==1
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
        gradient_checkpointing=args.gradient_checkpointing,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        steps_per_generation=args.grad_accum,
        num_generations=args.num_generations,
        num_iterations=1,
        max_completion_length=args.long_max_new_tokens,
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
        shuffle_dataset=False,  # preserve pure-short vs pure-cochrane length buckets!
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        use_liger_kernel=False,
        use_vllm=False,
        remove_unused_columns=False,
    )

    trainer = LengthAwareGRPOTrainer(
        model=model,
        reward_funcs=[rewrite_rlvr_reward],
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=None,
        short_max_new_tokens=args.short_max_new_tokens,
        long_max_new_tokens=args.long_max_new_tokens,
    )

    # Verify TRL did NOT create a duplicate ref_model and DID clone frozen "ref" adapter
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
    elapsed_sec = time.time() - t0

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
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "task": "rewrite_grpo_rlvr",
        "base_model_id": BASE_MODEL_ID,
        "base_revision": BASE_REVISION,
        "sft_warmstart_adapter": str(sft_adapter),
        "kl_anchor": "dual-adapter frozen 'ref' copy of v2.1 SFT",
        "precision": "bfloat16",
        "enable_thinking": False,
        "smoke": bool(args.smoke),
        "packages": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
        },
        "hardware": gpu_info,
        "hyperparameters": {
            "max_steps": args.max_steps,
            "learning_rate": args.lr,
            "beta": args.beta,
            "temperature": args.temperature,
            "num_generations": args.num_generations,
            "per_device_train_batch_size": args.per_device_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "short_max_new_tokens": args.short_max_new_tokens,
            "long_max_new_tokens": args.long_max_new_tokens,
            "loss_type": "dr_grpo",
            "disable_dropout": True,
            "use_kernels": args.use_kernels,
        },
        "export": export_info,
        "train_metrics": dict(train_result.metrics),
        "elapsed_sec": round(elapsed_sec, 2),
    }
    (output_dir / "env_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (adapter_dir / "env_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[grpo] Done in {elapsed_sec:.1f}s. Exported flat bf16 adapter to {adapter_dir}", flush=True)
    print(json.dumps({"export": export_info, "train_metrics": train_result.metrics, "hardware": gpu_info}, indent=2))


if __name__ == "__main__":
    main()
