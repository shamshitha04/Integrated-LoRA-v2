"""Reproducible evaluation runner for Integrated LoRA (M4-M7, M12).

Implements Milestone 4 (`fncall`), Milestone 5 (`summarize`), and Milestone 6 (`rewrite`)
evaluation supporting both untouched zero-shot base model evaluation and PEFT adapter
evaluation on identical frozen test splits and deterministic decoding settings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SACREBLEU", str(Path(__file__).resolve().parent.parent / ".hf_cache" / "sacrebleu"))

import torch
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import (  # noqa: E402
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_BASE_REVISION,
    format_chat_prompt,
    get_eos_token_ids,
    load_base_model_and_tokenizer,
)
from src.tools import FnCallEnvelope, validate_fncall_output  # noqa: E402


def _mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 3)


def _normalize_args(args: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in args.items():
        if v is None:
            continue
        if isinstance(v, str):
            out[k] = v.strip()
        elif isinstance(v, list):
            out[k] = [x.strip() if isinstance(x, str) else x for x in v]
        else:
            out[k] = v
    return out


def _extract_json_payload(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            txt = "\n".join(lines).strip()
    return txt


def _score_fncall_prediction(row: dict[str, Any], raw_output: str) -> dict[str, Any]:
    expected = row["expected"]
    domain = row["domain"]
    cleaned = _extract_json_payload(raw_output)

    parsed_ok = False
    pred_action: str | None = None
    pred_tool: str | None = None
    pred_args: dict[str, Any] | None = None
    schema_errors: list[str] = []

    if domain == "local_tools":
        res = validate_fncall_output(cleaned)
        parsed_ok = res.ok
        pred_action = res.action
        pred_tool = res.tool_name
        pred_args = res.arguments
        schema_errors = list(res.errors)
    else:
        try:
            obj = json.loads(cleaned)
            env = FnCallEnvelope.model_validate(obj)
            parsed_ok = True
            pred_action = env.action
            pred_tool = env.tool_name
            pred_args = env.arguments
        except Exception as exc:
            schema_errors = [str(exc)[:200]]

    exp_action = expected["action"]
    action_match = parsed_ok and (pred_action == exp_action)
    tool_match = False
    arg_exact = False
    if exp_action == "tool_call":
        tool_match = parsed_ok and pred_action == "tool_call" and (pred_tool == expected.get("tool_name"))
        if tool_match:
            arg_exact = _normalize_args(pred_args) == _normalize_args(expected.get("arguments"))

    return {
        "id": row["id"],
        "domain": domain,
        "source": row["source"],
        "expected_action": exp_action,
        "expected_tool": expected.get("tool_name"),
        "pred_action": pred_action,
        "pred_tool": pred_tool,
        "json_valid": parsed_ok,
        "action_match": action_match,
        "tool_match": tool_match,
        "arg_exact": arg_exact,
        "schema_errors": schema_errors,
        "raw_output": raw_output,
    }


def _aggregate_fncall_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    tool_recs = [r for r in records if r["expected_action"] == "tool_call"]
    clarify_recs = [r for r in records if r["expected_action"] == "clarify"]
    notool_recs = [r for r in records if r["expected_action"] == "no_tool"]

    def rate(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den > 0 else 0.0

    return {
        "n": n,
        "json_validity_pct": rate(sum(1 for r in records if r["json_valid"]), n),
        "action_accuracy_pct": rate(sum(1 for r in records if r["action_match"]), n),
        "tool_call_n": len(tool_recs),
        "tool_accuracy_pct": rate(sum(1 for r in tool_recs if r["tool_match"]), len(tool_recs)),
        "arg_exact_match_pct": rate(sum(1 for r in tool_recs if r["arg_exact"]), len(tool_recs)),
        "clarify_n": len(clarify_recs),
        "clarify_rate_pct": rate(sum(1 for r in clarify_recs if r["action_match"]), len(clarify_recs)),
        "no_tool_n": len(notool_recs),
        "no_tool_rate_pct": rate(sum(1 for r in notool_recs if r["action_match"]), len(notool_recs)),
    }


def evaluate_fncall(
    test_path: Path,
    out_dir: Path,
    adapter_path: Path | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model, tokenizer, load_info = load_base_model_and_tokenizer()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    mode = "zero_shot_base"
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path), adapter_name="fncall")
        model.set_adapter("fncall")
        model.eval()
        mode = f"adapter:{adapter_path}"

    prompts = [
        format_chat_prompt(tokenizer, r["messages"][:-1], enable_thinking=False, add_generation_prompt=True)
        for r in rows
    ]

    eos_ids = get_eos_token_ids(model, tokenizer)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    raw_outputs: list[str] = []
    total_gen_tokens = 0

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        for i in range(len(batch_prompts)):
            out_tokens = gen_ids[i, in_len:]
            # Count non-pad generated tokens
            non_pad = int((out_tokens != tokenizer.pad_token_id).sum().item())
            total_gen_tokens += non_pad
            raw_outputs.append(tokenizer.decode(out_tokens, skip_special_tokens=True))

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    scored = [_score_fncall_prediction(r, out) for r, out in zip(rows, raw_outputs)]
    glaive_scored = [s for s in scored if s["domain"] == "glaive"]
    local_scored = [s for s in scored if s["domain"] == "local_tools"]

    run_id = f"fncall_{'adapter' if adapter_path else 'baseline'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    summary = {
        "run_id": run_id,
        "task": "fncall",
        "mode": mode,
        "base_model_id": DEFAULT_BASE_MODEL_ID,
        "base_revision": DEFAULT_BASE_REVISION,
        "model_class": load_info["model_class"],
        "decoding": {
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "eos_token_ids": eos_ids,
        },
        "test_path": str(test_path),
        "runtime_s": round(elapsed_s, 2),
        "avg_latency_ms_per_example": round(1000.0 * elapsed_s / max(1, len(rows)), 2),
        "total_generated_tokens": total_gen_tokens,
        "throughput_tokens_per_sec": round(total_gen_tokens / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated()),
        "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved()),
        "metrics_overall": _aggregate_fncall_metrics(scored),
        "metrics_glaive": _aggregate_fncall_metrics(glaive_scored),
        "metrics_local_tools": _aggregate_fncall_metrics(local_scored),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in scored:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return summary


DEFAULT_BERTSCORE_MODEL = "FacebookAI/roberta-large"
DEFAULT_BERTSCORE_REVISION = "722cf37b1afa9454edce342e7895e588b6ff1d59"


def evaluate_summarize(
    test_path: Path,
    out_dir: Path,
    adapter_path: Path | None = None,
    batch_size: int = 16,
    max_new_tokens: int = 160,
    bertscore_model: str = DEFAULT_BERTSCORE_MODEL,
    bertscore_revision: str = DEFAULT_BERTSCORE_REVISION,
) -> dict[str, Any]:
    import os
    import random

    import bert_score
    import rouge_score
    from rouge_score import rouge_scorer

    from src.model import DEFAULT_CACHE_DIR

    # Fail-fast verify offline BERTScore snapshot before spending GPU time generating
    bs_snap = str(
        Path(DEFAULT_CACHE_DIR)
        / f"models--{bertscore_model.replace('/', '--')}"
        / "snapshots"
        / bertscore_revision
    )
    if not (Path(bs_snap) / "model.safetensors").exists():
        raise FileNotFoundError(f"Offline BERTScore snapshot not found at {bs_snap}")

    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model, tokenizer, load_info = load_base_model_and_tokenizer()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    mode = "zero_shot_base"
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path), adapter_name="summarize")
        model.set_adapter("summarize")
        model.eval()
        mode = f"adapter:{adapter_path}"

    prompts = [
        format_chat_prompt(tokenizer, r["messages"][:-1], enable_thinking=False, add_generation_prompt=True)
        for r in rows
    ]
    eos_ids = get_eos_token_ids(model, tokenizer)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    preds: list[str] = []
    total_gen_tokens = 0

    for b_idx, start in enumerate(range(0, len(prompts), batch_size), start=1):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        for i in range(len(batch_prompts)):
            out_tokens = gen_ids[i, in_len:]
            total_gen_tokens += int((out_tokens != tokenizer.pad_token_id).sum().item())
            preds.append(tokenizer.decode(out_tokens, skip_special_tokens=True).strip())
        if b_idx % 10 == 0 or start + len(batch_prompts) >= len(prompts):
            print(
                f"[summarize] {min(start + len(batch_prompts), len(prompts))}/{len(prompts)} "
                f"elapsed={round(time.perf_counter() - t0, 1)}s",
                flush=True,
            )

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    gen_peak_alloc = _mb(torch.cuda.max_memory_allocated())
    gen_peak_resv = _mb(torch.cuda.max_memory_reserved())

    # Persist raw predictions immediately before running metric scorers
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r, pred in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "prediction": pred}, ensure_ascii=False) + "\n")

    # Free Qwen3.5 before loading roberta-large for BERTScore so GPU stays well under 8 GB
    del model
    torch.cuda.empty_cache()

    refs = [r["reference"] for r in rows]
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_list, r2_list, rl_list = [], [], []
    for pred, ref in zip(preds, refs):
        sc = scorer.score(ref, pred)
        r1_list.append(sc["rouge1"].fmeasure)
        r2_list.append(sc["rouge2"].fmeasure)
        rl_list.append(sc["rougeL"].fmeasure)

    # Run BERTScore strictly offline using verified local roberta-large snapshot
    os.environ["HF_HUB_OFFLINE"] = "1"
    (bs_P, bs_R, bs_F1), bs_hash = bert_score.score(
        preds,
        refs,
        model_type=bs_snap,
        num_layers=17,
        lang="en",
        device="cuda",
        batch_size=32,
        return_hash=True,
        verbose=False,
    )
    bs_f1_list = [float(x) for x in bs_F1.tolist()]
    bs_p_list = [float(x) for x in bs_P.tolist()]
    bs_r_list = [float(x) for x in bs_R.tolist()]

    scored_rows = []
    for r, pred, r1, r2, rl, bp, br, bf in zip(rows, preds, r1_list, r2_list, rl_list, bs_p_list, bs_r_list, bs_f1_list):
        scored_rows.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "source": r["source"],
                "input_user": r["messages"][1]["content"],
                "reference": r["reference"],
                "prediction": pred,
                "rouge1_f1": round(r1 * 100.0, 2),
                "rouge2_f1": round(r2 * 100.0, 2),
                "rougeL_f1": round(rl * 100.0, 2),
                "bertscore_f1": round(bf * 100.0, 2),
            }
        )

    def agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "rouge1_f1": round(sum(x["rouge1_f1"] for x in items) / n, 2),
            "rouge2_f1": round(sum(x["rouge2_f1"] for x in items) / n, 2),
            "rougeL_f1": round(sum(x["rougeL_f1"] for x in items) / n, 2),
            "bertscore_f1": round(sum(x["bertscore_f1"] for x in items) / n, 2),
        }

    run_id = f"summarize_{'adapter' if adapter_path else 'baseline'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    summary = {
        "run_id": run_id,
        "task": "summarize",
        "mode": mode,
        "base_model_id": DEFAULT_BASE_MODEL_ID,
        "base_revision": DEFAULT_BASE_REVISION,
        "model_class": load_info["model_class"],
        "decoding": {
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "eos_token_ids": eos_ids,
        },
        "metric_signatures": {
            "rouge_score_version": getattr(rouge_score, "__version__", "0.1.2"),
            "rouge_stemmer": True,
            "bert_score_version": bert_score.__version__,
            "bert_score_model": bertscore_model,
            "bert_score_hash": bs_hash,
        },
        "test_path": str(test_path),
        "runtime_s": round(elapsed_s, 2),
        "avg_latency_ms_per_example": round(1000.0 * elapsed_s / max(1, len(rows)), 2),
        "total_generated_tokens": total_gen_tokens,
        "throughput_tokens_per_sec": round(total_gen_tokens / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "peak_allocated_mb": gen_peak_alloc,
        "peak_reserved_mb": gen_peak_resv,
        "metrics_overall": agg(scored_rows),
        "metrics_dialogsum_human": agg([x for x in scored_rows if x["domain"] == "dialogsum"]),
        "metrics_finepersonas_email": agg([x for x in scored_rows if x["domain"] == "finepersonas_email"]),
        "metrics_custom_action_email": agg([x for x in scored_rows if x["domain"] == "custom_action_email"]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in scored_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Export deterministic 30-item manual factual-consistency review sheet (15 chat + 10 FP email + 5 custom)
    rng = random.Random(42)
    by_dom = {
        "dialogsum": [x for x in scored_rows if x["domain"] == "dialogsum"],
        "finepersonas_email": [x for x in scored_rows if x["domain"] == "finepersonas_email"],
        "custom_action_email": [x for x in scored_rows if x["domain"] == "custom_action_email"],
    }
    review_sheet = (
        rng.sample(by_dom["dialogsum"], min(15, len(by_dom["dialogsum"])))
        + rng.sample(by_dom["finepersonas_email"], min(10, len(by_dom["finepersonas_email"])))
        + rng.sample(by_dom["custom_action_email"], min(5, len(by_dom["custom_action_email"])))
    )
    (out_dir / "manual_review_30.json").write_text(
        json.dumps(review_sheet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


# =============================================================================
# Milestone 6: `rewrite` Evaluation (SARI + JFLEG GLEU + Edit Diagnostics)
# =============================================================================

_SARI_TOK_RE = re.compile(r"\w+|[^\w\s]")


def _sari_tokens(text: str) -> list[str]:
    return _SARI_TOK_RE.findall((text or "").lower())


def _gleu_tokens(text: str) -> list[str]:
    """Case-sensitive word + punctuation tokenizer (aligns normal English output with JFLEG refs)."""
    return _SARI_TOK_RE.findall(text or "")


def _ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_sari_sentence(orig: str, sys_out: str, refs: list[str]) -> tuple[float, float, float, float]:
    """Compute Xu et al. (2016) sentence SARI (0-100) plus (keep_f1, add_f1, del_p)."""
    o_toks = _sari_tokens(orig)
    s_toks = _sari_tokens(sys_out)
    r_toks_list = [_sari_tokens(r) for r in refs if r is not None]
    if not r_toks_list:
        r_toks_list = [[]]
    num_refs = float(len(r_toks_list))

    keep_scores: list[float] = []
    add_scores: list[float] = []
    del_scores: list[float] = []

    for n in range(1, 5):
        o_cnt = _ngram_counts(o_toks, n)
        s_cnt = _ngram_counts(s_toks, n)
        r_sum: Counter[tuple[str, ...]] = Counter()
        for rt in r_toks_list:
            r_sum.update(_ngram_counts(rt, n))
        r_avg = {g: c / num_refs for g, c in r_sum.items()}

        # KEEP F1
        o_and_s = {g: min(o_cnt[g], s_cnt[g]) for g in o_cnt if g in s_cnt}
        o_and_r = {g: min(float(o_cnt[g]), r_avg[g]) for g in o_cnt if g in r_avg}
        k_match = sum(min(float(o_and_s[g]), o_and_r.get(g, 0.0)) for g in o_and_s)
        k_sys_tot = float(sum(o_and_s.values()))
        k_ref_tot = float(sum(o_and_r.values()))
        if k_sys_tot == 0.0 and k_ref_tot == 0.0:
            keep_f1 = 1.0
        elif k_sys_tot == 0.0 or k_ref_tot == 0.0 or k_match == 0.0:
            keep_f1 = 0.0
        else:
            kp = k_match / k_sys_tot
            kr = k_match / k_ref_tot
            keep_f1 = 2.0 * kp * kr / (kp + kr)
        keep_scores.append(keep_f1)

        # ADD F1 (set-based per Xu et al., 2016 / EASSE)
        add_sys = set(s_cnt.keys()) - set(o_cnt.keys())
        add_ref = set(r_sum.keys()) - set(o_cnt.keys())
        if not add_sys and not add_ref:
            add_f1 = 1.0
        elif not add_sys or not add_ref:
            add_f1 = 0.0
        else:
            a_match = float(len(add_sys & add_ref))
            if a_match == 0.0:
                add_f1 = 0.0
            else:
                ap = a_match / len(add_sys)
                ar = a_match / len(add_ref)
                add_f1 = 2.0 * ap * ar / (ap + ar)
        add_scores.append(add_f1)

        # DELETE Precision (precision-only per Xu et al., 2016)
        o_not_s = {g: float(o_cnt[g] - s_cnt.get(g, 0)) for g in o_cnt if o_cnt[g] > s_cnt.get(g, 0)}
        o_not_r = {g: float(o_cnt[g]) - r_avg.get(g, 0.0) for g in o_cnt if float(o_cnt[g]) > r_avg.get(g, 0.0)}
        d_match = sum(min(o_not_s[g], o_not_r.get(g, 0.0)) for g in o_not_s)
        d_sys_tot = float(sum(o_not_s.values()))
        d_ref_tot = float(sum(o_not_r.values()))
        if d_sys_tot == 0.0 and d_ref_tot == 0.0:
            del_p = 1.0
        elif d_sys_tot == 0.0 or d_ref_tot == 0.0:
            del_p = 0.0
        else:
            del_p = d_match / d_sys_tot
        del_scores.append(del_p)

    avg_keep = sum(keep_scores) / 4.0
    avg_add = sum(add_scores) / 4.0
    avg_del = sum(del_scores) / 4.0
    sari = 100.0 * (avg_keep + avg_add + avg_del) / 3.0
    return sari, 100.0 * avg_keep, 100.0 * avg_add, 100.0 * avg_del


def compute_corpus_gleu(
    sources: list[str],
    hypotheses: list[str],
    references_list: list[list[str]],
    num_iterations: int = 500,
    seed: int = 42,
) -> float:
    """Compute internal corpus GLEU (0-100) with repository tokenization and reference sampling."""
    n_sent = len(sources)
    if n_sent == 0:
        return 0.0

    # Precompute per-sentence, per-reference n-gram stats (case-sensitive word+punct tokens)
    precomp: list[list[tuple[int, int, list[int], list[int]]]] = []
    for src, hyp, refs in zip(sources, hypotheses, references_list):
        s_toks = _gleu_tokens(src)
        h_toks = _gleu_tokens(hyp)
        h_len = len(h_toks)
        h_ng = [_ngram_counts(h_toks, n) for n in range(1, 5)]
        s_ng = [_ngram_counts(s_toks, n) for n in range(1, 5)]
        ref_entries: list[tuple[int, int, list[int], list[int]]] = []
        for ref in refs:
            r_toks = _gleu_tokens(ref)
            r_len = len(r_toks)
            r_ng = [_ngram_counts(r_toks, n) for n in range(1, 5)]
            nums: list[int] = []
            dens: list[int] = []
            for idx in range(4):
                match = sum((h_ng[idx] & r_ng[idx]).values())
                src_only = s_ng[idx] - r_ng[idx]
                pen = sum((h_ng[idx] & src_only).values())
                nums.append(match - pen)
                dens.append(sum(h_ng[idx].values()))
            ref_entries.append((h_len, r_len, nums, dens))
        precomp.append(ref_entries)

    rng = random.Random(seed)
    all_single_ref = all(len(entries) == 1 for entries in precomp)
    iters = 1 if all_single_ref else num_iterations
    scores: list[float] = []
    for _ in range(iters):
        tot_h = 0
        tot_r = 0
        tot_num = [0, 0, 0, 0]
        tot_den = [0, 0, 0, 0]
        for entries in precomp:
            h_len, r_len, nums, dens = entries[0] if len(entries) == 1 else entries[rng.randrange(len(entries))]
            tot_h += h_len
            tot_r += r_len
            for k in range(4):
                tot_num[k] += nums[k]
                tot_den[k] += dens[k]
        if tot_h == 0:
            scores.append(0.0)
            continue
        bp = 1.0 if tot_h >= tot_r else math.exp(1.0 - (tot_r / float(tot_h)))
        log_prec_sum = 0.0
        zero_prec = False
        for k in range(4):
            if tot_den[k] <= 0 or tot_num[k] <= 0:
                zero_prec = True
                break
            log_prec_sum += math.log(tot_num[k] / float(tot_den[k]))
        scores.append(0.0 if zero_prec else 100.0 * bp * math.exp(log_prec_sum / 4.0))
    return round(sum(scores) / len(scores), 2)


def _token_edit_rate(orig: str, hyp: str) -> float:
    """Normalized Levenshtein word edit distance (0.0 = exact copy, 1.0 = full replacement)."""
    a = _sari_tokens(orig)
    b = _sari_tokens(hyp)
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        curr = [i]
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1] / float(max(len(a), len(b)))


def _summarize_rewrite_slice(rows: list[dict[str, Any]], include_gleu: bool = False) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": n,
        "sari": round(sum(r["sari"] for r in rows) / n, 2),
        "sari_keep": round(sum(r["sari_keep"] for r in rows) / n, 2),
        "sari_add": round(sum(r["sari_add"] for r in rows) / n, 2),
        "sari_delete": round(sum(r["sari_delete"] for r in rows) / n, 2),
        "exact_copy_rate_pct": round(100.0 * sum(1 for r in rows if r["exact_copy"]) / n, 2),
        "avg_word_edit_rate": round(sum(r["word_edit_rate"] for r in rows) / n, 4),
        "avg_length_ratio": round(sum(r["length_ratio"] for r in rows) / n, 3),
    }
    if include_gleu:
        out["gleu"] = compute_corpus_gleu(
            [r["source_text"] for r in rows],
            [r["prediction"] for r in rows],
            [r["references"] for r in rows],
            num_iterations=500,
            seed=42,
        )
    return out


def evaluate_rewrite(
    test_path: Path,
    out_dir: Path,
    adapter_path: Path | None = None,
    batch_size: int = 32,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    torch.cuda.reset_peak_memory_stats()
    base_model, tokenizer, meta = load_base_model_and_tokenizer()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, str(adapter_path), adapter_name="rewrite")
        model.set_adapter("rewrite")
        mode_name = f"adapter:{adapter_path}"
        run_prefix = "rewrite_adapter"
    else:
        model = base_model
        mode_name = "zero_shot_base"
        run_prefix = "rewrite_baseline"

    model.eval()
    eos_token_ids = get_eos_token_ids(model, tokenizer)
    prompts = [
        format_chat_prompt(tokenizer, r["messages"][:-1], enable_thinking=False, add_generation_prompt=True)
        for r in rows
    ]

    t0 = time.perf_counter()
    predictions: list[str] = []
    total_gen_tokens = 0
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_token_ids,
            )
        gen_ids = out_ids[:, in_len:]
        for seq in gen_ids:
            seq_list = seq.tolist()
            n_tok = len(seq_list)
            for idx_tok, tok_id in enumerate(seq_list):
                if tok_id in eos_token_ids or tok_id == tokenizer.pad_token_id:
                    n_tok = idx_tok + 1
                    break
            total_gen_tokens += n_tok
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        predictions.extend(d.strip() for d in decoded)
        if (start // batch_size + 1) % 10 == 0 or start + batch_size >= len(prompts):
            print(f"[rewrite] {min(start + batch_size, len(prompts))}/{len(prompts)} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    runtime_s = time.perf_counter() - t0
    peak_alloc = _mb(torch.cuda.max_memory_allocated())
    peak_resv = _mb(torch.cuda.max_memory_reserved())

    scored_rows: list[dict[str, Any]] = []
    for row, pred in zip(rows, predictions):
        src_text = row["source_text"]
        refs = row.get("references") or [row["reference"]]
        sari, s_keep, s_add, s_del = compute_sari_sentence(src_text, pred, refs)
        exact_copy = pred.strip().lower() == src_text.strip().lower()
        wer = _token_edit_rate(src_text, pred)
        len_ratio = len(pred.split()) / float(max(1, len(src_text.split())))
        scored_rows.append({
            "id": row["id"],
            "domain": row["domain"],
            "task": row["task"],
            "tone": row.get("tone"),
            "source": row["source"],
            "input_user": row["messages"][1]["content"],
            "source_text": src_text,
            "reference": row["reference"],
            "references": refs,
            "prediction": pred,
            "sari": round(sari, 2),
            "sari_keep": round(s_keep, 2),
            "sari_add": round(s_add, 2),
            "sari_delete": round(s_del, 2),
            "exact_copy": exact_copy,
            "word_edit_rate": round(wer, 4),
            "length_ratio": round(len_ratio, 3),
        })

    coedit_rows = [r for r in scored_rows if r["domain"] == "coedit"]
    jfleg_rows = [r for r in scored_rows if r["domain"] == "jfleg"]
    tone_rows = [r for r in scored_rows if r["domain"] == "custom_five_tone"]

    by_coedit_task = {
        t: _summarize_rewrite_slice([r for r in coedit_rows if r["task"] == t])
        for t in sorted({r["task"] for r in coedit_rows})
    }
    by_tone = {
        t: _summarize_rewrite_slice([r for r in tone_rows if r["tone"] == t])
        for t in ("professional", "friendly", "polite", "assertive", "casual")
    }

    run_id = f"{run_prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    summary = {
        "run_id": run_id,
        "task": "rewrite",
        "mode": mode_name,
        "base_model_id": DEFAULT_BASE_MODEL_ID,
        "base_revision": DEFAULT_BASE_REVISION,
        "model_class": meta["model_class"],
        "decoding": {
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "eos_token_ids": eos_token_ids,
        },
        "metric_signatures": {
            "sari": "Internal sentence SARI (1..4-gram keep_F1, add_F1, del_P; lowercase regex word/punct tokenizer)",
            "gleu": "Napoles-2015/2016 JFLEG corpus GLEU (4-gram, 4 refs, 500 sampling iterations, seed=42, case-sensitive word+punct tokenizer)",
        },
        "test_path": str(test_path),
        "runtime_s": round(runtime_s, 2),
        "avg_latency_ms_per_example": round((runtime_s / max(1, len(rows))) * 1000.0, 2),
        "total_generated_tokens": total_gen_tokens,
        "throughput_tokens_per_sec": round(total_gen_tokens / max(1e-6, runtime_s), 2),
        "peak_allocated_mb": peak_alloc,
        "peak_reserved_mb": peak_resv,
        "metrics_coedit_human": _summarize_rewrite_slice(coedit_rows),
        "metrics_coedit_by_task": by_coedit_task,
        "metrics_jfleg_human": _summarize_rewrite_slice(jfleg_rows, include_gleu=True),
        "metrics_five_tone_synthetic": _summarize_rewrite_slice(tone_rows),
        "metrics_five_tone_by_tone": by_tone,
    }

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in scored_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export deterministic balanced 30-item manual review sheet:
    # 4 per tone * 5 tones (20) + 5 CoEdIT human + 5 JFLEG human = 30
    rng = random.Random(42)
    review_sheet: list[dict[str, Any]] = []
    for tone in ("professional", "friendly", "polite", "assertive", "casual"):
        pool = [r for r in tone_rows if r["tone"] == tone]
        review_sheet.extend(rng.sample(pool, min(4, len(pool))))
    review_sheet.extend(rng.sample(coedit_rows, min(5, len(coedit_rows))))
    review_sheet.extend(rng.sample(jfleg_rows, min(5, len(jfleg_rows))))
    (out_dir / "manual_review_30.json").write_text(
        json.dumps(review_sheet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


# =============================================================================
# Milestone 7: `translate` Evaluation (Per-Direction chrF++ & spBLEU flores200)
# =============================================================================

TRANSLATE_DIR_ORDER = ("EN->HI", "HI->EN", "EN->TE", "TE->EN", "HI->TE", "TE->HI")


def _translate_script_purity(text: str, lang: str) -> float:
    alpha = 0
    match = 0
    for ch in text or "":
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
    return 0.0 if alpha == 0 else match / float(alpha)


def _score_translate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    import sacrebleu

    if not rows:
        return {"n": 0}
    hyps = [r["prediction"] for r in rows]
    refs = [[r["reference"] for r in rows]]
    chrf_metric = sacrebleu.metrics.CHRF(word_order=2)
    spbleu_metric = sacrebleu.metrics.BLEU(tokenize="flores200")
    chrf_res = chrf_metric.corpus_score(hyps, refs)
    spbleu_res = spbleu_metric.corpus_score(hyps, refs)
    purity_ok = sum(1 for r in rows if r["target_script_purity"] >= 0.80)
    return {
        "n": len(rows),
        "chrf_pp": round(float(chrf_res.score), 2),
        "spbleu": round(float(spbleu_res.score), 2),
        "target_script_ok_pct": round(100.0 * purity_ok / len(rows), 2),
        "avg_length_ratio": round(sum(r["length_ratio"] for r in rows) / len(rows), 3),
    }


def evaluate_translate(
    test_path: Path,
    out_dir: Path,
    adapter_path: Path | None = None,
    batch_size: int = 32,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    import sacrebleu

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    torch.cuda.reset_peak_memory_stats()
    base_model, tokenizer, meta = load_base_model_and_tokenizer()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, str(adapter_path), adapter_name="translate")
        model.set_adapter("translate")
        mode_name = f"adapter:{adapter_path}"
        run_prefix = "translate_adapter"
    else:
        model = base_model
        mode_name = "zero_shot_base"
        run_prefix = "translate_baseline"

    model.eval()
    eos_token_ids = get_eos_token_ids(model, tokenizer)
    prompts = [
        format_chat_prompt(tokenizer, r["messages"][:-1], enable_thinking=False, add_generation_prompt=True)
        for r in rows
    ]

    # Length-sorted batching for minimal padding waste, restored to original order after generation
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    predictions = [""] * len(prompts)
    total_gen_tokens = 0
    t0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        batch_idxs = order[start : start + batch_size]
        batch_prompts = [prompts[i] for i in batch_idxs]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_token_ids,
            )
        gen_ids = out_ids[:, in_len:]
        for seq in gen_ids:
            seq_list = seq.tolist()
            n_tok = len(seq_list)
            for idx_tok, tok_id in enumerate(seq_list):
                if tok_id in eos_token_ids or tok_id == tokenizer.pad_token_id:
                    n_tok = idx_tok + 1
                    break
            total_gen_tokens += n_tok
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for idx_orig, dec in zip(batch_idxs, decoded):
            predictions[idx_orig] = dec.strip()
        if (start // batch_size + 1) % 20 == 0 or start + batch_size >= len(order):
            print(
                f"[translate] {min(start + batch_size, len(order))}/{len(order)} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    runtime_s = time.perf_counter() - t0
    peak_alloc = _mb(torch.cuda.max_memory_allocated())
    peak_resv = _mb(torch.cuda.max_memory_reserved())

    scored_rows: list[dict[str, Any]] = []
    for row, pred in zip(rows, predictions):
        purity = _translate_script_purity(pred, row["tgt_lang"])
        ref_len = max(1, len(row["reference"].split()))
        len_ratio = len(pred.split()) / float(ref_len)
        scored_rows.append({
            "id": row["id"],
            "pair_id": row["pair_id"],
            "direction": row["direction"],
            "src_lang": row["src_lang"],
            "tgt_lang": row["tgt_lang"],
            "split_origin": row["split_origin"],
            "domain": row["domain"],
            "source": row["source"],
            "source_text": row["source_text"],
            "reference": row["reference"],
            "prediction": pred,
            "target_script_purity": round(purity, 4),
            "length_ratio": round(len_ratio, 3),
        })

    # Per-benchmark x per-direction tables (never only a pooled average!)
    benchmarks = sorted({r["split_origin"] for r in scored_rows})
    metrics_by_benchmark_direction: dict[str, dict[str, Any]] = {}
    for b in benchmarks:
        b_rows = [r for r in scored_rows if r["split_origin"] == b]
        metrics_by_benchmark_direction[b] = {
            d: _score_translate_group([r for r in b_rows if r["direction"] == d])
            for d in TRANSLATE_DIR_ORDER
            if any(r["direction"] == d for r in b_rows)
        }

    metrics_by_direction_all = {
        d: _score_translate_group([r for r in scored_rows if r["direction"] == d])
        for d in TRANSLATE_DIR_ORDER
        if any(r["direction"] == d for r in scored_rows)
    }

    chrf_sig_m = sacrebleu.metrics.CHRF(word_order=2)
    spbleu_sig_m = sacrebleu.metrics.BLEU(tokenize="flores200")
    chrf_sig_m.corpus_score([scored_rows[0]["prediction"]], [[scored_rows[0]["reference"]]])
    spbleu_sig_m.corpus_score([scored_rows[0]["prediction"]], [[scored_rows[0]["reference"]]])

    run_id = f"{run_prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    summary = {
        "run_id": run_id,
        "task": "translate",
        "mode": mode_name,
        "base_model_id": DEFAULT_BASE_MODEL_ID,
        "base_revision": DEFAULT_BASE_REVISION,
        "model_class": meta["model_class"],
        "decoding": {
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "eos_token_ids": eos_token_ids,
        },
        "metric_signatures": {
            "sacrebleu_version": sacrebleu.__version__,
            "chrf_pp": str(chrf_sig_m.get_signature()),
            "spbleu_flores200": str(spbleu_sig_m.get_signature()),
        },
        "test_path": str(test_path),
        "total_examples": len(scored_rows),
        "runtime_s": round(runtime_s, 2),
        "avg_latency_ms_per_example": round((runtime_s / max(1, len(rows))) * 1000.0, 2),
        "total_generated_tokens": total_gen_tokens,
        "throughput_tokens_per_sec": round(total_gen_tokens / max(1e-6, runtime_s), 2),
        "peak_allocated_mb": peak_alloc,
        "peak_reserved_mb": peak_resv,
        "metrics_by_direction_all": metrics_by_direction_all,
        "metrics_by_benchmark_direction": metrics_by_benchmark_direction,
    }

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in scored_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export deterministic 30-item manual review sheet: 5 items per direction x 6 directions
    rng = random.Random(42)
    review_sheet: list[dict[str, Any]] = []
    for d in TRANSLATE_DIR_ORDER:
        pool = [r for r in scored_rows if r["direction"] == d and r["split_origin"] != "heldout_corpus"]
        if not pool:
            pool = [r for r in scored_rows if r["direction"] == d]
        review_sheet.extend(rng.sample(pool, min(5, len(pool))))
    (out_dir / "manual_review_30.json").write_text(
        json.dumps(review_sheet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


# =============================================================================
# Milestone 8: CPU Router & Deterministic Planner Evaluation (`router`)
# =============================================================================

def _read_process_rss_mb() -> float:
    """Read current process Resident Set Size (VmRSS) in MB from Linux /proc/self/status."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def evaluate_router(
    test_path: Path,
    out_dir: Path,
    artifact_path: Path = ROOT / "adapters" / "router" / "classifier.joblib",
    config_path: Path = ROOT / "configs" / "router.yaml",
) -> dict[str, Any]:
    """Evaluate strictly CPU-only `src/router.py` on the frozen held-out test set."""
    import numpy as np
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    from src.router import CPURouter, ROUTER_LABELS

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    gpu_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    rss_before_mb = _read_process_rss_mb()
    t_load0 = time.perf_counter()
    router = CPURouter.from_disk(artifact_path=artifact_path, config_path=config_path)
    load_s = round(time.perf_counter() - t_load0, 3)
    rss_after_load_mb = _read_process_rss_mb()

    # Measure true single-request CPU routing latency across ALL frozen test prompts
    latencies_ms: list[float] = []
    scored_rows: list[dict[str, Any]] = []
    y_true = np.zeros((len(rows), len(ROUTER_LABELS)), dtype=np.int32)
    y_pred = np.zeros((len(rows), len(ROUTER_LABELS)), dtype=np.int32)
    single_true_primary: list[str] = []
    single_pred_primary: list[str] = []

    for i, r in enumerate(rows):
        decision, plan = router.route(r["prompt"])
        latencies_ms.append(decision.routing_latency_ms)
        for j, lbl in enumerate(ROUTER_LABELS):
            if lbl in r["labels"]:
                y_true[i, j] = 1
            if lbl in decision.active_labels:
                y_pred[i, j] = 1
        label_exact = set(decision.active_labels) == set(r["labels"])
        plan_exact = plan.step_tasks == r["expected_plan"]
        if len(r["labels"]) == 1:
            single_true_primary.append(r["labels"][0])
            single_pred_primary.append(decision.primary_label)
        scored_rows.append({
            "id": r["id"],
            "prompt": r["prompt"],
            "lang_slice": r["lang_slice"],
            "category": r["category"],
            "is_multitask": r["is_multitask"],
            "source": r["source"],
            "true_labels": r["labels"],
            "pred_labels": decision.active_labels,
            "true_plan": r["expected_plan"],
            "pred_plan": plan.step_tasks,
            "use_base_fallback": decision.use_base_fallback,
            "fallback_reason": decision.fallback_reason,
            "scores": decision.scores,
            "label_exact_match": label_exact,
            "plan_exact_match": plan_exact,
            "routing_latency_ms": decision.routing_latency_ms,
        })

    gpu_after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    rss_after_eval_mb = _read_process_rss_mb()
    assert gpu_before == 0 and gpu_after == 0, f"CPU router touched GPU VRAM: {gpu_before} -> {gpu_after}"

    # Overall & per-label metrics
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    micro_f1 = round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4)
    per_label: dict[str, Any] = {}
    for j, lbl in enumerate(ROUTER_LABELS):
        p_j, r_j, f1_j, sup_j = precision_recall_fscore_support(
            y_true[:, j], y_pred[:, j], average="binary", zero_division=0
        )
        per_label[lbl] = {
            "support": int(y_true[:, j].sum()),
            "threshold": router.thresholds[lbl],
            "precision": round(float(p_j), 4),
            "recall": round(float(r_j), 4),
            "f1": round(float(f1_j), 4),
        }

    # Confusion matrix on single-label prompts (primary label)
    cm = confusion_matrix(single_true_primary, single_pred_primary, labels=list(ROUTER_LABELS))
    cm_dict = {
        true_lbl: {pred_lbl: int(cm[r_idx, c_idx]) for c_idx, pred_lbl in enumerate(ROUTER_LABELS)}
        for r_idx, true_lbl in enumerate(ROUTER_LABELS)
    }

    def _slice_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        n = len(subset)
        idxs = [i for i, r in enumerate(scored_rows) if r["id"] in {s["id"] for s in subset}]
        s_f1 = round(float(f1_score(y_true[idxs], y_pred[idxs], average="macro", zero_division=0)), 4)
        return {
            "n": n,
            "label_exact_match_pct": round(100.0 * sum(1 for r in subset if r["label_exact_match"]) / n, 2),
            "plan_exact_match_pct": round(100.0 * sum(1 for r in subset if r["plan_exact_match"]) / n, 2),
            "macro_f1": s_f1,
        }

    mt_rows = [r for r in scored_rows if r["is_multitask"]]
    gc_rows = [r for r in scored_rows if r["true_labels"] == ["general_chat"]]
    fb_tp = sum(1 for r in gc_rows if r["use_base_fallback"])
    fb_fp = sum(1 for r in scored_rows if r["true_labels"] != ["general_chat"] and r["use_base_fallback"])

    lat_sorted = sorted(latencies_ms)
    p50_ms = round(lat_sorted[len(lat_sorted) // 2], 2)
    p95_ms = round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 2)
    mean_ms = round(sum(lat_sorted) / max(1, len(lat_sorted)), 2)

    run_id = f"router_eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    summary = {
        "run_id": run_id,
        "task": "router",
        "device": "cpu",
        "classifier_type": router.classifier_type,
        "artifact_path": str(artifact_path),
        "config_path": str(config_path),
        "test_path": str(test_path),
        "n_test": len(scored_rows),
        "thresholds": router.thresholds,
        "general_chat_margin": router.general_chat_margin,
        "gpu_vram_allocated_bytes_before": gpu_before,
        "gpu_vram_allocated_bytes_after": gpu_after,
        "cpu_load_s": load_s,
        "cpu_rss_before_mb": rss_before_mb,
        "cpu_rss_after_load_mb": rss_after_load_mb,
        "cpu_rss_delta_load_mb": round(rss_after_load_mb - rss_before_mb, 2),
        "cpu_rss_after_eval_mb": rss_after_eval_mb,
        "cpu_latency_ms": {"p50": p50_ms, "p95": p95_ms, "mean": mean_ms},
        "overall": {
            "label_exact_match_pct": round(100.0 * sum(1 for r in scored_rows if r["label_exact_match"]) / len(scored_rows), 2),
            "plan_exact_match_pct": round(100.0 * sum(1 for r in scored_rows if r["plan_exact_match"]) / len(scored_rows), 2),
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
        },
        "per_label": per_label,
        "single_label_confusion_matrix": cm_dict,
        "multitask_overall": _slice_stats(mt_rows),
        "multitask_by_step_count": {
            f"{k}_steps": _slice_stats([r for r in mt_rows if len(r["true_plan"]) == k])
            for k in (2, 3, 4)
        },
        "slices": {
            "english": _slice_stats([r for r in scored_rows if r["lang_slice"] == "english"]),
            "hinglish": _slice_stats([r for r in scored_rows if r["lang_slice"] == "hinglish"]),
            "telugu_script": _slice_stats([r for r in scored_rows if r["lang_slice"] == "telugu_script"]),
            "devanagari_hindi": _slice_stats([r for r in scored_rows if r["lang_slice"] == "devanagari_hindi"]),
            "ambiguous": _slice_stats([r for r in scored_rows if r["category"] == "ambiguous"]),
            "general_chat_fallback": {
                "n": len(gc_rows),
                "fallback_recall_pct": round(100.0 * fb_tp / max(1, len(gc_rows)), 2),
                "false_fallback_on_tasks_count": fb_fp,
                "false_fallback_on_tasks_pct": round(100.0 * fb_fp / max(1, len(scored_rows) - len(gc_rows)), 2),
            },
        },
        "error_examples_sample_15": [
            {
                "id": r["id"],
                "lang_slice": r["lang_slice"],
                "category": r["category"],
                "prompt": r["prompt"],
                "true_plan": r["true_plan"],
                "pred_plan": r["pred_plan"],
                "scores": r["scores"],
            }
            for r in scored_rows
            if not r["plan_exact_match"]
        ][:15],
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in scored_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Integrated LoRA models.")
    parser.add_argument("--task", required=True, choices=["fncall", "summarize", "rewrite", "translate", "router"])
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args()

    if args.task == "fncall":
        res = evaluate_fncall(
            test_path=args.test_path or (ROOT / "data" / "train" / "fncall" / "test.jsonl"),
            out_dir=args.out_dir or (ROOT / "runs" / "fncall_baseline"),
            adapter_path=args.adapter_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens or 192,
        )
    elif args.task == "summarize":
        res = evaluate_summarize(
            test_path=args.test_path or (ROOT / "data" / "train" / "summarize" / "test.jsonl"),
            out_dir=args.out_dir or (ROOT / "runs" / "summarize_baseline"),
            adapter_path=args.adapter_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens or 160,
        )
    elif args.task == "rewrite":
        res = evaluate_rewrite(
            test_path=args.test_path or (ROOT / "data" / "train" / "rewrite" / "test.jsonl"),
            out_dir=args.out_dir or (ROOT / "runs" / "rewrite_baseline"),
            adapter_path=args.adapter_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens or 128,
        )
    elif args.task == "translate":
        res = evaluate_translate(
            test_path=args.test_path or (ROOT / "data" / "train" / "translate" / "test_eval_suite.jsonl"),
            out_dir=args.out_dir or (ROOT / "runs" / "translate_baseline"),
            adapter_path=args.adapter_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens or 128,
        )
    else:
        res = evaluate_router(
            test_path=args.test_path or (ROOT / "data" / "router" / "test.jsonl"),
            out_dir=args.out_dir or (ROOT / "runs" / "router"),
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
