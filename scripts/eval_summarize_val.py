#!/usr/bin/env python3
"""Fast local RTX 5060 multi-domain evaluator for `summarize` checkpoints & baselines.

Evaluates base model (`0.8B` or `2B`) or one/more LoRA adapters on `val_v21.jsonl` or any
test split (`test_dialogsum.jsonl`, `test_meetingbank.jsonl`, `test_ami_v21.jsonl`).

Uses the exact same source-aware head+tail `_fit_summary` truncation as training so long
MeetingBank and AMI transcripts preserve both opening context and closing decisions.

Reports per-domain and macro:
  - ROUGE-1 / ROUGE-2 / ROUGE-L F1 (`rouge_score`, `use_stemmer=True`)
  - avg_length_ratio (`pred_words / ref_words`)
  - 5-gram repetition loop rate (`dup5_loop_pct`)
  - preamble rate (`preamble_pct`)
  - tag-leak rate (`tag_leak_pct`), empty rate (`empty_pct`), token-cap truncation rate (`cap_trunc_pct`)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_trl
from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR
from src.orchestrator import has_5gram_loop

_PREAMBLE_RE = re.compile(
    r"^\s*(?:here(?:'s| is)\s+(?:a|the)\s+(?:concise\s+)?summary|summary\s*[:\-]|in\s+summary\s*[:,\-]|the\s+following\s+is\s+a\s+summary)",
    re.IGNORECASE,
)

DOMAIN_MAX_NEW_TOKENS: dict[str, int] = {
    "dialogsum": 96,
    "meetingbank": 288,
    "ami": 320,
}


def _stratified_by_domain(rows: list[dict[str, Any]], max_per_domain: int | None) -> list[dict[str, Any]]:
    if max_per_domain is None:
        return rows
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dom[str(r.get("domain") or "default")].append(r)
    out: list[dict[str, Any]] = []
    for dom in sorted(by_dom):
        d_rows = by_dom[dom]
        if len(d_rows) <= max_per_domain:
            out.extend(d_rows)
        else:
            step = len(d_rows) / float(max_per_domain)
            out.extend(d_rows[int(i * step)] for i in range(max_per_domain))
    return out


def _prepare_prompt(row: dict[str, Any], tokenizer: Any, max_input_tokens: int) -> str:
    msgs = [m for m in row["messages"] if m["role"] != "assistant"]
    prompt_text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    rendered = {"prompt": prompt_text, "completion": ""}
    train_trl._fit_summary(row, rendered, tokenizer, max_input_tokens)
    return rendered["prompt"]


def _generate_domain_batches(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    prompts: list[str],
    *,
    batch_size: int,
    eos_token_ids: list[int],
    max_input_tokens: int,
    retry_penalty: float | None = None,
) -> tuple[list[str], list[bool]]:
    preds: list[str] = [""] * len(rows)
    cap_trunc: list[bool] = [False] * len(rows)

    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_dom[str(r.get("domain") or "dialogsum")].append(i)

    eos_set = set(eos_token_ids)
    for dom, indices in by_dom.items():
        max_new = DOMAIN_MAX_NEW_TOKENS.get(dom, 256)
        # Smaller batch size for long meeting contexts to stay comfortably under 8 GB VRAM
        eff_bs = batch_size if dom == "dialogsum" else max(1, min(batch_size, 4))
        order = sorted(indices, key=lambda i: len(prompts[i]), reverse=True)
        for start in range(0, len(order), eff_bs):
            idxs = order[start : start + eff_bs]
            batch_prompts = [prompts[i] for i in idxs]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
            ).to(model.device)
            in_len = int(enc["input_ids"].shape[1])
            gen_options = {
                "max_new_tokens": max_new,
                "do_sample": False,
                "eos_token_id": eos_token_ids,
                "pad_token_id": tokenizer.pad_token_id,
            }

            def decode(generated: Any) -> list[tuple[str, bool]]:
                gen_ids = generated[:, in_len:].tolist()
                texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                return [
                    (text.strip(), len(ids) >= max_new and eos_set.isdisjoint(ids))
                    for text, ids in zip(texts, gen_ids, strict=True)
                ]

            with torch.inference_mode():
                results = decode(model.generate(**enc, **gen_options))
                if retry_penalty is not None:
                    retry_indices = [
                        i for i, (text, hit_cap) in enumerate(results) if hit_cap or has_5gram_loop(text)
                    ]
                    if retry_indices:
                        retry_batch = {k: v[retry_indices] for k, v in enc.items()}
                        processor = RepetitionPenaltyLogitsProcessor(
                            retry_penalty, prompt_ignore_length=in_len
                        )
                        retried = decode(
                            model.generate(**retry_batch, **gen_options, logits_processor=[processor])
                        )
                        for i, replacement in zip(retry_indices, retried, strict=True):
                            if replacement[0] and not has_5gram_loop(replacement[0]):
                                results[i] = replacement
            for row_i, (prediction, hit_cap) in zip(idxs, results, strict=True):
                preds[row_i] = prediction
                cap_trunc[row_i] = hit_cap
    return preds, cap_trunc


def score_predictions(
    rows: list[dict[str, Any]], preds: list[str], cap_trunc: list[bool]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scored: list[dict[str, Any]] = []
    for row, pred, hit_cap in zip(rows, preds, cap_trunc, strict=True):
        ref = row["reference"]
        rs = scorer.score(ref, pred)
        ref_w = max(1, len(ref.split()))
        pred_w = len(pred.split())
        scored.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain", "default"),
                "reference": ref,
                "prediction": pred,
                "rouge1": round(rs["rouge1"].fmeasure * 100.0, 2),
                "rouge2": round(rs["rouge2"].fmeasure * 100.0, 2),
                "rougeL": round(rs["rougeL"].fmeasure * 100.0, 2),
                "length_ratio": pred_w / float(ref_w),
                "has_dup5_loop": has_5gram_loop(pred),
                "has_preamble": bool(_PREAMBLE_RE.match(pred)),
                "has_tag_leak": ("<document_data>" in pred or "</document_data>" in pred),
                "empty": not pred.strip(),
                "hit_token_cap": hit_cap,
            }
        )

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "rouge1_f1": round(sum(g["rouge1"] for g in group) / n, 2),
            "rouge2_f1": round(sum(g["rouge2"] for g in group) / n, 2),
            "rougeL_f1": round(sum(g["rougeL"] for g in group) / n, 2),
            "avg_length_ratio": round(sum(g["length_ratio"] for g in group) / n, 3),
            "dup5_loop_pct": round(100.0 * sum(1 for g in group if g["has_dup5_loop"]) / n, 2),
            "preamble_pct": round(100.0 * sum(1 for g in group if g["has_preamble"]) / n, 2),
            "tag_leak_pct": round(100.0 * sum(1 for g in group if g["has_tag_leak"]) / n, 2),
            "empty_pct": round(100.0 * sum(1 for g in group if g["empty"]) / n, 2),
            "cap_trunc_pct": round(100.0 * sum(1 for g in group if g["hit_token_cap"]) / n, 2),
        }

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({s["domain"] for s in scored}):
        by_domain[dom] = summarize([s for s in scored if s["domain"] == dom])

    nd = max(1, len(by_domain))
    macro = {
        "rouge1_f1": round(sum(m["rouge1_f1"] for m in by_domain.values()) / nd, 2),
        "rouge2_f1": round(sum(m["rouge2_f1"] for m in by_domain.values()) / nd, 2),
        "rougeL_f1": round(sum(m["rougeL_f1"] for m in by_domain.values()) / nd, 2),
        "avg_length_ratio": round(sum(m["avg_length_ratio"] for m in by_domain.values()) / nd, 3),
        "dup5_loop_pct": round(sum(m["dup5_loop_pct"] for m in by_domain.values()) / nd, 2),
        "preamble_pct": round(sum(m["preamble_pct"] for m in by_domain.values()) / nd, 2),
        "empty_pct": round(sum(m["empty_pct"] for m in by_domain.values()) / nd, 2),
        "cap_trunc_pct": round(sum(m["cap_trunc_pct"] for m in by_domain.values()) / nd, 2),
    }
    return scored, {"n": len(scored), "macro": macro, "by_domain": by_domain}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate summarize checkpoints/baselines locally.")
    parser.add_argument("--data-path", default="data/v2/summarize/val_v21.jsonl")
    parser.add_argument("--adapters", nargs="*", default=[], help="Adapter dirs or 'base'")
    parser.add_argument("--model-id", default=DEFAULT_BASE_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-per-domain", type=int, default=None)
    parser.add_argument("--domain", choices=sorted(DOMAIN_MAX_NEW_TOKENS))
    parser.add_argument("--retry-penalty", type=float)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-input-tokens", type=int, default=1728)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.max_per_domain is not None and args.max_per_domain < 1:
        parser.error("--max-per-domain must be positive")
    if args.retry_penalty is not None and not 1 < args.retry_penalty < float("inf"):
        parser.error("--retry-penalty must be finite and greater than 1")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data_path)
    all_rows = [json.loads(l) for l in data_path.open(encoding="utf-8") if l.strip()]
    if args.domain is not None:
        all_rows = [row for row in all_rows if row.get("domain") == args.domain]
    rows = _stratified_by_domain(all_rows, args.max_per_domain)
    if not rows:
        parser.error("no rows match the requested evaluation")
    dom_counts = dict(sorted(Counter(r.get("domain") for r in rows).items()))
    print(f"Loaded {len(rows)} rows from {data_path}: {dom_counts}", flush=True)

    revision = args.revision or (DEFAULT_BASE_REVISION if args.model_id == DEFAULT_BASE_MODEL_ID else "main")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, revision=revision, cache_dir=DEFAULT_CACHE_DIR, local_files_only=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    t_prep = time.time()
    prompts = [_prepare_prompt(r, tokenizer, args.max_input_tokens) for r in rows]
    print(f"Prepared {len(prompts)} source-aware prompts (max_input_tokens={args.max_input_tokens}) in {time.time()-t_prep:.1f}s", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=revision,
        cache_dir=DEFAULT_CACHE_DIR,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    base_model.eval()
    eos_ids = [
        tid
        for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        if isinstance(tid, int) and tid >= 0
    ]
    eos_ids = list(dict.fromkeys(eos_ids))

    targets = args.adapters or ["base"]
    summary: dict[str, Any] = {}
    peft_model: PeftModel | None = None

    for target in targets:
        t0 = time.time()
        if target == "base":
            label = "base" if args.model_id == DEFAULT_BASE_MODEL_ID else "base_2b"
            if peft_model is not None:
                active_model = peft_model
                ctx = peft_model.disable_adapter()
            else:
                active_model = base_model
                ctx = None
        else:
            p = Path(target).expanduser().resolve()
            label = p.name if p.name.startswith("checkpoint-") else f"{p.parent.name}_{p.name}"
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base_model, str(p), adapter_name=label)
            else:
                peft_model.load_adapter(str(p), adapter_name=label)
            peft_model.set_adapter(label)
            peft_model.eval()
            active_model = peft_model
            ctx = None

        print(f"\n=== Evaluating {label} ({target}) ===", flush=True)
        if ctx is not None:
            ctx.__enter__()
        try:
            preds, cap_trunc = _generate_domain_batches(
                active_model,
                tokenizer,
                rows,
                prompts,
                batch_size=args.batch_size,
                eos_token_ids=eos_ids,
                max_input_tokens=args.max_input_tokens,
                retry_penalty=args.retry_penalty,
            )
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

        scored, metrics = score_predictions(rows, preds, cap_trunc)
        elapsed = round(time.time() - t0, 2)
        metrics["elapsed_s"] = elapsed
        metrics["adapter"] = target
        metrics["model_id"] = args.model_id
        metrics["retry_penalty"] = args.retry_penalty
        summary[label] = metrics

        (out_dir / f"{label}_metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (out_dir / f"{label}_predictions.jsonl").open("w", encoding="utf-8") as fh:
            for s in scored:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")

        m = metrics["macro"]
        print(
            f"[{label}] {elapsed:.1f}s | macro R1={m['rouge1_f1']:.2f} R2={m['rouge2_f1']:.2f} RL={m['rougeL_f1']:.2f} | "
            f"len_ratio={m['avg_length_ratio']:.3f} | dup5={m['dup5_loop_pct']:.1f}% | pre={m['preamble_pct']:.1f}% | cap={m['cap_trunc_pct']:.1f}%",
            flush=True,
        )
        for dom, dm in metrics["by_domain"].items():
            print(
                f"   {dom:11s} (n={dm['n']:3d}): R1={dm['rouge1_f1']:5.2f} R2={dm['rouge2_f1']:5.2f} RL={dm['rougeL_f1']:5.2f} | "
                f"ratio={dm['avg_length_ratio']:.3f} dup5={dm['dup5_loop_pct']:.1f}% pre={dm['preamble_pct']:.1f}% cap={dm['cap_trunc_pct']:.1f}%",
                flush=True,
            )

    (out_dir / "sweep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved sweep summary to {out_dir / 'sweep_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
