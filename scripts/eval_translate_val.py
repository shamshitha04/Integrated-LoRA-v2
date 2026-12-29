#!/usr/bin/env python3
"""Fast local RTX 5060 validation sweep & pivot-mode evaluator for `translate` adapters.

Evaluates base model or one or more LoRA checkpoints on `val_v21.jsonl` (or any frozen test
benchmark) reporting per-direction and macro metrics:
  - chrF++ (`word_order=2`), worst-direction chrF++, spBLEU (`flores200`), BLEU-13a
  - script purity mean & script_ok% (>=0.80)
  - normalized digit fidelity (applicable only when source contains digits)
  - source copy rate (%)
  - 5-gram repetition loop rate (%)
  - empty prediction rate (%) and average length ratio

Also supports `--pivot-hi-te` mode (2-hop `HI->EN->TE` and `TE->EN->HI`) for direct vs.
pivot comparison on `HI<->TE`.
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

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.prep_translate import (
    TRANSLATE_SYSTEM_PROMPT,
    format_translate_user_prompt,
    script_purity,
)
from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR

_DIGIT_TRANSLATION = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")


def _norm_digits(text: str) -> Counter[str]:
    return Counter(_NUMBER_TOKEN_RE.findall(_THOUSANDS_COMMA_RE.sub("", (text or "").translate(_DIGIT_TRANSLATION))))


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def _has_5gram_loop(text: str) -> bool:
    toks = _norm_ws(text).split()
    if len(toks) < 10:
        return False
    counts = Counter(tuple(toks[i : i + 5]) for i in range(len(toks) - 4))
    return max(counts.values(), default=0) >= 3


def _is_source_copy(src: str, pred: str) -> bool:
    s, p = _norm_ws(src), _norm_ws(pred)
    if not s or not p:
        return False
    if s == p:
        return True
    st, pt = set(s.split()), set(p.split())
    return len(st & pt) / max(1, len(st | pt)) >= 0.85


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    batch_size: int,
    max_new_tokens: int,
    eos_token_ids: list[int],
) -> list[str]:
    preds: list[str] = [""] * len(prompts)
    # Sort by prompt length descending for minimal left-padding overhead
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        batch_prompts = [prompts[i] for i in idxs]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
            model.device
        )
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_token_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[:, in_len:]
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for idx, text in zip(idxs, decoded, strict=True):
            preds[idx] = text.strip()
    return preds


def _build_chat_prompts(rows: list[dict[str, Any]], tokenizer: Any) -> list[str]:
    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": TRANSLATE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_translate_user_prompt(r["src_lang"], r["tgt_lang"], r["source_text"]),
            },
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
    return prompts


def score_predictions(rows: list[dict[str, Any]], preds: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chrf_m = sacrebleu.metrics.CHRF(word_order=2)
    spbleu_m = sacrebleu.metrics.BLEU(tokenize="flores200")
    bleu13a_m = sacrebleu.metrics.BLEU(tokenize="13a")

    scored: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds, strict=True):
        src = row["source_text"]
        ref = row["reference"]
        tgt = row["tgt_lang"]
        src_digits = _norm_digits(src)
        pred_digits = _norm_digits(pred)
        has_digits = bool(src_digits)
        digit_ok = (src_digits == pred_digits) if has_digits else None
        purity = script_purity(pred, tgt)
        scored.append(
            {
                "id": row.get("id"),
                "direction": row["direction"],
                "src_lang": row["src_lang"],
                "tgt_lang": tgt,
                "corpus": row.get("corpus") or row.get("domain"),
                "source_text": src,
                "reference": ref,
                "prediction": pred,
                "script_purity": round(purity, 4),
                "has_digits": has_digits,
                "digit_ok": digit_ok,
                "is_copy": _is_source_copy(src, pred),
                "has_dup5_loop": _has_5gram_loop(pred),
                "empty": not pred.strip(),
                "length_ratio": len(pred.split()) / float(max(1, len(ref.split()))),
            }
        )

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {"n": 0}
        hyps = [g["prediction"] for g in group]
        refs = [[g["reference"] for g in group]]
        digit_rows = [g for g in group if g["has_digits"]]
        return {
            "n": len(group),
            "chrf_pp": round(float(chrf_m.corpus_score(hyps, refs).score), 2),
            "spbleu_flores200": round(float(spbleu_m.corpus_score(hyps, refs).score), 2),
            "bleu_13a": round(float(bleu13a_m.corpus_score(hyps, refs).score), 2),
            "script_purity_mean": round(sum(g["script_purity"] for g in group) / len(group), 4),
            "script_ok_pct": round(100.0 * sum(1 for g in group if g["script_purity"] >= 0.80) / len(group), 2),
            "digit_n": len(digit_rows),
            "digit_fidelity_pct": round(
                100.0 * sum(1 for g in digit_rows if g["digit_ok"]) / len(digit_rows), 2
            )
            if digit_rows
            else None,
            "copy_rate_pct": round(100.0 * sum(1 for g in group if g["is_copy"]) / len(group), 2),
            "dup5_loop_pct": round(100.0 * sum(1 for g in group if g["has_dup5_loop"]) / len(group), 2),
            "empty_pct": round(100.0 * sum(1 for g in group if g["empty"]) / len(group), 2),
            "avg_length_ratio": round(sum(g["length_ratio"] for g in group) / len(group), 3),
        }

    by_direction: dict[str, dict[str, Any]] = {}
    for d in sorted({s["direction"] for s in scored}):
        by_direction[d] = summarize([s for s in scored if s["direction"] == d])

    chrf_vals = [m["chrf_pp"] for m in by_direction.values()]
    worst_dir = min(by_direction.items(), key=lambda kv: kv[1]["chrf_pp"]) if by_direction else ("none", {"chrf_pp": 0.0})
    digit_groups = [m["digit_fidelity_pct"] for m in by_direction.values() if m["digit_fidelity_pct"] is not None]

    metrics = {
        "n": len(scored),
        "macro": {
            "chrf_pp": round(sum(chrf_vals) / max(1, len(chrf_vals)), 2),
            "worst_direction": worst_dir[0],
            "worst_direction_chrf_pp": worst_dir[1]["chrf_pp"],
            "spbleu_flores200": round(
                sum(m["spbleu_flores200"] for m in by_direction.values()) / max(1, len(by_direction)), 2
            ),
            "bleu_13a": round(sum(m["bleu_13a"] for m in by_direction.values()) / max(1, len(by_direction)), 2),
            "script_purity_mean": round(
                sum(m["script_purity_mean"] for m in by_direction.values()) / max(1, len(by_direction)), 4
            ),
            "script_ok_pct": round(
                sum(m["script_ok_pct"] for m in by_direction.values()) / max(1, len(by_direction)), 2
            ),
            "digit_fidelity_pct": round(sum(digit_groups) / len(digit_groups), 2) if digit_groups else None,
            "copy_rate_pct": round(
                sum(m["copy_rate_pct"] for m in by_direction.values()) / max(1, len(by_direction)), 2
            ),
            "dup5_loop_pct": round(
                sum(m["dup5_loop_pct"] for m in by_direction.values()) / max(1, len(by_direction)), 2
            ),
        },
        "by_direction": by_direction,
    }
    return scored, metrics


def _stratified_subset(rows: list[dict[str, Any]], max_per_direction: int | None) -> list[dict[str, Any]]:
    """Take up to `max_per_direction` rows per direction, proportionally stratified by corpus/domain."""
    if max_per_direction is None:
        return rows
    by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dir[r["direction"]].append(r)

    out: list[dict[str, Any]] = []
    for d in sorted(by_dir):
        dir_rows = by_dir[d]
        if len(dir_rows) <= max_per_direction:
            out.extend(dir_rows)
            continue
        by_corpus: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in dir_rows:
            corpus = str(r.get("corpus") or r.get("domain") or "default")
            by_corpus[corpus].append(r)

        total = len(dir_rows)
        exact = {c: (len(c_rows) * max_per_direction) / total for c, c_rows in by_corpus.items()}
        alloc = {c: min(len(by_corpus[c]), int(v)) for c, v in exact.items()}
        rem = max_per_direction - sum(alloc.values())
        order = sorted(
            by_corpus,
            key=lambda c: (-(exact[c] - alloc[c]), -len(by_corpus[c]), c),
        )
        for c in order:
            if rem <= 0:
                break
            if alloc[c] < len(by_corpus[c]):
                alloc[c] += 1
                rem -= 1

        for c in sorted(by_corpus):
            c_rows = by_corpus[c]
            k = alloc[c]
            if k <= 0:
                continue
            if k >= len(c_rows):
                out.extend(c_rows)
            else:
                # Deterministic evenly spaced slice across the corpus bucket
                step = len(c_rows) / float(k)
                out.extend(c_rows[int(i * step)] for i in range(k))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate translate checkpoints on val_v21 or test benchmarks.")
    parser.add_argument("--data-path", default="data/v2/translate/val_v21.jsonl")
    parser.add_argument("--adapters", nargs="*", default=[], help="Adapter dirs to evaluate (use 'base' for base model)")
    parser.add_argument("--model-id", default=DEFAULT_BASE_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-per-direction", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--pivot-hi-te", action="store_true", help="Evaluate HI->TE and TE->HI via 2-hop EN pivot")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data_path)
    all_rows = [json.loads(l) for l in data_path.open(encoding="utf-8") if l.strip()]
    if args.pivot_hi_te:
        all_rows = [r for r in all_rows if r["direction"] in ("HI->TE", "TE->HI")]
    rows = _stratified_subset(all_rows, args.max_per_direction)
    print(f"Loaded {len(rows)} evaluation rows from {data_path}", flush=True)

    revision = args.revision or (DEFAULT_BASE_REVISION if args.model_id == DEFAULT_BASE_MODEL_ID else "main")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, revision=revision, cache_dir=DEFAULT_CACHE_DIR, local_files_only=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=revision,
        cache_dir=DEFAULT_CACHE_DIR,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    base_model.eval()
    eos_ids = [tid for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")) if isinstance(tid, int) and tid >= 0]
    eos_ids = list(dict.fromkeys(eos_ids))

    targets = args.adapters or ["base"]
    summary: dict[str, Any] = {}
    peft_model: PeftModel | None = None

    for target in targets:
        t0 = time.time()
        if target == "base":
            label = "base"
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
            if args.pivot_hi_te:
                hop1_rows = [
                    {**r, "tgt_lang": "EN", "direction": f"{r['src_lang']}->EN"} for r in rows
                ]
                hop1_preds = _generate_batch(
                    active_model,
                    tokenizer,
                    _build_chat_prompts(hop1_rows, tokenizer),
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_ids=eos_ids,
                )
                hop2_rows = [
                    {**r, "src_lang": "EN", "source_text": mid, "direction": f"EN->{r['tgt_lang']}"}
                    for r, mid in zip(rows, hop1_preds, strict=True)
                ]
                preds = _generate_batch(
                    active_model,
                    tokenizer,
                    _build_chat_prompts(hop2_rows, tokenizer),
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_ids=eos_ids,
                )
            else:
                prompts = _build_chat_prompts(rows, tokenizer)
                preds = _generate_batch(
                    active_model,
                    tokenizer,
                    prompts,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_ids=eos_ids,
                )
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

        scored, metrics = score_predictions(rows, preds)
        elapsed = round(time.time() - t0, 2)
        metrics["elapsed_s"] = elapsed
        metrics["adapter"] = target
        metrics["pivot_hi_te"] = args.pivot_hi_te
        summary[label] = metrics

        (out_dir / f"{label}_metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (out_dir / f"{label}_predictions.jsonl").open("w", encoding="utf-8") as fh:
            for s in scored:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")

        m = metrics["macro"]
        print(
            f"[{label}] {elapsed:.1f}s | macro chrF++={m['chrf_pp']:.2f} "
            f"(worst {m['worst_direction']}={m['worst_direction_chrf_pp']:.2f}) | "
            f"spBLEU={m['spbleu_flores200']:.2f} | script={m['script_purity_mean']:.4f} "
            f"({m['script_ok_pct']:.1f}%) | digit={m['digit_fidelity_pct']}% | "
            f"copy={m['copy_rate_pct']:.2f}% | dup5={m['dup5_loop_pct']:.2f}%",
            flush=True,
        )
        for d, dm in metrics["by_direction"].items():
            print(
                f"   {d}: chrF++={dm['chrf_pp']:5.2f} spBLEU={dm['spbleu_flores200']:5.2f} "
                f"script={dm['script_purity_mean']:.4f} digit={dm['digit_fidelity_pct']} "
                f"copy={dm['copy_rate_pct']:.1f}% dup5={dm['dup5_loop_pct']:.1f}%",
                flush=True,
            )

    (out_dir / "sweep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved sweep summary to {out_dir / 'sweep_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
