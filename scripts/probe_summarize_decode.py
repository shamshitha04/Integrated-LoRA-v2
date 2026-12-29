#!/usr/bin/env python3
"""Probe decode-time loop mitigations for `summarize` on loop-prone rows (local RTX 5060).

Compares greedy vs. repetition_penalty / no_repeat_ngram_size variants on (a) all AMI rows and
(b) MeetingBank rows whose greedy output looped or hit the token cap, for one adapter checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_summarize_val import DOMAIN_MAX_NEW_TOKENS, _prepare_prompt
from src.orchestrator import has_5gram_loop as _has_5gram_loop
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR

VARIANTS = {
    "greedy": {},
    "rp1.08": {"rp": 1.08},
    "rp1.15": {"rp": 1.15},
    "rp1.25": {"rp": 1.25},
    "nr4": {"no_repeat_ngram_size": 4},
    "nr6": {"no_repeat_ngram_size": 6},
    "rp1.15+nr6": {"rp": 1.15, "no_repeat_ngram_size": 6},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--val-path", default="data/v2/summarize/val_v21.jsonl")
    ap.add_argument("--preds", required=True, help="greedy *_predictions.jsonl for this adapter")
    ap.add_argument("--max-input-tokens", type=int, default=1728)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = {r["id"]: r for r in map(json.loads, open(args.val_path, encoding="utf-8")) if True}
    greedy = [json.loads(l) for l in open(args.preds, encoding="utf-8")]
    # Loop-prone subset: every AMI row + MeetingBank rows that looped or hit the cap greedily.
    subset = [
        g for g in greedy if g["domain"] == "ami" or (g["domain"] == "meetingbank" and (g["has_dup5_loop"] or g["hit_token_cap"]))
    ]
    print(f"probing {len(subset)} rows ({sum(g['domain']=='ami' for g in subset)} ami)", flush=True)

    tok = AutoTokenizer.from_pretrained(
        DEFAULT_BASE_MODEL_ID, revision=DEFAULT_BASE_REVISION, cache_dir=DEFAULT_CACHE_DIR, local_files_only=True
    )
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        DEFAULT_BASE_MODEL_ID,
        revision=DEFAULT_BASE_REVISION,
        cache_dir=DEFAULT_CACHE_DIR,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")]
    eos = list(dict.fromkeys(t for t in eos if isinstance(t, int) and t >= 0))
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    report: dict[str, dict] = {}
    for name, kw in VARIANTS.items():
        agg: dict[str, list] = {"ami": [], "meetingbank": []}
        for g in subset:
            row = rows[g["id"]]
            prompt = _prepare_prompt(row, tok, args.max_input_tokens)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            max_new = DOMAIN_MAX_NEW_TOKENS[g["domain"]]
            kw2 = dict(kw)
            rp = kw2.pop("rp", None)
            if rp is not None:
                # Penalize only generated tokens so copying source words is not discouraged.
                kw2["logits_processor"] = [
                    RepetitionPenaltyLogitsProcessor(rp, prompt_ignore_length=int(enc["input_ids"].shape[1]))
                ]
            with torch.inference_mode():
                out = model.generate(
                    **enc, max_new_tokens=max_new, do_sample=False, eos_token_id=eos, pad_token_id=tok.pad_token_id, **kw2
                )
            gen = out[0, enc["input_ids"].shape[1] :]
            text = tok.decode(gen, skip_special_tokens=True).strip()
            capped = int(gen.shape[0]) >= max_new and int(gen[-1]) not in eos
            rl = scorer.score(row["reference"], text)["rougeL"].fmeasure * 100.0
            agg[g["domain"]].append(
                {
                    "rl": rl,
                    "loop": _has_5gram_loop(text),
                    "cap": capped,
                    "ratio": len(text.split()) / max(1, len(row["reference"].split())),
                }
            )
        report[name] = {}
        for dom, items in agg.items():
            n = len(items)
            if not n:
                continue
            report[name][dom] = {
                "n": n,
                "rougeL": round(sum(i["rl"] for i in items) / n, 2),
                "loop_pct": round(100 * sum(i["loop"] for i in items) / n, 1),
                "cap_pct": round(100 * sum(i["cap"] for i in items) / n, 1),
                "ratio": round(sum(i["ratio"] for i in items) / n, 3),
            }
        print(name, json.dumps(report[name]), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
