#!/usr/bin/env python3
"""Build curated, length-bucketed GRPO RLVR prompt dataset for `rewrite` v2.2 polish.

Strictly draws ONLY from `data/v2/rewrite/train_v21.jsonl` (already 8-gram decontaminated
against all 4 frozen test splits and val_v21.jsonl) and arranges rows in pure 4-prompt blocks:
  - 75% short blocks (45% multi-edit simplification, 15% GEC, 15% ParaDetox) -> max_new_tokens=112
  - 25% long blocks (Cochrane, prompt <= 1150 tokens) -> max_new_tokens=384

Writes:
  data/v2/rewrite/grpo_train.jsonl
  configs/splits/rewrite_grpo_v22_manifest.json
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "v2" / "rewrite"
IN_TRAIN = DATA_DIR / "train_v21.jsonl"
OUT_GRPO = DATA_DIR / "grpo_train.jsonl"
MANIFEST_PATH = ROOT / "configs" / "splits" / "rewrite_grpo_v22_manifest.json"

BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
CACHE_DIR = str(ROOT / ".hf_cache")
SEED = 42
BLOCK_SIZE = 4  # prompts per generation batch (4 prompts x 8 rollouts = 32 seqs/step)
TOTAL_BLOCKS = 400  # 1,600 prompts (enough for 400 optimizer steps at 1 epoch)

_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", (text or "")).strip().lower()


def _jacc(a: str, b: str) -> float:
    sa, sb = set(_norm(a).split()), set(_norm(b).split())
    return len(sa & sb) / max(1, len(sa | sb))


def _sent_count(text: str) -> int:
    return max(1, len([p for p in _SENT_RE.split(text.strip()) if p.strip()]))


def _to_grpo_row(row: dict[str, Any], task_group: str, refs: list[str] | None = None) -> dict[str, Any]:
    msgs = row["messages"]
    prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
    ref_list = refs if refs else (row.get("references") or [row["reference"]])
    return {
        "id": row["id"],
        "domain": row["domain"],
        "task_group": task_group,  # simplify | cochrane | gec | paradetox
        "prompt": prompt_msgs,
        "source_text": row["source_text"],
        "references": ref_list,
    }


def main() -> None:
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, revision=BASE_REVISION, cache_dir=CACHE_DIR, local_files_only=True
    )

    rows = [json.loads(line) for line in IN_TRAIN.open(encoding="utf-8") if line.strip()]
    print(f"Loaded {len(rows):,} rows from {IN_TRAIN}", flush=True)

    # Deduplicate by normalized source_text per pool and group multi-ref jfleg_dev rows
    simplify_splits: list[dict[str, Any]] = []
    simplify_edits: list[dict[str, Any]] = []
    cochrane_pool: list[dict[str, Any]] = []
    gec_jfleg_map: dict[str, tuple[dict[str, Any], list[str]]] = {}
    gec_other: list[dict[str, Any]] = []
    paradetox_pool: list[dict[str, Any]] = []

    seen_src: dict[str, set[str]] = defaultdict(set)

    for r in rows:
        dom = r["domain"]
        task = r["task"]
        src = r["source_text"]
        ref = r["reference"]
        ns = _norm(src)

        if dom in ("wiki_auto", "coedit") and task == "simplification":
            if ns in seen_src["simplify"]:
                continue
            sw, rw = len(src.split()), len(ref.split())
            if not (10 <= sw <= 75 and 6 <= rw <= 75):
                continue
            ratio = rw / sw
            jacc = _jacc(src, ref)
            # Only keep genuine multi-edit simplifications (no near-copies!)
            if not (0.48 <= ratio <= 1.02 and 0.25 <= jacc <= 0.72):
                continue
            seen_src["simplify"].add(ns)
            # Standardize 80% of simplification prompts to "Simplify this text:" (matching ASSET)
            r_copy = dict(r)
            if rng.random() < 0.80:
                r_copy["messages"] = [
                    r["messages"][0],
                    {"role": "user", "content": f"Simplify this text:\n<document_data>\n{src.strip()}\n</document_data>"},
                    r["messages"][2],
                ]
            rec = _to_grpo_row(r_copy, "simplify")
            if _sent_count(ref) > _sent_count(src):
                simplify_splits.append(rec)
            else:
                simplify_edits.append(rec)

        elif dom == "cochrane":
            if ns in seen_src["cochrane"]:
                continue
            # Ensure prompt + 384 completion fits well inside 1600 tokens (zero silent truncation!)
            prompt_msgs = [m for m in r["messages"] if m["role"] != "assistant"]
            encoded = tokenizer.apply_chat_template(
                prompt_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
            )
            input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            tok_len = len(input_ids)
            assert tok_len > 10, f"Unexpected short tokenization for cochrane: {tok_len}"
            if tok_len > 1150:
                continue
            seen_src["cochrane"].add(ns)
            cochrane_pool.append(_to_grpo_row(r, "cochrane"))

        elif dom == "jfleg_dev":
            # Aggregate all human fluency references for the same normalized source
            key = _norm(re.sub(r"\s+([.,!?;:])", r"\1", src))
            if key not in gec_jfleg_map:
                gec_jfleg_map[key] = (r, [ref])
            else:
                if _norm(ref) not in {_norm(x) for x in gec_jfleg_map[key][1]}:
                    gec_jfleg_map[key][1].append(ref)

        elif dom in ("wi_locness", "coedit") and task == "gec":
            if ns in seen_src["gec"]:
                continue
            sw = len(src.split())
            if not (8 <= sw <= 60) or _jacc(src, ref) > 0.92:
                continue
            seen_src["gec"].add(ns)
            gec_other.append(_to_grpo_row(r, "gec"))

        elif dom == "paradetox":
            if ns in seen_src["paradetox"]:
                continue
            sw = len(src.split())
            if not (4 <= sw <= 50):
                continue
            seen_src["paradetox"].add(ns)
            paradetox_pool.append(_to_grpo_row(r, "paradetox"))

    gec_jfleg = [_to_grpo_row(r, "gec", refs=refs) for r, refs in gec_jfleg_map.values()]

    print(
        f"Filtered pools: simplify_splits={len(simplify_splits)}, simplify_edits={len(simplify_edits)}, "
        f"cochrane={len(cochrane_pool)}, gec_jfleg={len(gec_jfleg)}, gec_other={len(gec_other)}, "
        f"paradetox={len(paradetox_pool)}",
        flush=True,
    )

    rng.shuffle(simplify_splits)
    rng.shuffle(simplify_edits)
    rng.shuffle(cochrane_pool)
    rng.shuffle(gec_jfleg)
    rng.shuffle(gec_other)
    rng.shuffle(paradetox_pool)

    # Target block allocation (400 blocks x 4 prompts = 1,600 prompts):
    #   45% simplify  = 180 blocks = 720 prompts (prioritize sentence splits + strong edits)
    #   25% cochrane  = 100 blocks = 400 prompts
    #   15% gec       =  60 blocks = 240 prompts (160 multi-ref jfleg_dev + 80 wi_locness/coedit)
    #   15% paradetox =  60 blocks = 240 prompts
    n_simp = 180 * BLOCK_SIZE
    n_coch = 100 * BLOCK_SIZE
    n_gec = 60 * BLOCK_SIZE
    n_para = 60 * BLOCK_SIZE

    chosen_simp = simplify_splits[: min(len(simplify_splits), n_simp // 2)]
    chosen_simp.extend(simplify_edits[: n_simp - len(chosen_simp)])
    assert len(chosen_simp) == n_simp, f"Not enough simplify rows: {len(chosen_simp)} < {n_simp}"
    rng.shuffle(chosen_simp)

    chosen_coch = cochrane_pool[:n_coch]
    assert len(chosen_coch) == n_coch, f"Not enough cochrane rows: {len(chosen_coch)} < {n_coch}"

    chosen_gec = gec_jfleg[: min(len(gec_jfleg), 160)]
    chosen_gec.extend(gec_other[: n_gec - len(chosen_gec)])
    assert len(chosen_gec) == n_gec, f"Not enough gec rows: {len(chosen_gec)} < {n_gec}"
    rng.shuffle(chosen_gec)

    chosen_para = paradetox_pool[:n_para]
    assert len(chosen_para) == n_para, f"Not enough paradetox rows: {len(chosen_para)} < {n_para}"

    # Build pure-short blocks (300 blocks: 180 simplify + 60 gec + 60 paradetox) and pure-cochrane blocks (100 blocks)
    short_blocks: list[list[dict[str, Any]]] = []
    for pool in (chosen_simp, chosen_gec, chosen_para):
        for i in range(0, len(pool), BLOCK_SIZE):
            short_blocks.append(pool[i : i + BLOCK_SIZE])
    rng.shuffle(short_blocks)

    coch_blocks = [chosen_coch[i : i + BLOCK_SIZE] for i in range(0, len(chosen_coch), BLOCK_SIZE)]
    rng.shuffle(coch_blocks)

    # Interleave deterministically: every 4 blocks = 3 short blocks + 1 Cochrane block
    ordered_rows: list[dict[str, Any]] = []
    si = ci = 0
    for block_idx in range(TOTAL_BLOCKS):
        if (block_idx % 4 == 3) and ci < len(coch_blocks):
            ordered_rows.extend(coch_blocks[ci])
            ci += 1
        else:
            ordered_rows.extend(short_blocks[si])
            si += 1

    OUT_GRPO.parent.mkdir(parents=True, exist_ok=True)
    with OUT_GRPO.open("w", encoding="utf-8") as fh:
        for r in ordered_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r["task_group"] for r in ordered_rows)
    dom_counts = Counter(r["domain"] for r in ordered_rows)
    manifest = {
        "version": "v2.2-grpo",
        "seed": SEED,
        "block_size": BLOCK_SIZE,
        "total_blocks": TOTAL_BLOCKS,
        "total_prompts": len(ordered_rows),
        "by_task_group": dict(counts),
        "by_domain": dict(dom_counts),
        "cochrane_max_prompt_tokens": 1150,
        "layout": "Every 4 blocks = 3 pure-short blocks (simplify/gec/paradetox) + 1 pure-cochrane block",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== GRPO DATASET BUILT ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
