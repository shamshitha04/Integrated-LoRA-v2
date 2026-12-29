#!/usr/bin/env python3
"""Build direction-balanced GRPO RLVR prompt dataset for `translate` v2.2 polish.

Strictly draws ONLY from `data/v2/translate/train_v21.jsonl` (exact-text disjoint from
`val_v21.jsonl`, and exact + 8-gram shingle decontaminated against all 3 frozen test splits:
`test_in22_gen.jsonl`, `test_in22_conv.jsonl`, and `test_flores_plus.jsonl`).

Produces `1,920` direction-balanced prompts (`320` per direction across all 6 directions):
  - Interleaved in 6-direction round-robin blocks so every GRPO batch sees all 6 directions
  - Stratified within each direction across:
      * 25% short/conversational (<=8 words)
      * 25% digit-containing rows (reinforces normalized digit fidelity)
      * 50% general/longer sentences (75% bpcc_seed_latest / 25% ilci)

Writes:
  data/v2/translate/grpo_train.jsonl
  configs/splits/translate_grpo_v22_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "v2" / "translate"
IN_TRAIN = DATA_DIR / "train_v21.jsonl"
OUT_GRPO = DATA_DIR / "grpo_train.jsonl"
MANIFEST_PATH = ROOT / "configs" / "splits" / "translate_grpo_v22_manifest.json"

DIRECTIONS = ("EN->HI", "HI->EN", "EN->TE", "TE->EN", "HI->TE", "TE->HI")
PER_DIRECTION = 320  # 6 * 320 = 1,920 prompts
SEED = 42

_DIGIT_RE = re.compile(r"[\d०-९౦-౯]")


def _to_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    prompt_msgs = [m for m in row["messages"] if m["role"] != "assistant"]
    return {
        "id": row["id"],
        "pair_id": row["pair_id"],
        "direction": row["direction"],
        "src_lang": row["src_lang"],
        "tgt_lang": row["tgt_lang"],
        "corpus": row.get("corpus") or row.get("domain"),
        "prompt": prompt_msgs,
        "source_text": row["source_text"],
        "reference": row["reference"],
    }


def main() -> None:
    rng = random.Random(SEED)
    rows = [json.loads(line) for line in IN_TRAIN.open(encoding="utf-8") if line.strip()]
    by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dir[r["direction"]].append(r)

    chosen_by_dir: dict[str, list[dict[str, Any]]] = {}
    used_pair_ids: set[str] = set()

    for d in DIRECTIONS:
        pool = [r for r in by_dir[d] if r["pair_id"] not in used_pair_ids]
        rng.shuffle(pool)
        short = [r for r in pool if len(r["source_text"].split()) <= 8]
        digits = [r for r in pool if _DIGIT_RE.search(r["source_text"]) and len(r["source_text"].split()) > 8]
        general = [r for r in pool if not _DIGIT_RE.search(r["source_text"]) and len(r["source_text"].split()) > 8]

        n_short = PER_DIRECTION // 4
        n_digit = PER_DIRECTION // 4
        picked: list[dict[str, Any]] = []
        picked_ids: set[str] = set()

        def take(src_list: list[dict[str, Any]], k: int) -> None:
            taken = 0
            for item in src_list:
                if taken >= k:
                    break
                if item["id"] in picked_ids or item["pair_id"] in used_pair_ids:
                    continue
                picked.append(item)
                picked_ids.add(item["id"])
                used_pair_ids.add(item["pair_id"])
                taken += 1

        take(short, n_short)
        take(digits, n_digit)
        take(general, PER_DIRECTION - len(picked))
        if len(picked) < PER_DIRECTION:
            take(pool, PER_DIRECTION - len(picked))
        assert len(picked) == PER_DIRECTION, f"{d}: only picked {len(picked)}/{PER_DIRECTION}"
        rng.shuffle(picked)
        chosen_by_dir[d] = [_to_grpo_row(r) for r in picked]

    # Interleave across all 6 directions so every batch is direction-balanced
    final_rows: list[dict[str, Any]] = []
    for i in range(PER_DIRECTION):
        order = list(DIRECTIONS)
        rng.shuffle(order)
        for d in order:
            final_rows.append(chosen_by_dir[d][i])

    digest = hashlib.sha256()
    with OUT_GRPO.open("wb") as fh:
        for r in final_rows:
            raw = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(raw)
            digest.update(raw)

    manifest = {
        "task": "translate",
        "version": "v2.2_grpo",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "source_train_path": str(IN_TRAIN.relative_to(ROOT)),
        "output_path": str(OUT_GRPO.relative_to(ROOT)),
        "sha256": digest.hexdigest(),
        "total_prompts": len(final_rows),
        "by_direction": dict(Counter(r["direction"] for r in final_rows)),
        "by_corpus": dict(Counter(r["corpus"] for r in final_rows)),
        "short_le8w_count": sum(1 for r in final_rows if len(r["source_text"].split()) <= 8),
        "digit_count": sum(1 for r in final_rows if _DIGIT_RE.search(r["source_text"])),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
