#!/usr/bin/env python3
"""Build leak-free v2.1 `summarize` train/val/test_ami datasets from audited v2 files.

Fixes 3 data-integrity issues found during the pre-training audit of v2 `summarize`:
  1. AMI (`kaizan/amisum_v1`): All 828 rows come from 138 unique meetings duplicated 6x
     with random Faker speaker names. In v2, 100% of `val/ami` (166/166) and `test_ami`
     (1/1) were Faker-name-swapped clones of `train/ami`. Here we cluster all 828 AMI
     rows by speaker-stripped 5-gram overlap and split strictly by meeting cluster
     (98 train x2 variants = 196 rows, 20 val x1, 20 test x1 -> `test_ami_v21.jsonl`).
  2. DialogSum: Removes near-duplicate dialogues (>=15% 8-gram source containment or exact
     ref match) against frozen `test_dialogsum.jsonl` and between train/val, and deduplicates
     repeated dialogues within train.
  3. MeetingBank: Removes exact-reference duplicates and high-containment (>=40% 8-gram)
     near-duplicates against frozen `test_meetingbank.jsonl` and between train/val.

Strictly READS (and NEVER modifies) frozen benchmarks:
  data/v2/summarize/test_dialogsum.jsonl
  data/v2/summarize/test_meetingbank.jsonl

Writes:
  data/v2/summarize/train_v21.jsonl
  data/v2/summarize/val_v21.jsonl
  data/v2/summarize/test_ami_v21.jsonl
  configs/splits/summarize_v21_splits.json
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "v2" / "summarize"
MANIFEST_PATH = ROOT / "configs" / "splits" / "summarize_v21_splits.json"

SEED = 42
DIALOGSUM_SHINGLE_THRESHOLD = 0.15
MEETINGBANK_SHINGLE_THRESHOLD = 0.40
AMI_CLUSTER_OVERLAP_THRESHOLD = 0.50
AMI_TRAIN_CLUSTERS = 98
AMI_VAL_CLUSTERS = 20
AMI_TEST_CLUSTERS = 20
AMI_TRAIN_VARIANTS_PER_CLUSTER = 2

_WS_RE = re.compile(r"\s+")
_SPEAKER_PREFIX_RE = re.compile(r"^[^:\n]{1,50}:\s*")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def _shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = _norm(text).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _strip_speakers(text: str) -> str:
    return " ".join(_SPEAKER_PREFIX_RE.sub("", ln) for ln in (text or "").splitlines())


def _ami_anchor_5grams(text: str) -> set[tuple[str, ...]]:
    words = _norm(_strip_speakers(text)).split()
    n = len(words)
    if n < 5:
        return set()
    step = max(1, (n - 5) // 100)
    return {tuple(words[i : i + 5]) for i in range(0, max(1, n - 5), step)}


def _cluster_ami(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    clusters: list[dict[str, Any]] = []
    for r in rows:
        grams = _ami_anchor_5grams(r["source_text"])
        placed = False
        for cl in clusters:
            ref_grams = cl["grams"]
            overlap = len(grams & ref_grams) / max(1, min(len(grams), len(ref_grams)))
            if overlap >= AMI_CLUSTER_OVERLAP_THRESHOLD:
                cl["items"].append(r)
                placed = True
                break
        if not placed:
            clusters.append({"grams": grams, "items": [r]})
    return [cl["items"] for cl in clusters]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            fh.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def _containment(row_shingles: set[tuple[str, ...]], ref_shingles: set[tuple[str, ...]]) -> float:
    if not row_shingles:
        return 0.0
    return len(row_shingles & ref_shingles) / float(len(row_shingles))


def _filter_domain(
    *,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    shingle_threshold: float,
    dedup_train_sources: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    drops: Counter[str] = Counter()

    test_srcs = {_norm(r["source_text"]) for r in test_rows}
    test_refs = {_norm(r["reference"]) for r in test_rows}
    test_sh: set[tuple[str, ...]] = set()
    for r in test_rows:
        test_sh.update(_shingles(r["source_text"]))

    clean_val: list[dict[str, Any]] = []
    val_srcs: set[str] = set()
    val_refs: set[str] = set()
    val_sh: set[tuple[str, ...]] = set()

    for r in val_rows:
        ns, nr = _norm(r["source_text"]), _norm(r["reference"])
        if ns in test_srcs:
            drops["val_exact_src_vs_test"] += 1
            continue
        if nr in test_refs:
            drops["val_exact_ref_vs_test"] += 1
            continue
        sh = _shingles(r["source_text"])
        if _containment(sh, test_sh) >= shingle_threshold:
            drops["val_shingle_vs_test"] += 1
            continue
        if ns in val_srcs:
            drops["val_internal_dup_src"] += 1
            continue
        clean_val.append(r)
        val_srcs.add(ns)
        val_refs.add(nr)
        val_sh.update(sh)

    clean_train: list[dict[str, Any]] = []
    seen_train_srcs: set[str] = set()
    for r in train_rows:
        ns, nr = _norm(r["source_text"]), _norm(r["reference"])
        if ns in test_srcs:
            drops["train_exact_src_vs_test"] += 1
            continue
        if nr in test_refs:
            drops["train_exact_ref_vs_test"] += 1
            continue
        if ns in val_srcs:
            drops["train_exact_src_vs_val"] += 1
            continue
        if nr in val_refs:
            drops["train_exact_ref_vs_val"] += 1
            continue
        sh = _shingles(r["source_text"])
        if _containment(sh, test_sh) >= shingle_threshold:
            drops["train_shingle_vs_test"] += 1
            continue
        if _containment(sh, val_sh) >= shingle_threshold:
            drops["train_shingle_vs_val"] += 1
            continue
        if dedup_train_sources and ns in seen_train_srcs:
            drops["train_internal_dup_src"] += 1
            continue
        clean_train.append(r)
        seen_train_srcs.add(ns)

    return clean_train, clean_val, dict(sorted(drops.items()))


def main() -> None:
    rng = random.Random(SEED)

    raw_train = _load_jsonl(DATA_DIR / "train.jsonl")
    raw_val = _load_jsonl(DATA_DIR / "val.jsonl")
    test_dialogsum = _load_jsonl(DATA_DIR / "test_dialogsum.jsonl")
    test_meetingbank = _load_jsonl(DATA_DIR / "test_meetingbank.jsonl")
    raw_test_ami = _load_jsonl(DATA_DIR / "test_ami.jsonl")

    # 1. DialogSum
    ds_train, ds_val, ds_drops = _filter_domain(
        train_rows=[r for r in raw_train if r["domain"] == "dialogsum"],
        val_rows=[r for r in raw_val if r["domain"] == "dialogsum"],
        test_rows=test_dialogsum,
        shingle_threshold=DIALOGSUM_SHINGLE_THRESHOLD,
        dedup_train_sources=True,
    )

    # 2. MeetingBank
    mb_train, mb_val, mb_drops = _filter_domain(
        train_rows=[r for r in raw_train if r["domain"] == "meetingbank"],
        val_rows=[r for r in raw_val if r["domain"] == "meetingbank"],
        test_rows=test_meetingbank,
        shingle_threshold=MEETINGBANK_SHINGLE_THRESHOLD,
        dedup_train_sources=True,
    )

    # 3. AMI cluster-disjoint split
    ami_pool = [
        r for src in (raw_train, raw_val, raw_test_ami) for r in src if r["domain"] == "ami"
    ]
    ami_clusters = _cluster_ami(ami_pool)
    assert len(ami_clusters) == AMI_TRAIN_CLUSTERS + AMI_VAL_CLUSTERS + AMI_TEST_CLUSTERS, (
        f"Expected 138 AMI clusters, got {len(ami_clusters)}"
    )
    # Sort deterministically by smallest id in each cluster before shuffling
    for cl in ami_clusters:
        cl.sort(key=lambda r: r["id"])
    ami_clusters.sort(key=lambda cl: cl[0]["id"])
    rng.shuffle(ami_clusters)

    test_clusters = ami_clusters[:AMI_TEST_CLUSTERS]
    val_clusters = ami_clusters[AMI_TEST_CLUSTERS : AMI_TEST_CLUSTERS + AMI_VAL_CLUSTERS]
    train_clusters = ami_clusters[AMI_TEST_CLUSTERS + AMI_VAL_CLUSTERS :]

    ami_test = [cl[0] for cl in test_clusters]
    ami_val = [cl[0] for cl in val_clusters]
    ami_train = [r for cl in train_clusters for r in cl[:AMI_TRAIN_VARIANTS_PER_CLUSTER]]

    # Verify zero cross-split AMI cluster leakage
    def _max_cross_overlap(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> float:
        a_grams = [_ami_anchor_5grams(r["source_text"]) for r in a_rows]
        b_grams = [_ami_anchor_5grams(r["source_text"]) for r in b_rows]
        best = 0.0
        for ag in a_grams:
            for bg in b_grams:
                ov = len(ag & bg) / max(1, min(len(ag), len(bg)))
                if ov > best:
                    best = ov
        return best

    ami_max_tr_va = _max_cross_overlap(ami_train, ami_val)
    ami_max_tr_te = _max_cross_overlap(ami_train, ami_test)
    ami_max_va_te = _max_cross_overlap(ami_val, ami_test)
    assert max(ami_max_tr_va, ami_max_tr_te, ami_max_va_te) < 0.25, (
        f"AMI cluster leakage detected: tr-va={ami_max_tr_va:.3f}, tr-te={ami_max_tr_te:.3f}, va-te={ami_max_va_te:.3f}"
    )

    train_v21 = ds_train + mb_train + ami_train
    val_v21 = ds_val + mb_val + ami_val
    rng.shuffle(train_v21)
    rng.shuffle(val_v21)

    train_sha = _write_jsonl(DATA_DIR / "train_v21.jsonl", train_v21)
    val_sha = _write_jsonl(DATA_DIR / "val_v21.jsonl", val_v21)
    test_ami_sha = _write_jsonl(DATA_DIR / "test_ami_v21.jsonl", ami_test)

    manifest = {
        "task": "summarize",
        "version": "v2.1",
        "generated_by": "scripts/data/prep_summarize_v21.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "thresholds": {
            "dialogsum_8gram_containment": DIALOGSUM_SHINGLE_THRESHOLD,
            "meetingbank_8gram_containment": MEETINGBANK_SHINGLE_THRESHOLD,
            "ami_cluster_5gram_overlap": AMI_CLUSTER_OVERLAP_THRESHOLD,
            "ami_train_variants_per_cluster": AMI_TRAIN_VARIANTS_PER_CLUSTER,
        },
        "drops": {
            "dialogsum": ds_drops,
            "meetingbank": mb_drops,
        },
        "ami_verification": {
            "total_clusters": len(ami_clusters),
            "train_clusters": len(train_clusters),
            "val_clusters": len(val_clusters),
            "test_clusters": len(test_clusters),
            "max_cross_split_5gram_overlap": {
                "train_vs_val": round(ami_max_tr_va, 4),
                "train_vs_test": round(ami_max_tr_te, 4),
                "val_vs_test": round(ami_max_va_te, 4),
            },
        },
        "splits": {
            "train_v21": {
                "path": "data/v2/summarize/train_v21.jsonl",
                "sha256": train_sha,
                "total": len(train_v21),
                "by_domain": dict(sorted(Counter(r["domain"] for r in train_v21).items())),
            },
            "val_v21": {
                "path": "data/v2/summarize/val_v21.jsonl",
                "sha256": val_sha,
                "total": len(val_v21),
                "by_domain": dict(sorted(Counter(r["domain"] for r in val_v21).items())),
            },
            "test_ami_v21": {
                "path": "data/v2/summarize/test_ami_v21.jsonl",
                "sha256": test_ami_sha,
                "total": len(ami_test),
                "by_domain": dict(sorted(Counter(r["domain"] for r in ami_test).items())),
            },
        },
        "frozen_benchmarks_untouched": {
            "test_dialogsum": len(test_dialogsum),
            "test_meetingbank": len(test_meetingbank),
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
