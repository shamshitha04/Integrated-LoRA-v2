"""Unit tests for Milestone 7 (`translate`) 6-direction data prep, split-before-reverse, script checks, and masking."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from scripts.prep import (  # noqa: E402
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_BASE_REVISION,
    DEFAULT_CACHE_DIR,
    TRANSLATE_SYSTEM_PROMPT,
    _norm_translate_key,
    format_translate_user_prompt,
    script_purity,
    tokenize_sft_example,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_translate_prompt_format_and_script_purity() -> None:
    p = format_translate_user_prompt("HI", "TE", "नमस्ते दुनिया")
    assert p.startswith("Translate from Hindi (HI) to Telugu (TE):\n<document_data>\n")
    assert p.endswith("\n</document_data>")
    assert script_purity("Hello world from Bengaluru", "EN") == 1.0
    assert script_purity("नमस्ते दुनिया आज मौसम अच्छा है", "HI") == 1.0
    assert script_purity("నమస్కారం ప్రపంచం ఈ రోజు వాతావరణం బాగుంది", "TE") == 1.0
    assert script_purity("Hello world", "HI") == 0.0
    assert script_purity("नमस्ते दुनिया", "TE") == 0.0


def test_translate_splits_balanced_all_6_directions() -> None:
    base = ROOT / "data" / "train" / "translate"
    train = _load_jsonl(base / "train.jsonl")
    val = _load_jsonl(base / "val.jsonl")
    heldout = _load_jsonl(base / "test_heldout_corpus.jsonl")

    expected_dirs = {"EN->HI", "HI->EN", "EN->TE", "TE->EN", "HI->TE", "TE->HI"}
    for name, rows, min_per_dir, max_per_dir in (
        ("train", train, 4990, 5000),
        ("val", val, 148, 150),
        ("heldout", heldout, 250, 250),
    ):
        dc = Counter(r["direction"] for r in rows)
        assert set(dc.keys()) == expected_dirs
        for d in expected_dirs:
            assert min_per_dir <= dc[d] <= max_per_dir, f"{name} direction {d}: {dc[d]}"

    # Held-out corpus test must NEVER have Stage 2 e5_sim filtering applied
    assert all(r.get("e5_sim") is None for r in heldout)
    assert all(r.get("e5_sim") is not None for r in train)


def test_split_before_reverse_and_zero_benchmark_overlap() -> None:
    base = ROOT / "data" / "train" / "translate"
    train = _load_jsonl(base / "train.jsonl")
    val = _load_jsonl(base / "val.jsonl")
    heldout = _load_jsonl(base / "test_heldout_corpus.jsonl")

    # 1. Zero pair_id overlap (proving both directions of every original pair stay in one split!)
    tr_p = {r["pair_id"] for r in train}
    va_p = {r["pair_id"] for r in val}
    te_p = {r["pair_id"] for r in heldout}
    assert not (tr_p & va_p), "Train/val pair_id leakage!"
    assert not (tr_p & te_p), "Train/heldout pair_id leakage!"
    assert not (va_p & te_p), "Val/heldout pair_id leakage!"

    # 2. Zero normalized text overlap across train/val/heldout (even reversed!)
    tr_txt = {_norm_translate_key(r["source_text"]) for r in train} | {_norm_translate_key(r["reference"]) for r in train}
    va_txt = {_norm_translate_key(r["source_text"]) for r in val} | {_norm_translate_key(r["reference"]) for r in val}
    te_txt = {_norm_translate_key(r["source_text"]) for r in heldout} | {_norm_translate_key(r["reference"]) for r in heldout}
    assert not (tr_txt & va_txt)
    assert not (tr_txt & te_txt)
    assert not (va_txt & te_txt)

    # 3. Zero overlap with official frozen benchmarks (IN22-Gen, IN22-Conv, FLORES+)
    bench_txt: set[str] = set()
    for fname in ("test_in22_gen.jsonl", "test_in22_conv.jsonl", "test_flores_plus.jsonl"):
        for r in _load_jsonl(base / fname):
            bench_txt.add(_norm_translate_key(r["source_text"]))
            bench_txt.add(_norm_translate_key(r["reference"]))
    assert not (tr_txt & bench_txt), "Train overlaps official benchmark!"
    assert not (va_txt & bench_txt), "Val overlaps official benchmark!"
    assert not (te_txt & bench_txt), "Heldout overlaps official benchmark!"


def test_translate_document_data_and_completion_only_masking() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = snapshot_download(
        DEFAULT_BASE_MODEL_ID,
        revision=DEFAULT_BASE_REVISION,
        cache_dir=DEFAULT_CACHE_DIR,
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    train = _load_jsonl(ROOT / "data" / "train" / "translate" / "train.jsonl")

    # Verify completion-only masking on one example from each target script (EN, HI, TE)
    for tgt_lang in ("EN", "HI", "TE"):
        sample = next(r for r in train if r["tgt_lang"] == tgt_lang)
        assert sample["messages"][0]["content"] == TRANSLATE_SYSTEM_PROMPT
        assert "<document_data>\n" in sample["messages"][1]["content"]
        assert script_purity(sample["reference"], tgt_lang) >= 0.80
        enc = tokenize_sft_example(tok, sample["messages"], max_seq_len=384)
        labels = enc["labels"]
        first_unmasked = next(i for i, v in enumerate(labels) if v != -100)
        assert all(v == -100 for v in labels[:first_unmasked])
        decoded = tok.decode([v for v in labels if v != -100], skip_special_tokens=True).strip()
        assert decoded == sample["reference"].strip()
