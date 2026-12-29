"""Unit tests for Milestone 6 (`rewrite`) data preparation, leakage, loss masking, and metrics."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

from scripts.evaluate import compute_corpus_gleu, compute_sari_sentence  # noqa: E402
from scripts.prep import (  # noqa: E402
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_BASE_REVISION,
    DEFAULT_CACHE_DIR,
    REWRITE_SYSTEM_PROMPT,
    REWRITE_TONES,
    format_rewrite_user_prompt,
    tokenize_sft_example,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_format_rewrite_user_prompt_document_data_wrapping() -> None:
    prompt = format_rewrite_user_prompt("Rewrite this text in a polite tone:", "Send the file now.")
    assert prompt.startswith("Rewrite this text in a polite tone:\n<document_data>\n")
    assert prompt.endswith("\n</document_data>")
    assert "Send the file now." in prompt


def test_rewrite_splits_exist_and_balanced() -> None:
    base = ROOT / "data" / "train" / "rewrite"
    train = _load_jsonl(base / "train.jsonl")
    val = _load_jsonl(base / "val.jsonl")
    test = _load_jsonl(base / "test.jsonl")

    assert len(train) == 14500
    assert len(val) == 1000
    assert len(test) >= 1800

    # All 5 tones balanced in train, val, and test
    for split_name, rows, expected_per_tone in (("train", train, 500), ("val", val, 40), ("test", test, 30)):
        tones = Counter(r["tone"] for r in rows if r["domain"] == "custom_five_tone")
        for tone in REWRITE_TONES:
            assert tones[tone] == expected_per_tone, f"{split_name} tone {tone}: {tones[tone]}"

    # All 6 CoEdIT tasks present in train
    co_tasks = Counter(r["task"] for r in train if r["domain"] == "coedit")
    assert set(co_tasks.keys()) == {"gec", "paraphrase", "simplification", "coherence", "neutralize", "clarity"}
    assert all(v >= 1000 for v in co_tasks.values())

    # JFLEG only in frozen test (human, 4 refs)
    jf_test = [r for r in test if r["domain"] == "jfleg"]
    assert len(jf_test) == 747
    assert all(len(r["references"]) == 4 and r["source"] == "human" for r in jf_test)


def test_rewrite_zero_leakage_and_document_data_isolation() -> None:
    base = ROOT / "data" / "train" / "rewrite"
    train = _load_jsonl(base / "train.jsonl")
    val = _load_jsonl(base / "val.jsonl")
    test = _load_jsonl(base / "test.jsonl")

    for rows in (train, val, test):
        for r in rows:
            assert r["messages"][0]["content"] == REWRITE_SYSTEM_PROMPT
            u = r["messages"][1]["content"]
            assert "<document_data>\n" in u and "\n</document_data>" in u
            assert r["source"] in {"human", "synthetic"}

    tr_src = {r["source_text"].strip().lower() for r in train}
    va_src = {r["source_text"].strip().lower() for r in val}
    te_src = {r["source_text"].strip().lower() for r in test}
    assert not (tr_src & te_src), "Train/test source_text leakage!"
    assert not (va_src & te_src), "Val/test source_text leakage!"
    assert not (tr_src & va_src), "Train/val source_text leakage!"

    # Zero custom 5-tone base_group_id overlap
    tr_g = {r["base_group_id"] for r in train if "base_group_id" in r}
    va_g = {r["base_group_id"] for r in val if "base_group_id" in r}
    te_g = {r["base_group_id"] for r in test if "base_group_id" in r}
    assert not (tr_g & va_g) and not (tr_g & te_g) and not (va_g & te_g)

    # Zero invented person names in custom 5-tone targets
    known_names = {
        "Alex", "Priya", "Marcus", "Nadia", "Rohan", "Claire", "Devon", "Meera",
        "Sam", "Tara", "Owen", "Ananya", "Lucas", "Sonia", "Ben", "Kiran", "Hannah",
        "Elena", "Daniel", "Kavya", "Harsha", "Farah", "Nikhil", "Gina", "Victor",
    }
    for rows in (train, val, test):
        for r in rows:
            if r["domain"] == "custom_five_tone":
                for nm in known_names:
                    if nm in r["reference"]:
                        assert nm in r["source_text"], f"Invented name {nm} in {r['id']}: {r['source_text']} -> {r['reference']}"


def test_rewrite_assistant_only_loss_masking() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = snapshot_download(
        DEFAULT_BASE_MODEL_ID,
        revision=DEFAULT_BASE_REVISION,
        cache_dir=DEFAULT_CACHE_DIR,
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    sample = _load_jsonl(ROOT / "data" / "train" / "rewrite" / "train.jsonl")[0]
    enc = tokenize_sft_example(tok, sample["messages"], max_seq_len=384)

    labels = enc["labels"]
    input_ids = enc["input_ids"]
    assert len(labels) == len(input_ids)
    # Prompt tokens masked with -100; completion tokens unmasked and decode to assistant reply
    first_unmasked = next(i for i, v in enumerate(labels) if v != -100)
    assert all(v == -100 for v in labels[:first_unmasked])
    decoded_target = tok.decode([v for v in labels if v != -100], skip_special_tokens=True).strip()
    assert decoded_target == sample["messages"][-1]["content"].strip()


def test_sari_and_gleu_mathematical_sanity() -> None:
    # Perfect match to single reference => SARI = 100.0
    sari_perf, k_p, a_p, d_p = compute_sari_sentence(
        "He go to store yesterday .",
        "He went to the store yesterday .",
        ["He went to the store yesterday ."],
    )
    assert sari_perf == pytest.approx(100.0, abs=1e-6)
    assert k_p == pytest.approx(100.0, abs=1e-6)
    assert a_p == pytest.approx(100.0, abs=1e-6)
    assert d_p == pytest.approx(100.0, abs=1e-6)

    # Unchanged copy when reference changed => add=0, del=0 => SARI <= 33.34
    sari_copy, _, a_c, d_c = compute_sari_sentence(
        "He go to store yesterday .",
        "He go to store yesterday .",
        ["He went to the store yesterday ."],
    )
    assert a_c == 0.0 and d_c == 0.0
    assert 0.0 <= sari_copy <= 33.34

    # Corpus GLEU: exact match => 100.0; unedited erroneous input < corrected output
    src = ["New and new technology has been introduced to the society ."]
    ref = [["New technology has been introduced to society ."]]
    g_perf = compute_corpus_gleu(src, ["New technology has been introduced to society ."], ref)
    g_copy = compute_corpus_gleu(src, src, ref)
    assert g_perf == pytest.approx(100.0, abs=1e-2)
    assert g_copy < g_perf
