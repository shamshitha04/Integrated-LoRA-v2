"""Unit tests for M5 `summarize` data prep, `<document_data>` isolation, and loss masking."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from scripts.prep import (
    SUMMARIZE_SYSTEM_PROMPT,
    _generate_custom_action_emails,
    tokenize_sft_example,
    wrap_document_data,
)
from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR


def test_custom_action_emails_disjoint_and_wrapped() -> None:
    tv = _generate_custom_action_emails("train_val", seed=143)
    te = _generate_custom_action_emails("test", seed=144)
    assert len(tv) >= 200
    assert len(te) >= 40

    for r in tv + te:
        u = r["messages"][1]["content"]
        assert "<document_data>\n" in u and "\n</document_data>" in u
        assert r["messages"][0]["content"] == SUMMARIZE_SYSTEM_PROMPT

    tv_u = {r["messages"][1]["content"].strip().lower() for r in tv}
    te_u = {r["messages"][1]["content"].strip().lower() for r in te}
    assert len(tv_u & te_u) == 0


def test_summarize_completion_only_loss_masking() -> None:
    snap = snapshot_download(
        DEFAULT_BASE_MODEL_ID,
        revision=DEFAULT_BASE_REVISION,
        cache_dir=DEFAULT_CACHE_DIR,
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    ref = "Summary: Team agreed to freeze schema changes.\nDecisions:\n- Freeze schema changes.\nAction Items: None stated."
    msgs = [
        {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Summarize the following email:\n{wrap_document_data('Subject: Sync\nWe will freeze schema changes.')}"},
        {"role": "assistant", "content": ref},
    ]
    sample = tokenize_sft_example(tok, msgs, max_seq_len=768)
    p_len = sample["prompt_len"]
    assert all(x == -100 for x in sample["labels"][:p_len])
    assert sample["labels"][p_len:] == sample["input_ids"][p_len:]
    decoded = tok.decode(sample["labels"][p_len:], skip_special_tokens=True).strip()
    assert decoded == ref


def test_summarize_splits_manifest_if_prepared() -> None:
    manifest_path = Path(__file__).resolve().parent.parent / "configs" / "splits" / "summarize_splits.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr = set(manifest["splits"]["train"]["ids"])
    va = set(manifest["splits"]["val"]["ids"])
    te = set(manifest["splits"]["test"]["ids"])
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
