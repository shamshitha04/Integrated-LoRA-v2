"""Unit tests for M4 `fncall` data preparation, schema validation, and completion-only loss masking."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from scripts.prep import (
    _generate_local_tool_examples,
    _parse_glaive_functioncall,
    build_fncall_system_prompt,
    tokenize_sft_example,
)
from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR
from src.tools import export_tool_schemas, validate_fncall_output


def test_parse_glaive_single_quoted_arguments() -> None:
    raw = '{"name": "get_news_headlines", "arguments": \'{"country": "United States"}\'}'
    parsed = _parse_glaive_functioncall(raw)
    assert parsed == ("get_news_headlines", {"country": "United States"})
    assert _parse_glaive_functioncall("{broken json") is None


def test_local_tool_pools_100pct_valid_and_disjoint() -> None:
    train_val = _generate_local_tool_examples("train_val", seed=43)
    test = _generate_local_tool_examples("test", seed=44)
    assert len(train_val) >= 1000
    assert len(test) >= 150

    for ex in train_val + test:
        res = validate_fncall_output(ex["messages"][2]["content"])
        assert res.ok, f"Invalid local example: {res.errors}"

    tv_prompts = {ex["messages"][1]["content"].strip().lower() for ex in train_val}
    test_prompts = {ex["messages"][1]["content"].strip().lower() for ex in test}
    assert len(tv_prompts & test_prompts) == 0


def test_completion_only_loss_masking_with_pinned_qwen35_tokenizer() -> None:
    snap = snapshot_download(
        DEFAULT_BASE_MODEL_ID,
        revision=DEFAULT_BASE_REVISION,
        cache_dir=DEFAULT_CACHE_DIR,
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)

    sys_prompt = build_fncall_system_prompt(export_tool_schemas())
    assistant_json = json.dumps(
        {
            "action": "tool_call",
            "tool_name": "query_notes_db",
            "arguments": {"query": "budget", "tag": "finance", "limit": 5},
        },
        separators=(",", ":"),
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Search my notes for 'budget' tagged 'finance'."},
        {"role": "assistant", "content": assistant_json},
    ]

    sample = tokenize_sft_example(tok, msgs, max_seq_len=1024)
    p_len = sample["prompt_len"]
    assert p_len > 50
    assert sample["completion_len"] > 10
    assert sample["truncated"] is False
    # All prompt tokens strictly masked with -100
    assert all(lbl == -100 for lbl in sample["labels"][:p_len])
    # All completion tokens strictly unmasked and equal to input_ids
    assert sample["labels"][p_len:] == sample["input_ids"][p_len:]
    decoded_target = tok.decode(sample["labels"][p_len:], skip_special_tokens=True).strip()
    assert decoded_target == assistant_json


def test_fncall_splits_manifest_if_prepared() -> None:
    manifest_path = Path(__file__).resolve().parent.parent / "configs" / "splits" / "fncall_splits.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr = set(manifest["splits"]["train"]["ids"])
    va = set(manifest["splits"]["val"]["ids"])
    te = set(manifest["splits"]["test"]["ids"])
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
