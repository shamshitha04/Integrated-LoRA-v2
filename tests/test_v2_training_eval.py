"""Regression tests for the v2 trainer and native Qwen evaluation paths."""

import json
import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoTokenizer

from pathlib import Path
from safetensors import safe_open

from scripts import eval_v2_baselines as evaluation
from scripts import train_grpo_rewrite as grpo_training
from scripts import train_trl as training
from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(
        DEFAULT_BASE_MODEL_ID, revision=DEFAULT_BASE_REVISION, cache_dir=DEFAULT_CACHE_DIR, local_files_only=True
    )


def test_l4_defaults_and_overrides(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_trl.py", "--config", "configs/summarize.yaml"])
    args = training.parse_args()
    assert (args.micro_batch_size, args.eval_batch_size, args.grad_accum, args.epochs) == (4, 4, 4, 2)
    assert args.use_kernels and not args.gradient_checkpointing
    assert args.save_total_limit == 3 and not args.skip_final_eval
    assert args.stratified_val
    monkeypatch.setattr(sys, "argv", sys.argv + ["--no-use-kernels", "--no-stratified-val", "--skip-final-eval"])
    args = training.parse_args()
    assert not args.use_kernels and not args.stratified_val and args.skip_final_eval
    parser = evaluation.build_arg_parser()
    assert parser.parse_args([]).prefix_cache and not parser.parse_args([]).use_kernels
    assert not parser.parse_args(["--no-prefix-cache"]).prefix_cache
    assert parser.parse_args(["--use-kernels"]).use_kernels


def test_resume_selects_latest_numeric_checkpoint(tmp_path):
    assert training._resolve_checkpoint(None, tmp_path) is None
    with pytest.raises(FileNotFoundError):
        training._resolve_checkpoint("auto", tmp_path)
    for name in ("checkpoint-9", "checkpoint-10", "checkpoint-old"):
        (tmp_path / name).mkdir()
    (tmp_path / "checkpoint-11").touch()
    assert training._resolve_checkpoint("auto", tmp_path) == str(tmp_path / "checkpoint-10")
    earlier = str(tmp_path / "checkpoint-9")
    assert training._resolve_checkpoint(earlier, tmp_path) == earlier


@pytest.mark.parametrize("field", ["source", "domain", "direction", "task"])
def test_stratified_validation(field):
    rows = [{field: "a" if i < 75 else "b", "id": i} for i in range(100)]
    sample = training._stratified_sample(rows, 21)
    assert sample == training._stratified_sample(rows, 21)
    assert len({row["id"] for row in sample}) == 21
    assert Counter(row[field] for row in sample) == {"a": 16, "b": 5}


def test_summary_budget_preserves_wrapper_and_target(tokenizer):
    doc = "Opening. " + "A long conversation. " * 500 + "Final decision."
    row = {"source_text": doc, "domain": "ami"}
    prompt = f"Summarize:\n<document_data>\n{doc}\n</document_data>\n"
    completion = "The meeting ended." + tokenizer.eos_token
    rendered = {"prompt": prompt, "completion": completion}
    assert training._fit_summary(row, rendered, tokenizer, 128)
    assert rendered["prompt"].startswith("Summarize:\n<document_data>\nOpening.")
    assert rendered["prompt"].endswith("Final decision.\n</document_data>\n")
    assert rendered["completion"] == completion
    assert len(tokenizer.encode(rendered["prompt"] + completion)) <= 128
    with pytest.raises(ValueError, match="cannot fit"):
        training._fit_summary(row, {"prompt": prompt, "completion": completion}, tokenizer, 2)


def test_when2call_native_prompt_and_answers(tokenizer):
    row = {
        "question": "Find my notes",
        "tools": [{"type": "function", "function": {"name": "query_notes_db", "parameters": {}}}],
        "answers": {
            "direct": "Here are your notes.",
            "tool_call": '{"name":"query_notes_db","arguments":{"query":"x"}}',
        },
    }
    (prompt,) = evaluation._build_prompts([row], tokenizer)
    assert "query_notes_db" in prompt and row["question"] in prompt
    for choice in row["answers"]:
        full = evaluation._render_mcq_full_text(row, prompt, choice, tokenizer)
        assert full.startswith(prompt)
        suffix = full[len(prompt) :]
        if choice == "direct":
            assert row["answers"][choice] in suffix
        else:
            assert "<tool_call>" in suffix and "<function=query_notes_db>" in suffix
            assert "<parameter=query>" in suffix


@pytest.mark.parametrize("mismatch", [True, False])
def test_cache_fallback(monkeypatch, mismatch):
    model = SimpleNamespace(model=SimpleNamespace(forward=lambda cache=None: None))

    def tokenize(value, **kwargs):
        if isinstance(value, list):
            return {"input_ids": [[1, 9 if mismatch else 2, 3], [1, 2, 4]]}
        return {"input_ids": [1, 2]}

    tokenize.pad_token_id = 0
    cached = Mock(side_effect=torch.cuda.OutOfMemoryError())
    serial = Mock(return_value=[-1.0, -2.0])
    monkeypatch.setattr(evaluation, "_cached_row_logprobs", cached)
    monkeypatch.setattr(evaluation, "_candidate_logprobs", serial)
    result = evaluation._score_mcq_prefix_cached(model, tokenize, [{}], ["x"], [["a", "b"]])
    assert result == {0: [(0, -1.0), (1, -2.0)]}
    assert cached.call_count == int(not mismatch)
    if not mismatch:
        assert cached.call_args.args[-1] == "cache"
    assert serial.call_args.args[3] == ([1, 2] if mismatch else [2, 2])
    assert serial.call_args.kwargs["batch_size"] == 1


def test_summary_uses_metrics_metadata(tmp_path):
    model = "Qwen/Qwen3.5-2B"
    (tmp_path / "local_tools_metrics.json").write_text(json.dumps({"model_id": model, "revision": "abc"}))
    (tmp_path / "when2call_mcq_metrics.json").write_text(json.dumps({"base_model_id": model, "base_revision": "abc"}))
    result = evaluation._refresh_summary(tmp_path)
    assert (result["base_model_id"], result["base_revision"]) == (model, "abc")
    (tmp_path / "other_metrics.json").write_text(json.dumps({"model_id": "other", "revision": "def"}))
    result = evaluation._refresh_summary(tmp_path)
    assert result["base_model_id"] is None and result["base_revision"] is None
    assert result["benchmarks"]["local_tools"]["base_model_id"] == model


def test_local_tool_scoring_and_normalization():
    query = {"expected_action": "tool_call", "expected_tool": "query_notes_db", "expected_arguments": {"query": "2026"}}
    rows = [query] * 3 + [
        {"expected_action": "clarify", "expected_tool": "ask_user"},
        {"expected_action": "direct_answer"},
    ]
    xml = (
        "<tool_call>\n<function=query_notes_db>\n<parameter=query>\n2026\n</parameter>"
        "\n<parameter=limit>10</parameter>\n</function>\n</tool_call>"
    )
    predictions = [
        xml,
        '<tool_call>{"name":"query_notes_db","arguments":{"query":"different"}}</tool_call>',
        '{"name":"query_notes_db","arguments":{"query":"2026","limit":false}}',
        "<tool_call><function=ask_user><parameter=question>Which?</parameter></function></tool_call>",
        "An answer.",
    ]
    scored, metrics = evaluation._score_local_tools(rows, predictions)
    assert metrics["action_accuracy_pct"] == metrics["tool_name_accuracy_pct"] == 100
    assert metrics["schema_valid_exact_tool_call_pct"] == 66.67
    assert metrics["correct_tool_valid_schema_pct"] == 66.67
    assert metrics["exact_normalized_args_pct"] == 33.33
    assert metrics["clarify_recall_pct"] == 100
    assert metrics["calls_instead_of_clarification"] == 0
    assert scored[0]["exact_normalized_args"] and scored[2]["validation_errors"]
    assert evaluation._parse_local_call(xml + xml) is None
    assert evaluation._parse_local_call("<tool_call>{broken}</tool_call>") is None


def test_clarification_failure_is_visible_even_with_perfect_call_score():
    query = {"expected_action": "tool_call", "expected_tool": "query_notes_db", "expected_arguments": {"query": "x"}}
    rows = [query, {"expected_action": "clarify", "expected_tool": "ask_user"}]
    _, metrics = evaluation._score_local_tools(rows, ['{"name":"query_notes_db","arguments":{"query":"x"}}'] * 2)
    assert metrics["correct_tool_valid_schema_pct"] == metrics["exact_normalized_args_pct"] == 100
    assert metrics["clarify_recall_pct"] == 0
    assert metrics["calls_instead_of_clarification"] == 1


def test_mcq_breakdown_uses_gold_class_and_ignores_unresolved_rows():
    row = {"choices": ["call", "clarify"], "scoring": "loglikelihood"}
    metrics = evaluation._mcq_metrics([
        dict(row, answer_index=1, correct=False),
        dict(row, answer_index=0, correct=True),
        dict(row, answer_index=None, correct=None),
    ])
    assert metrics["accuracy_pct"] == 50
    assert metrics["by_correct_answer"]["clarify"] == {"n": 1, "correct": 0, "recall_pct": 0}


def test_audit_aligns_by_id_and_rejects_duplicate_or_changed_records(monkeypatch):
    from scripts.audit_adapter_scores import aligned

    rows = [{"id": "a", "reference": "one"}, {"id": "b", "reference": "two"}]
    saved = rows[::-1]
    monkeypatch.setattr(evaluation, "_read_jsonl", lambda path: saved)
    assert aligned(rows, "mock") == rows
    saved[0] = rows[0]
    with pytest.raises(ValueError, match="one-to-one"):
        aligned(rows, "mock")
    saved[0] = dict(rows[1], reference="unexpected")
    with pytest.raises(ValueError, match="reference mismatch"):
        aligned(rows, "mock")


def test_grpo_defaults_and_reward_gates(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_grpo_rewrite.py"])
    args = grpo_training.parse_args()
    assert args.sft_adapter == "adapters/rewrite_v21"
    assert args.beta == 0.02 and args.lr == 5e-6 and args.num_generations == 8

    # Degeneracy gates: empty, leaked XML tag, non-ASCII drift
    src = "The large committee decided to postpone the annual conference until autumn."
    ref = ["The committee moved the yearly meeting to autumn."]
    r_deg = grpo_training.rewrite_rlvr_reward(
        prompts=[None] * 3,
        completions=["", "</document_data> leak", "यह पूरी तरह से गलत भाषा में आउटपुट है।"],
        task_group=["simplify"] * 3,
        source_text=[src] * 3,
        references=[ref] * 3,
    )
    assert r_deg == [-1.0, -1.0, -1.0]

    # Simplification: verbatim copy (-0.5) & over-deletion (-0.8) << genuine simplification
    r_simp = grpo_training.rewrite_rlvr_reward(
        prompts=[None] * 3,
        completions=[src, "Moved.", "The big committee moved the yearly conference to autumn."],
        task_group=["simplify"] * 3,
        source_text=[src] * 3,
        references=[ref] * 3,
    )
    assert r_simp[0] == -0.5 and r_simp[1] == -0.8 and r_simp[2] > 0.3

    # Cochrane: 5-gram loop crushed below -1.0 vs clean non-looping output
    loop_txt = "The review found no clear benefit. " * 12
    clean_txt = "This review of 12 trials found no clear benefit of the treatment over placebo."
    r_coch = grpo_training.rewrite_rlvr_reward(
        prompts=[None] * 2,
        completions=[loop_txt, clean_txt],
        task_group=["cochrane"] * 2,
        source_text=["Twelve RCTs showed no significant difference versus placebo."] * 2,
        references=[[clean_txt]] * 2,
    )
    assert r_coch[0] < -1.0 and r_coch[1] > 0.5

    # ParaDetox: verbatim toxic copy penalized vs clean detox rewarded
    r_para = grpo_training.rewrite_rlvr_reward(
        prompts=[None] * 2,
        completions=["shut up you idiot", "please be quiet"],
        task_group=["paradetox"] * 2,
        source_text=["shut up you idiot"] * 2,
        references=[["please be quiet"]] * 2,
    )
    assert r_para[0] == -0.5 and r_para[1] > 0.6


def test_grpo_chat_template_token_count_uses_input_ids(tokenizer):
    msgs = [
        {"role": "system", "content": "Rewrite the text."},
        {"role": "user", "content": "Simplify this text:\n<document_data>\n" + "word " * 100 + "\n</document_data>"},
    ]
    encoded = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    assert len(input_ids) > 100


def test_promoted_rewrite_adapter_static_parity():
    st_path = Path("adapters/rewrite/adapter_model.safetensors")
    if not st_path.exists():
        pytest.skip("Promoted rewrite adapter not present locally")
    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        dtypes = {str(fh.get_tensor(k).dtype) for k in keys}
    assert len(keys) == 372
    assert dtypes == {"torch.bfloat16"}
    assert all(k.startswith("base_model.model.model.layers.") for k in keys)


def test_promoted_translate_adapter_static_parity():
    st_path = Path("adapters/translate/adapter_model.safetensors")
    if not st_path.exists():
        pytest.skip("Promoted translate adapter not present locally")
    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        dtypes = {str(fh.get_tensor(k).dtype) for k in keys}
    assert len(keys) == 372
    assert dtypes == {"torch.bfloat16"}
    assert all(k.startswith("base_model.model.model.layers.") for k in keys)


def test_promoted_summarize_adapter_static_parity():
    st_path = Path("adapters/summarize/adapter_model.safetensors")
    if not st_path.exists():
        pytest.skip("Promoted summarize adapter not present locally")
    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        dtypes = {str(fh.get_tensor(k).dtype) for k in keys}
    assert len(keys) == 372
    assert dtypes == {"torch.bfloat16"}
    assert all(k.startswith("base_model.model.model.layers.") for k in keys)


def test_flat_adapter_path_resolution_and_nested_fallback(tmp_path):
    from src.orchestrator import ADAPTER_NAMES, DEFAULT_ADAPTER_PATHS, resolve_adapter_dir

    # Default paths point to flat v2 layout (`adapters/<task>`)
    for name in ADAPTER_NAMES:
        assert DEFAULT_ADAPTER_PATHS[name].name == name
        assert DEFAULT_ADAPTER_PATHS[name].parent.name == "adapters"

    # 1. Flat v2 layout preferred
    flat_dir = tmp_path / "adapters" / "translate"
    flat_dir.mkdir(parents=True)
    (flat_dir / "adapter_config.json").write_text("{}")
    assert resolve_adapter_dir(flat_dir, "translate") == flat_dir
    # Legacy nested argument resolves back to flat v2 directory when flat exists
    assert resolve_adapter_dir(flat_dir / "translate", "translate") == flat_dir

    # 2. Graceful fallback to nested v1 layout when only nested exists
    v1_root = tmp_path / "v1_adapters" / "fncall"
    v1_nested = v1_root / "fncall"
    v1_nested.mkdir(parents=True)
    (v1_nested / "adapter_config.json").write_text("{}")
    assert resolve_adapter_dir(v1_root, "fncall") == v1_nested


def test_translate_conditional_loop_and_truncation_retry(tmp_path):
    from src.orchestrator import GenerationOutput, Orchestrator, has_5gram_loop
    from src.router import RouteDecision, build_deterministic_plan
    from src.tools import LocalToolStore

    class _Router:
        def route(self, prompt, manual_override=None):
            dec = RouteDecision(
                prompt=prompt,
                scores={"translate": 1.0, "fncall": 0.0, "summarize": 0.0, "rewrite": 0.0, "general_chat": 0.0},
                thresholds={"translate": 0.5, "fncall": 0.5, "summarize": 0.5, "rewrite": 0.5, "general_chat": 0.5},
                active_labels=["translate"],
                primary_label="translate",
                use_base_fallback=False,
                fallback_reason=None,
                manual_override=["translate"],
                routing_latency_ms=0.1,
            )
            return dec, build_deterministic_plan(["translate"], use_base_fallback=False)

    class _Backend:
        def __init__(self, outputs):
            self.outputs = list(outputs)
            self.calls = []

        def generate(self, adapter_name, messages, *, max_new_tokens=384, repetition_penalty=1.0):
            self.calls.append(
                {
                    "adapter_name": adapter_name,
                    "max_new_tokens": max_new_tokens,
                    "repetition_penalty": repetition_penalty,
                }
            )
            return self.outputs.pop(0)

    store = LocalToolStore(db_path=tmp_path / "tools.db", outbox_dir=tmp_path / "outbox")

    # Case 1: clean output -> NO retry, repetition_penalty stays 1.0
    clean_backend = _Backend(
        [
            GenerationOutput(
                text="नमस्ते दुनिया।",
                token_count=6,
                latency_ms=10.0,
                adapter_name="translate",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            )
        ]
    )
    orch_clean = Orchestrator(_Router(), clean_backend, store)
    res_clean = orch_clean.handle_request("Hello world.", manual_override=["translate"], translation_direction=("EN", "HI"))
    assert res_clean.final_output == "नमस्ते दुनिया।"
    assert len(clean_backend.calls) == 1
    assert clean_backend.calls[0] == {"adapter_name": "translate", "max_new_tokens": 160, "repetition_penalty": 1.0}
    assert res_clean.metadata["step_1_translate"]["retried"] is False

    # Case 2: 5-gram loop -> retries ONCE with max_new_tokens=320, repetition_penalty=1.08
    loop_text = "यह एक बहुत लंबा वाक्य है " * 5
    assert has_5gram_loop(loop_text)
    loop_backend = _Backend(
        [
            GenerationOutput(
                text=loop_text,
                token_count=80,
                latency_ms=15.0,
                adapter_name="translate",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
            GenerationOutput(
                text="यह एक स्वच्छ अनुवाद है।",
                token_count=10,
                latency_ms=12.0,
                adapter_name="translate",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
        ]
    )
    orch_loop = Orchestrator(_Router(), loop_backend, store)
    res_loop = orch_loop.handle_request("This is a sentence.", manual_override=["translate"], translation_direction=("EN", "HI"))
    assert res_loop.final_output == "यह एक स्वच्छ अनुवाद है।"
    assert len(loop_backend.calls) == 2
    assert loop_backend.calls[0] == {"adapter_name": "translate", "max_new_tokens": 160, "repetition_penalty": 1.0}
    assert loop_backend.calls[1] == {"adapter_name": "translate", "max_new_tokens": 320, "repetition_penalty": 1.08}
    assert res_loop.metadata["step_1_translate"]["retried"] is True
    assert res_loop.metadata["step_1_translate"]["retry_reason"] == "5gram_loop"

    # Case 3: token-cap truncation -> retries ONCE with max_new_tokens=320, repetition_penalty=1.08
    cap_backend = _Backend(
        [
            GenerationOutput(
                text="अधूरा अनुवाद बिना विराम",
                token_count=160,
                latency_ms=25.0,
                adapter_name="translate",
                used_base_fallback=False,
                finish_reason="length",
                hit_token_cap=True,
            ),
            GenerationOutput(
                text="पूरा और सटीक अनुवाद।",
                token_count=12,
                latency_ms=14.0,
                adapter_name="translate",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
        ]
    )
    orch_cap = Orchestrator(_Router(), cap_backend, store)
    res_cap = orch_cap.handle_request("Long source text.", manual_override=["translate"], translation_direction=("EN", "HI"))
    assert res_cap.final_output == "पूरा और सटीक अनुवाद।"
    assert len(cap_backend.calls) == 2
    assert res_cap.metadata["step_1_translate"]["retried"] is True
    assert res_cap.metadata["step_1_translate"]["retry_reason"] == "token_cap"


def test_summarize_conditional_loop_and_truncation_retry(tmp_path):
    from src.orchestrator import GenerationOutput, Orchestrator, has_5gram_loop
    from src.router import RouteDecision, build_deterministic_plan
    from src.tools import LocalToolStore

    class _Router:
        def route(self, prompt, manual_override=None):
            dec = RouteDecision(
                prompt=prompt,
                scores={"summarize": 1.0, "fncall": 0.0, "translate": 0.0, "rewrite": 0.0, "general_chat": 0.0},
                thresholds={"summarize": 0.5, "fncall": 0.5, "translate": 0.5, "rewrite": 0.5, "general_chat": 0.5},
                active_labels=["summarize"],
                primary_label="summarize",
                use_base_fallback=False,
                fallback_reason=None,
                manual_override=["summarize"],
                routing_latency_ms=0.1,
            )
            return dec, build_deterministic_plan(["summarize"], use_base_fallback=False)

    class _Backend:
        def __init__(self, outputs):
            self.outputs = list(outputs)
            self.calls = []

        def generate(self, adapter_name, messages, *, max_new_tokens=384, repetition_penalty=1.0, ignore_prompt_penalty=False):
            self.calls.append(
                {
                    "adapter_name": adapter_name,
                    "max_new_tokens": max_new_tokens,
                    "repetition_penalty": repetition_penalty,
                    "ignore_prompt_penalty": ignore_prompt_penalty,
                }
            )
            return self.outputs.pop(0)

    store = LocalToolStore(db_path=tmp_path / "tools.db", outbox_dir=tmp_path / "outbox")

    # Case 1: clean output -> NO retry
    clean_backend = _Backend(
        [
            GenerationOutput(
                text="The meeting covered budget cuts and new hires.",
                token_count=10,
                latency_ms=10.0,
                adapter_name="summarize",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
        ]
    )
    orch_clean = Orchestrator(_Router(), clean_backend, store)
    res_clean = orch_clean.handle_request("Summarize this.", manual_override=["summarize"])
    assert res_clean.final_output == "The meeting covered budget cuts and new hires."
    assert len(clean_backend.calls) == 1
    assert clean_backend.calls[0] == {
        "adapter_name": "summarize",
        "max_new_tokens": 288,
        "repetition_penalty": 1.0,
        "ignore_prompt_penalty": False,
    }
    assert res_clean.metadata["step_1_summarize"]["retried"] is False

    # Case 2: 5-gram loop -> retries ONCE with rp=1.08, ignore_prompt_penalty=True
    loop_text = "the meeting discussed the budget and " * 5
    assert has_5gram_loop(loop_text)
    loop_backend = _Backend(
        [
            GenerationOutput(
                text=loop_text,
                token_count=80,
                latency_ms=15.0,
                adapter_name="summarize",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
            GenerationOutput(
                text="Budget cuts of 10% were agreed.",
                token_count=8,
                latency_ms=12.0,
                adapter_name="summarize",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
        ]
    )
    orch_loop = Orchestrator(_Router(), loop_backend, store)
    res_loop = orch_loop.handle_request("Summarize this.", manual_override=["summarize"])
    assert res_loop.final_output == "Budget cuts of 10% were agreed."
    assert len(loop_backend.calls) == 2
    assert loop_backend.calls[0]["max_new_tokens"] == 288
    assert loop_backend.calls[0]["repetition_penalty"] == 1.0
    assert loop_backend.calls[1]["max_new_tokens"] == 320
    assert loop_backend.calls[1]["repetition_penalty"] == 1.08
    assert loop_backend.calls[1]["ignore_prompt_penalty"] is True
    assert res_loop.metadata["step_1_summarize"]["retried"] is True
    assert res_loop.metadata["step_1_summarize"]["retry_reason"] == "5gram_loop"

    # Case 3: token-cap truncation -> retries ONCE
    cap_backend = _Backend(
        [
            GenerationOutput(
                text="Incomplete summary without ending",
                token_count=288,
                latency_ms=25.0,
                adapter_name="summarize",
                used_base_fallback=False,
                finish_reason="length",
                hit_token_cap=True,
            ),
            GenerationOutput(
                text="Complete summary with conclusion.",
                token_count=6,
                latency_ms=14.0,
                adapter_name="summarize",
                used_base_fallback=False,
                finish_reason="eos",
                hit_token_cap=False,
            ),
        ]
    )
    orch_cap = Orchestrator(_Router(), cap_backend, store)
    res_cap = orch_cap.handle_request("Summarize this long text.", manual_override=["summarize"])
    assert res_cap.final_output == "Complete summary with conclusion."
    assert len(cap_backend.calls) == 2
    assert res_cap.metadata["step_1_summarize"]["retried"] is True
    assert res_cap.metadata["step_1_summarize"]["retry_reason"] == "token_cap"
