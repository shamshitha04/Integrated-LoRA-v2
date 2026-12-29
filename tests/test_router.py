"""Unit tests for Milestone 8 (CPU Router & Deterministic Planner)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent

from src.router import (  # noqa: E402
    CPURouter,
    MAX_PLAN_STEPS,
    ROUTER_LABELS,
    TASK_PRIORITY_ORDER,
    apply_routing_thresholds,
    build_deterministic_plan,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def cpu_router() -> CPURouter:
    return CPURouter.from_disk()


def test_deterministic_ordering_and_max_4_steps() -> None:
    # Input in reversed/scrambled order must ALWAYS emit fixed priority: fncall -> summarize -> rewrite -> translate
    plan = build_deterministic_plan(["translate", "rewrite", "summarize", "fncall", "extra_unknown"])
    assert not plan.use_base_fallback
    assert plan.step_tasks == ["fncall", "summarize", "rewrite", "translate"]
    assert len(plan.steps) == MAX_PLAN_STEPS == 4
    assert plan.steps[0].input_source == "user_prompt"
    assert plan.steps[0].depends_on_step is None
    assert plan.steps[1].input_source == "step_1_output"
    assert plan.steps[1].depends_on_step == 1
    assert plan.steps[3].input_source == "step_3_output"
    assert plan.steps[3].depends_on_step == 3

    # Subset order preserved deterministically
    plan2 = build_deterministic_plan(["translate", "summarize"])
    assert plan2.step_tasks == ["summarize", "translate"]
    assert len(plan2.steps) == 2


def test_base_model_fallback_on_general_chat_and_low_confidence() -> None:
    thresholds = {"fncall": 0.50, "summarize": 0.38, "rewrite": 0.32, "translate": 0.52, "general_chat": 0.50}

    # Case 1: No task adapter clears threshold -> Base-Model Fallback (disable_adapter())
    act1, prim1, fb1, reason1 = apply_routing_thresholds(
        {"fncall": 0.12, "summarize": 0.15, "rewrite": 0.10, "translate": 0.08, "general_chat": 0.22},
        thresholds,
    )
    assert fb1 is True
    assert act1 == ["general_chat"] and prim1 == "general_chat"
    assert reason1 == "no_adapter_cleared_threshold"
    plan1 = build_deterministic_plan([], use_base_fallback=fb1)
    assert plan1.use_base_fallback is True
    assert plan1.step_tasks == ["base"]
    assert plan1.steps[0].use_base_fallback is True

    # Case 2: general_chat wins and dominates task scores -> Base-Model Fallback
    act2, prim2, fb2, reason2 = apply_routing_thresholds(
        {"fncall": 0.10, "summarize": 0.40, "rewrite": 0.05, "translate": 0.05, "general_chat": 0.88},
        thresholds,
    )
    assert fb2 is True
    assert act2 == ["general_chat"] and prim2 == "general_chat"
    assert reason2 == "general_chat_dominant"


def test_router_splits_zero_leakage_and_slice_coverage() -> None:
    base = ROOT / "data" / "router"
    train = _load_jsonl(base / "train.jsonl")
    val = _load_jsonl(base / "val.jsonl")
    test = _load_jsonl(base / "test.jsonl")

    tr_p = {r["prompt"].lower() for r in train}
    va_p = {r["prompt"].lower() for r in val}
    te_p = {r["prompt"].lower() for r in test}
    assert not (tr_p & va_p)
    assert not (tr_p & te_p)
    assert not (va_p & te_p)

    # Required PRD/DATASETS.md slice minimums on held-out test
    assert sum(1 for r in test if r["lang_slice"] == "hinglish") >= 100
    assert sum(1 for r in test if r["lang_slice"] == "telugu_script") >= 100
    assert sum(1 for r in test if r["is_multitask"]) >= 100
    assert sum(1 for r in test if r["category"] == "ambiguous") >= 50
    assert sum(1 for r in test if r["labels"] == ["general_chat"]) >= 80


def test_cpu_only_zero_gpu_vram_and_manual_override(cpu_router: CPURouter) -> None:
    gpu_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    # Manual override single task, multi-task scrambled, and base fallback
    dec_ov, plan_ov = cpu_router.route("Hello there", manual_override=["translate", "summarize"])
    assert dec_ov.manual_override == ["translate", "summarize"]
    assert plan_ov.step_tasks == ["summarize", "translate"]
    assert not dec_ov.use_base_fallback

    dec_base, plan_base = cpu_router.route("Remind me tomorrow", manual_override="base")
    assert dec_base.use_base_fallback is True
    assert plan_base.step_tasks == ["base"]

    # Live CPU routing smoke checks across English, Hinglish, Telugu-script, multi-task, and general_chat
    cases = [
        ("Set a reminder for my dentist visit on Friday at 3 PM.", ["fncall"]),
        ("Why is the ocean salty?", ["base"]),
        ("Yaar is email ka short summary nikal do aur Hindi mein translate kar do: We delayed the release to Monday.", ["summarize", "translate"]),
        ("నా ప్రాజెక్ట్ నోట్స్ వెతికి, సారాంశం తీసి, ప్రొఫెషనల్ టోన్‌లో మార్చి, ఇంగ్లీష్‌లోకి అనువదించు.", ["fncall", "summarize", "rewrite", "translate"]),
        ("భూకంపాలు ఎలా సంభవిస్తాయి?", ["base"]),
        ("why did you respod with same message ?", ["base"]),
    ]
    for prompt, expected_steps in cases:
        dec, plan = cpu_router.route(prompt)
        assert set(dec.scores.keys()) == set(ROUTER_LABELS)
        assert dec.routing_latency_ms > 0.0
        assert plan.step_tasks == expected_steps, f"Prompt={prompt!r} got {plan.step_tasks} scores={dec.scores}"

    gpu_after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    assert gpu_before == 0 and gpu_after == 0, f"Router must allocate 0 GPU VRAM! got {gpu_before}->{gpu_after}"
