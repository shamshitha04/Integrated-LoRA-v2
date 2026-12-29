"""Tests for adapters between published cases, Qwen XML, and BFCL's offline AST checker."""

import json

import pytest

from scripts import eval_fncall_external as suite
from scripts import score_fncall_external as scoring


def example():
    return {
        "id": "simple_python_0",
        "question": [[{"role": "user", "content": "Find item 001."}]],
        "function": [
            {
                "name": "catalog.find",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "id": {"type": "string"},
                        "count": {"type": "integer"},
                        "active": {"type": "boolean"},
                        "coords": {"type": "tuple", "items": {"type": "float"}},
                        "type": {"type": "string", "default": "standard"},
                    },
                    "required": ["id"],
                },
            }
        ],
        "ground_truth": [{"catalog.find": {"id": ["001"]}}],
    }


def xml(**args):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function=catalog.find>\n{body}</function>\n</tool_call>"


def test_native_schema_preserves_names_defaults_and_excludes_gold():
    row = example()
    prompt = suite.prompt_row(row)
    assert set(prompt) == {"messages", "tools"}
    fn = prompt["tools"][0]["function"]
    assert fn["name"] == "catalog.find"
    props = fn["parameters"]["properties"]
    assert props["type"]["default"] == "standard"
    assert props["coords"] == {"type": "array", "items": {"type": "number"}}
    assert row["function"][0]["parameters"]["type"] == "dict"
    assert set(suite.prompt_row({"question": "q", "tools": [], "answers": {}})) == {"question", "tools"}


def test_typed_native_parallel_calls():
    tools = suite.prompt_row(example())["tools"]
    raw = "Looking up both.\n" + xml(id="001", count=2, active=True, coords="[0.2, 0.4]") + "\n" + xml(id="0")
    assert scoring.parse(raw, tools) == (
        "call",
        [
            {"catalog.find": {"id": "001", "count": 2, "active": True, "coords": [0.2, 0.4]}},
            {"catalog.find": {"id": "0"}},
        ],
    )


@pytest.mark.parametrize(
    "prediction",
    [
        "",
        xml(id="001")[:-1],
        xml(id="001") + "done",
        '{"name":"catalog.find"}',
        xml(id="001", count=2).replace("parameter=count", "parameter=id"),
    ],
)
def test_malformed_is_never_credited_as_abstention(prediction):
    result = scoring.score_row(
        example(), {"prediction": prediction, "hit_token_cap": False}, "irrelevance", None
    )
    assert result["state"] == "invalid"
    assert not result["success"]


def test_no_call_and_token_cap():
    out = {"prediction": "I need a location.", "hit_token_cap": False}
    assert scoring.score_row(example(), out, "irrelevance", None)["success"]
    out["hit_token_cap"] = True
    assert not scoring.score_row(example(), out, "irrelevance", None)["success"]


def test_wrong_arguments_fail_even_with_right_name():
    def check(functions, calls, answers, category):
        assert calls == [{"catalog.find": {"id": "002"}}]
        return {"valid": False, "error_type": "value_error:string"}

    row = scoring.score_row(
        example(), {"prediction": xml(id="002"), "hit_token_cap": False}, "simple_python", check
    )
    assert row["names_match"] and not row["success"]


def test_matched_source_needs_all_three_actions():
    row = dict(
        suite.prompt_row(example()),
        id="a",
        source_id="doc",
        question="q",
        answers={"tool_call": json.dumps({"name": "catalog.find"})},
    )
    scored = []
    for label in ("tool_call", "cannot_answer", "request_for_info"):
        pred = "Please clarify." if label == "request_for_info" else xml(id="001")
        scored.append(
            scoring.score_row(
                dict(row, correct_answer=label), {"prediction": pred, "hit_token_cap": False}, suite.W2C, None
            )
        )
    result = scoring.summarize(scored, suite.W2C)
    assert result["all_three"] == 0
    assert result["by_label"]["request_for_info"]["hits"] == 1
    assert result["by_label"]["cannot_answer"]["hits"] == 0


def test_repeated_call_normalizes_tool_names():
    def check(functions, calls, answers, category):
        return {"valid": calls[0]["catalog.find"]["id"] == "001"}

    assert scoring.repeated_calls([example()], {"catalog_find": [{"id": "001"}]}, check) == [
        "simple_python_0"
    ]
    assert not scoring.repeated_calls([example()], {"catalog_find": [{"id": "002"}]}, check)


def test_paired_bootstrap_keeps_direction_and_equal_category_weights():
    intervals = scoring.paired_intervals(
        {
            "one": {"a": [2, 2, 0], "b": [1, 1, 0]},
            "two": {"c": [1, 0, -1]},
        },
        draws=20,
    )
    assert intervals["macro"] == {"vs_base": [50, 50], "vs_base_2b": [-50, -50]}
