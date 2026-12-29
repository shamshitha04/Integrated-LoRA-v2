"""Unit tests for M3 Local Tool Registry (`src/tools.py`)."""

from __future__ import annotations

import json

import pytest

from src.tools import (
    ALLOWLISTED_TOOLS,
    TOOL_REGISTRY,
    export_tool_schemas,
    get_tool_spec,
    is_write_tool,
    requires_confirmation,
    validate_fncall_output,
    validate_tool_call,
)


def test_registry_allowlist_and_read_write_separation() -> None:
    assert set(ALLOWLISTED_TOOLS) == {
        "list_reminders",
        "query_notes_db",
        "create_reminder",
        "draft_email",
    }
    assert len(TOOL_REGISTRY) == 4

    # Read-only tools run without confirmation
    for tool_name in ("list_reminders", "query_notes_db"):
        assert is_write_tool(tool_name) is False
        assert requires_confirmation(tool_name) is False
        assert get_tool_spec(tool_name).access_mode == "read"

    # Write tools strictly require explicit user confirmation
    for tool_name in ("create_reminder", "draft_email"):
        assert is_write_tool(tool_name) is True
        assert requires_confirmation(tool_name) is True
        assert get_tool_spec(tool_name).access_mode == "write"


def test_registry_is_immutable() -> None:
    with pytest.raises(TypeError):
        TOOL_REGISTRY["send_email"] = TOOL_REGISTRY["draft_email"]  # type: ignore[index]


def test_export_tool_schemas_json_roundtrip() -> None:
    schemas = export_tool_schemas()
    assert len(schemas) == 4
    dumped = json.dumps(schemas)
    loaded = json.loads(dumped)
    names = {item["name"] for item in loaded}
    assert names == set(ALLOWLISTED_TOOLS)
    for item in loaded:
        assert item["access_mode"] in {"read", "write"}
        assert isinstance(item["requires_confirmation"], bool)
        assert item["parameters"]["type"] == "object"
        assert item["parameters"].get("additionalProperties") is False


def test_valid_list_reminders_minimal_and_full() -> None:
    res_min = validate_tool_call("list_reminders", {})
    assert res_min.ok is True
    assert res_min.requires_confirmation is False
    assert res_min.arguments == {
        "status": "pending",
        "date_from": None,
        "date_to": None,
        "limit": 20,
    }

    res_full = validate_tool_call(
        "list_reminders",
        {
            "status": "all",
            "date_from": "2026-12-11",
            "date_to": "2026-12-31T23:59:00",
            "limit": 5,
        },
    )
    assert res_full.ok is True
    assert res_full.arguments["limit"] == 5


def test_list_reminders_rejects_inverted_dates_and_bad_limit() -> None:
    res_dates = validate_tool_call(
        "list_reminders",
        {"date_from": "2026-12-20", "date_to": "2026-12-10"},
    )
    assert res_dates.ok is False
    assert any("date_from" in e for e in res_dates.errors)

    res_bool = validate_tool_call("list_reminders", {"limit": True})
    assert res_bool.ok is False

    res_bounds = validate_tool_call("list_reminders", {"limit": 0})
    assert res_bounds.ok is False


def test_valid_query_notes_db_and_rejections() -> None:
    res = validate_tool_call(
        "query_notes_db",
        {"query": "  quarterly budget  ", "tag": "finance", "limit": 5},
    )
    assert res.ok is True
    assert res.requires_confirmation is False
    assert res.arguments == {"query": "quarterly budget", "tag": "finance", "limit": 5}

    # Missing required query or whitespace-only query
    assert validate_tool_call("query_notes_db", {}).ok is False
    assert validate_tool_call("query_notes_db", {"query": "   "}).ok is False
    # Reject arbitrary SQL or extra properties
    res_extra = validate_tool_call(
        "query_notes_db",
        {"query": "budget", "sql": "SELECT * FROM notes"},
    )
    assert res_extra.ok is False
    assert any("sql" in e for e in res_extra.errors)


def test_valid_create_reminder_and_rejections() -> None:
    res = validate_tool_call(
        "create_reminder",
        {
            "title": "Submit M3 report",
            "due_datetime": "2026-12-12T09:30:00",
            "notes": "Include pytest output",
            "priority": "high",
        },
    )
    assert res.ok is True
    assert res.requires_confirmation is True
    assert res.arguments["priority"] == "high"

    # Reject vague non-ISO date strings and invalid calendar dates
    assert validate_tool_call(
        "create_reminder", {"title": "Call mom", "due_datetime": "tomorrow at 9am"}
    ).ok is False
    assert validate_tool_call(
        "create_reminder", {"title": "Call mom", "due_datetime": "2026-02-30T10:00"}
    ).ok is False
    # Missing title
    assert validate_tool_call(
        "create_reminder", {"due_datetime": "2026-12-12T09:00"}
    ).ok is False


def test_valid_draft_email_and_rejections() -> None:
    res = validate_tool_call(
        "draft_email",
        {
            "to": ["alice@example.com"],
            "cc": ["bob@example.org"],
            "subject": "Project update",
            "body": "Milestone 3 schemas are ready for review.",
            "tone": "professional",
        },
    )
    assert res.ok is True
    assert res.requires_confirmation is True
    assert res.arguments["to"] == ["alice@example.com"]

    # Invalid recipient email, header-injection newline in subject, extra send/path params
    assert validate_tool_call(
        "draft_email",
        {"to": ["not-an-email"], "subject": "Hi", "body": "Body"},
    ).ok is False
    assert validate_tool_call(
        "draft_email",
        {"to": ["a@b.com"], "subject": "Hi\nBcc: evil@x.com", "body": "Body"},
    ).ok is False
    assert validate_tool_call(
        "draft_email",
        {
            "to": ["a@b.com"],
            "subject": "Hi",
            "body": "Body",
            "send_immediately": True,
        },
    ).ok is False
    assert validate_tool_call(
        "draft_email",
        {
            "to": ["a@b.com"],
            "subject": "Hi",
            "body": "Body",
            "outbox_path": "/etc/passwd",
        },
    ).ok is False


@pytest.mark.parametrize(
    "unknown_tool",
    ["send_email", "delete_reminder", "run_sql", "execute_shell", ""],
)
def test_unknown_and_non_allowlisted_tools_rejected(unknown_tool: str) -> None:
    res = validate_tool_call(unknown_tool, {})
    assert res.ok is False
    assert any("not allowlisted" in e for e in res.errors)
    with pytest.raises(KeyError):
        get_tool_spec(unknown_tool)


def test_malformed_json_string_arguments_rejected() -> None:
    res = validate_tool_call("query_notes_db", '{"query": "broken json')
    assert res.ok is False
    assert any("malformed JSON" in e for e in res.errors)

    res_non_dict = validate_tool_call("query_notes_db", '["not", "an", "object"]')
    assert res_non_dict.ok is False
    assert any("expected a JSON object" in e for e in res_non_dict.errors)

    # Valid JSON string arguments are accepted and normalized to dict
    res_ok = validate_tool_call("query_notes_db", '{"query": "meeting"}')
    assert res_ok.ok is True
    assert res_ok.arguments == {"query": "meeting", "tag": None, "limit": 10}


def test_fncall_envelope_modes_tool_call_clarify_no_tool() -> None:
    tc = validate_fncall_output(
        json.dumps(
            {
                "action": "tool_call",
                "tool_name": "create_reminder",
                "arguments": {"title": "Dentist", "due_datetime": "2026-12-15T15:00"},
            }
        )
    )
    assert tc.ok is True
    assert tc.action == "tool_call"
    assert tc.requires_confirmation is True

    cl = validate_fncall_output(
        {"action": "clarify", "question": "What date and time should I set the reminder for?"}
    )
    assert cl.ok is True
    assert cl.action == "clarify"
    assert cl.requires_confirmation is False

    nt = validate_fncall_output({"action": "no_tool", "reason": "General knowledge question."})
    assert nt.ok is True
    assert nt.action == "no_tool"
    assert nt.requires_confirmation is False

    # Invalid combinations rejected
    assert validate_fncall_output({"action": "clarify"}).ok is False
    assert validate_fncall_output(
        {"action": "no_tool", "tool_name": "list_reminders", "arguments": {}}
    ).ok is False
    assert validate_fncall_output("{not valid json").ok is False
    assert validate_fncall_output(
        {"action": "tool_call", "tool_name": "send_email", "arguments": {}}
    ).ok is False


def test_native_qwen_tool_call_parsing_and_validation() -> None:
    from src.tools import export_openai_tool_schemas

    schemas = export_openai_tool_schemas(include_ask_user=True)
    names = [s["function"]["name"] for s in schemas]
    assert names == ["list_reminders", "query_notes_db", "create_reminder", "draft_email", "ask_user"]

    # Valid read-only tool call with integer coercion
    tc_read = validate_fncall_output(
        "<tool_call>\n<function=list_reminders>\n<parameter=status>pending</parameter>\n"
        "<parameter=limit>5</parameter>\n</function>\n</tool_call>",
        allow_native_qwen=True,
    )
    assert tc_read.ok is True
    assert tc_read.action == "tool_call"
    assert tc_read.tool_name == "list_reminders"
    assert tc_read.arguments["limit"] == 5
    assert tc_read.requires_confirmation is False

    # Valid write tool call with array JSON coercion
    tc_write = validate_fncall_output(
        '<tool_call>\n<function=draft_email>\n<parameter=to>["a@example.com"]</parameter>\n'
        "<parameter=subject>Status</parameter>\n<parameter=body>All set.</parameter>\n"
        "</function>\n</tool_call>",
        allow_native_qwen=True,
    )
    assert tc_write.ok is True
    assert tc_write.action == "tool_call"
    assert tc_write.requires_confirmation is True
    assert tc_write.arguments["to"] == ["a@example.com"]

    # ask_user -> clarify
    cl = validate_fncall_output(
        "<tool_call>\n<function=ask_user>\n"
        "<parameter=question>What date and time should I use?</parameter>\n"
        "</function>\n</tool_call>",
        allow_native_qwen=True,
    )
    assert cl.ok is True
    assert cl.action == "clarify"
    assert "date and time" in (cl.question or "")

    # Plain natural-language text -> no_tool
    nt = validate_fncall_output("Rabindranath Tagore wrote Jana Gana Mana.", allow_native_qwen=True)
    assert nt.ok is True
    assert nt.action == "no_tool"

    # Unallowlisted tool, bool-for-int, malformed/incomplete tag, and multi-call all rejected
    assert validate_fncall_output(
        "<tool_call>\n<function=send_email>\n<parameter=to>a@b.com</parameter>\n</function>\n</tool_call>",
        allow_native_qwen=True,
    ).ok is False
    assert validate_fncall_output(
        "<tool_call>\n<function=list_reminders>\n<parameter=limit>true</parameter>\n</function>\n</tool_call>",
        allow_native_qwen=True,
    ).ok is False
    assert validate_fncall_output(
        "<tool_call>\n<function=list_reminders>\n<parameter=status>pending",
        allow_native_qwen=True,
    ).ok is False
    assert validate_fncall_output(
        "<tool_call>\n<function=list_reminders>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=list_reminders>\n</function>\n</tool_call>",
        allow_native_qwen=True,
    ).ok is False
