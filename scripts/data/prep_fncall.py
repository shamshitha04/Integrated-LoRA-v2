#!/usr/bin/env python3
"""Modular v2 `fncall` adapter data preparation using Qwen3.5 native tool calling.

Writes only two locations:
  data/v2/fncall/{train,val,test_when2call_mcq,test_local_tools}.jsonl
  configs/splits/fncall_v2_splits.json

Every emitted row carries `id`, `source`, `domain`, `tools` (OpenAI-style function
schemas), `messages` (native `tool_calls` for invocations, plain `content` for direct
answers / abstentions) and `expected_action` in {"tool_call", "clarify", "direct_answer"}.

Verified target format (Qwen/Qwen3.5-0.8B tokenizer, `.hf_cache`):

  apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=False)

renders the `tools` list inside a `<tools>` block of the system turn, and an assistant
turn holding `{"tool_calls": [{"type": "function", "function": {"name": ..., "arguments": {...}}}]}`
as `<tool_call>\\n<function=...>\\n<parameter=...>\\nvalue\\n</parameter>\\n</function>\\n</tool_call>`.
Tool responses render as `<tool_response>...</tool_response>` in a `role: "tool"` turn, so
multi-turn examples use that role rather than fabricating assistant prose.

Sources
  nvidia/When2Call                      cc-by-4.0  train SFT + preference rows, plus the
                                                   frozen When2Call MCQ benchmark verbatim
  Team-ACE/ToolACE                      apache-2.0 pythonic `Name(k="v")` call strings
  argilla/apigen-function-calling       cc-by-4.0  flat parameter dicts per tool
  Salesforce/xlam-function-calling-60k  gated      auto-gated; 403 is recorded and skipped
  glaiveai/glaive-function-calling-v2   apache-2.0 capped at <= 15% of training rows
  local                                 n/a        hand-authored natural rows over the four
                                                   allowlisted `src/tools.py` tools plus a
                                                   registered fifth `ask_user` clarify tool

Usage
  .venv/bin/python scripts/data/prep_fncall.py [--seed 42] [--max-seq-len 2048]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "v2" / "fncall"
MANIFEST_PATH = ROOT / "configs" / "splits" / "fncall_v2_splits.json"
CACHE_DIR = ROOT / ".hf_cache"
TOKENIZER_ID = "Qwen/Qwen3.5-0.8B"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools import export_tool_schemas, validate_tool_call  # noqa: E402

WHEN2CALL_REPO = "nvidia/When2Call"
TOOLACE_REPO = "Team-ACE/ToolACE"
APIGEN_REPO = "argilla/apigen-function-calling"
XLAM_REPO = "Salesforce/xlam-function-calling-60k"
GLAIVE_REPO = "glaiveai/glaive-function-calling-v2"
LOCAL_SOURCE = "local"

SOURCE_LICENSES = {
    WHEN2CALL_REPO: "cc-by-4.0",
    TOOLACE_REPO: "apache-2.0",
    APIGEN_REPO: "cc-by-4.0",
    XLAM_REPO: "cc-by-4.0",
    GLAIVE_REPO: "apache-2.0",
    LOCAL_SOURCE: "project-local (hand-authored)",
}

# Training caps keep a Colab L4 3-epoch run fast while staying source-balanced.
TRAIN_CAPS = {
    WHEN2CALL_REPO: 9000,
    TOOLACE_REPO: 8000,
    APIGEN_REPO: 4500,
    GLAIVE_REPO: 3000,
    LOCAL_SOURCE: 620,
}
# Upper bound on how many raw rows are pulled per source before token filtering.
INGEST_LIMITS = {
    WHEN2CALL_REPO: 8000,
    TOOLACE_REPO: 11300,
    APIGEN_REPO: 7000,
    GLAIVE_REPO: 8000,
}
VAL_HASH_PCT = 6  # percentage of hash-assigned rows routed to `val`
# Local rows are split per domain so every tool and both non-call actions reach the test file.
LOCAL_TEST_PCT = 15
LOCAL_VAL_PCT = 12

ACTION_TOOL_CALL = "tool_call"
ACTION_CLARIFY = "clarify"
ACTION_DIRECT = "direct_answer"

TOOL_RESPONSE_MAX_CHARS = 800
FUNCTION_DESCRIPTION_MAX_CHARS = 400

_WS_RE = re.compile(r"[ \t\u00a0]+")
_NL_RE = re.compile(r"\n{3,}")
_SAFE_NAME_RE = re.compile(r"[^0-9A-Za-z_]+")


def _log(msg: str) -> None:
    print(msg, flush=True)


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# =============================================================================
# Text hygiene
# =============================================================================


def _norm_prompt(text: str) -> str:
    """Exact-match dedup key: lowercased, whitespace-collapsed, stripped."""
    return " ".join((text or "").split()).strip().lower()


def _clean_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    out = _WS_RE.sub(" ", out)
    out = _NL_RE.sub("\n\n", out)
    return out.strip()


def _prompt_key(messages: list[dict[str, Any]]) -> str:
    """Dedup/leakage key built from every user turn of the conversation."""
    parts = [
        _norm_prompt(m.get("content") or "")
        for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    return " || ".join(p for p in parts if p)


# =============================================================================
# OpenAI-style tool schema normalization
# =============================================================================

_PY_TYPES = {
    "str": "string",
    "string": "string",
    "text": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "dict": "object",
    "object": "object",
    "map": "object",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "null": "null",
    "none": "null",
}

_SCHEMA_DROP_KEYS = {"title", "additionalProperties", "$defs", "definitions", "default", "$schema"}


def _json_type(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    key = value.strip().lower()
    key = re.sub(r",?\s*(optional|required)$", "", key)
    if key.endswith("[]"):
        return "array"
    return _PY_TYPES.get(key, value)


def _normalize_schema_node(node: Any) -> Any:
    """Compact a JSON-Schema fragment: drop Pydantic boilerplate, map pythonic type names."""
    if isinstance(node, list):
        return [_normalize_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _SCHEMA_DROP_KEYS:
            continue
        if key == "anyOf" and isinstance(value, list):
            non_null = [
                item for item in value if not (isinstance(item, dict) and item.get("type") == "null")
            ]
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                for inner_key, inner_value in _normalize_schema_node(non_null[0]).items():
                    out.setdefault(inner_key, inner_value)
                continue
            out[key] = _normalize_schema_node(value)
            continue
        if key == "type":
            out[key] = _json_type(value)
            continue
        if key in {"properties", "items"}:
            out[key] = _normalize_schema_node(value)
            continue
        out[key] = value
    if "properties" in out and "type" not in out:
        out["type"] = "object"
    return out


def _normalize_parameters(params: Any) -> dict[str, Any]:
    """Normalize any published parameter blob into `{"type": "object", "properties": {...}}`."""
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except json.JSONDecodeError:
            params = {}
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}}
    if "properties" in params and isinstance(params["properties"], dict):
        normalized = _normalize_schema_node(params)
        normalized.setdefault("type", "object")
        return normalized
    if params and all(isinstance(value, dict) for value in params.values()):
        # apigen publishes a bare property map with no `properties` wrapper.
        return {"type": "object", "properties": _normalize_schema_node(params)}
    return {"type": "object", "properties": {}}


def _sanitize_tool_name(name: Any) -> str:
    """Map any published tool identifier onto a stable `[0-9A-Za-z_]` function name."""
    cleaned = _SAFE_NAME_RE.sub("_", str(name or "").strip()).strip("_")
    cleaned = re.sub(r"_{2,}", "_", cleaned)
    if not cleaned:
        cleaned = "function"
    if cleaned[0].isdigit():
        cleaned = f"fn_{cleaned}"
    return cleaned


def _normalize_tool(raw: Any, rename: bool = True) -> dict[str, Any] | None:
    """Convert any published tool description into an OpenAI function schema.

    `rename=False` keeps the published tool name verbatim, which the frozen When2Call MCQ
    benchmark needs so its option text and the rendered prompt share one identifier.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    if not isinstance(fn, dict):
        return None
    name = fn.get("name") or fn.get("function_name")
    if not name:
        return None
    description = _clean_text(fn.get("description") or fn.get("summary") or "")
    if len(description) > FUNCTION_DESCRIPTION_MAX_CHARS:
        description = description[:FUNCTION_DESCRIPTION_MAX_CHARS].rstrip() + "..."
    return {
        "type": "function",
        "function": {
            "name": _sanitize_tool_name(name) if rename else str(name).strip(),
            "description": description,
            "parameters": _normalize_parameters(fn.get("parameters") or fn.get("input_schema")),
        },
    }


def _to_openai_tools(raw: Any, rename: bool = True) -> list[dict[str, Any]]:
    """Normalize any published tool container (list, JSON string, single dict) to a schema list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        tool = _normalize_tool(item, rename=rename)
        if tool is None:
            continue
        name = tool["function"]["name"]
        if name in seen:
            continue
        seen.add(name)
        tools.append(tool)
    return tools


# =============================================================================
# Tool-call string parsers (ToolACE pythonic, glaive <functioncall>, When2Call <TOOLCALL>)
# =============================================================================


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on `sep` while ignoring separators inside quotes or brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False
    for ch in text:
        if quote is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
            continue
        if ch in ")]}":
            depth -= 1
            buf.append(ch)
            continue
        if ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _literal(value: str) -> Any:
    text = value.strip()
    if not text:
        return ""
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    for loader in (ast.literal_eval, json.loads):
        try:
            return loader(text)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return text.strip("\"'")


_TOOLACE_CALL_RE = re.compile(r"^(?P<name>[^()]+)\((?P<args>.*)\)$", re.DOTALL)


def _parse_pythonic_calls(text: str) -> list[dict[str, Any]] | None:
    """Parse ToolACE's `[Tool Name(arg1="x", arg2=1), Other(...)]` call notation."""
    text = (text or "").strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    body = text[1:-1].strip()
    if not body:
        return None
    calls: list[dict[str, Any]] = []
    for chunk in _split_top_level(body, ","):
        match = _TOOLACE_CALL_RE.match(chunk)
        if match is None:
            return None
        name = match.group("name").strip()
        arguments: dict[str, Any] = {}
        raw_args = match.group("args").strip()
        for piece in _split_top_level(raw_args, ",") if raw_args else []:
            if "=" not in piece:
                return None
            key, value = piece.split("=", 1)
            arguments[key.strip().strip("\"'")] = _literal(value)
        calls.append({"name": name, "arguments": arguments})
    return calls or None


def _coerce_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(value)
            except (json.JSONDecodeError, ValueError, SyntaxError):
                continue
            return parsed if isinstance(parsed, dict) else {"_raw": parsed}
        return {"_raw": value}
    return {}


_GLAIVE_FC_RE = re.compile(r"<functioncall>", re.IGNORECASE)


def _balanced_object_end(text: str, start: int) -> int:
    """Return the index just past the `{...}` object starting at `start`, or -1."""
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(start, len(text)):
        ch = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return -1


def _load_loose_object(chunk: str) -> Any:
    """Load a `{...}` payload that may be JSON or a Python-literal dict (glaive uses both)."""
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(chunk)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return None


def _parse_functioncall_blocks(text: str) -> list[dict[str, Any]] | None:
    """Parse glaive's `<functioncall> {"name": ..., "arguments": ...}` blocks.

    Glaive wraps `arguments` in single quotes (`'{"country": "US"}'`), so the payload is
    not always valid JSON and needs a literal-eval fallback.
    """
    if not text or "<functioncall>" not in text.lower():
        return None
    calls: list[dict[str, Any]] = []
    position = 0
    while True:
        match = _GLAIVE_FC_RE.search(text, position)
        if match is None:
            break
        cursor = match.end()
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            position = match.end()
            continue
        end = _balanced_object_end(text, cursor)
        if end < 0:
            position = match.end()
            continue
        payload = _load_loose_object(text[cursor:end])
        position = end
        if isinstance(payload, dict) and payload.get("name"):
            calls.append(
                {
                    "name": str(payload["name"]),
                    "arguments": _coerce_arguments(payload.get("arguments", {})),
                }
            )
    return calls or None


_TOOLCALL_TAG_RE = re.compile(r"<TOOLCALL>(.*?)</TOOLCALL>", re.DOTALL | re.IGNORECASE)


def _parse_toolcall_tag(text: str) -> list[dict[str, Any]] | None:
    """Parse When2Call's `<TOOLCALL>[{"name": ..., "arguments": {...}}]</TOOLCALL>` payload."""
    match = _TOOLCALL_TAG_RE.search(text or "")
    if match is None:
        return None
    try:
        payload = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return None
    calls: list[dict[str, Any]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("name"):
            calls.append(
                {
                    "name": str(item["name"]),
                    "arguments": _coerce_arguments(item.get("arguments", {})),
                }
            )
    return calls or None


def _assistant_message(calls: list[dict[str, Any]] | None, content: str = "") -> dict[str, Any]:
    """Build an assistant turn in native form: `tool_calls` when invoking, else plain content."""
    if calls:
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": _sanitize_tool_name(call["name"]),
                        "arguments": _coerce_arguments(call.get("arguments")),
                    },
                }
                for call in calls
            ],
        }
    return {"role": "assistant", "content": content}


# =============================================================================
# Token measurement
# =============================================================================


def _render(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "enable_thinking": False}
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def _token_count(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int | None:
    try:
        text = _render(tokenizer, messages, tools)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    except Exception:  # noqa: BLE001 - malformed rows are recorded, never fatal
        return None


# =============================================================================
# Local tool registry: four allowlisted `src/tools.py` tools plus `ask_user`
# =============================================================================

ASK_USER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the user one clarifying question when a required argument for a tool is "
            "missing or ambiguous. Use instead of guessing argument values."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "One specific question for the user."},
            },
            "required": ["question"],
        },
    },
}


def _local_tool_schemas() -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for spec in export_tool_schemas():
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": _normalize_parameters(spec["parameters"]),
                },
            }
        )
    schemas.append(ASK_USER_TOOL)
    return schemas


LOCAL_SYSTEM_DATE = "Today is Tuesday, 2026-12-15 (UTC)."

REMINDER_ITEMS: tuple[dict[str, str], ...] = (
    {"task": "submit the Q4 architecture review", "title": "Submit Q4 architecture review", "when": "tomorrow at 9:30am", "due": "2026-12-16T09:30:00"},
    {"task": "call the dentist about the crown", "title": "Call dentist about crown", "when": "on 2026-12-18 at 11:00", "due": "2026-12-18T11:00:00"},
    {"task": "pay the electricity bill", "title": "Pay electricity bill", "when": "this Friday at 6pm", "due": "2026-12-18T18:00:00"},
    {"task": "review Priya's SSE disconnect tests PR", "title": "Review Priya's SSE disconnect tests PR", "when": "tomorrow morning at 8", "due": "2026-12-16T08:00:00"},
    {"task": "renew the cloud sandbox keys", "title": "Renew cloud sandbox keys", "when": "on 2026-12-20 at 15:30", "due": "2026-12-20T15:30:00"},
    {"task": "send the quarterly forecast deck to finance", "title": "Send quarterly forecast deck to finance", "when": "tomorrow at 17:00", "due": "2026-12-16T17:00:00"},
    {"task": "book the Hyderabad hotel for the offsite", "title": "Book Hyderabad hotel for offsite", "when": "next Monday at 10am", "due": "2026-12-21T10:00:00"},
    {"task": "water the balcony plants", "title": "Water balcony plants", "when": "tonight at 8pm", "due": "2026-12-15T20:00:00"},
    {"task": "pick up the dry cleaning", "title": "Pick up dry cleaning", "when": "on Saturday at noon", "due": "2026-12-19T12:00:00"},
    {"task": "submit the GPU rental expense report", "title": "Submit GPU rental expense report", "when": "2026-12-17 at 09:15", "due": "2026-12-17T09:15:00"},
    {"task": "call Rohan about the adapter benchmark numbers", "title": "Call Rohan about adapter benchmark numbers", "when": "tomorrow at 2pm", "due": "2026-12-16T14:00:00"},
    {"task": "archive the December experiment logs", "title": "Archive December experiment logs", "when": "on 2026-12-31 at 23:00", "due": "2026-12-31T23:00:00"},
    {"task": "finish the RAGAS eval write-up", "title": "Finish RAGAS eval write-up", "when": "this evening at 7", "due": "2026-12-15T19:00:00"},
    {"task": "email the landlord about the leaking tap", "title": "Email landlord about leaking tap", "when": "tomorrow at 10:15", "due": "2026-12-16T10:15:00"},
    {"task": "prepare slides for the Friday sprint demo", "title": "Prepare slides for Friday sprint demo", "when": "Thursday at 16:00", "due": "2026-12-17T16:00:00"},
    {"task": "back up the LoRA adapters to the external drive", "title": "Back up LoRA adapters to external drive", "when": "on 2026-12-22 at 21:00", "due": "2026-12-22T21:00:00"},
    {"task": "refill the printer toner", "title": "Refill printer toner", "when": "on 2026-12-19 at 10:00", "due": "2026-12-19T10:00:00"},
    {"task": "review the RAGAS eval results with Karan", "title": "Review RAGAS eval results with Karan", "when": "Wednesday at 11:30", "due": "2026-12-16T11:30:00"},
    {"task": "submit the conference talk proposal", "title": "Submit conference talk proposal", "when": "on 2026-12-20 at 20:00", "due": "2026-12-20T20:00:00"},
    {"task": "take the car for servicing", "title": "Take car for servicing", "when": "next Tuesday at 8:30", "due": "2026-12-22T08:30:00"},
    {"task": "send Priya the adapter swap latency numbers", "title": "Send Priya adapter swap latency numbers", "when": "tomorrow at noon", "due": "2026-12-16T12:00:00"},
    {"task": "cancel the unused cloud subscription", "title": "Cancel unused cloud subscription", "when": "on 2026-12-28 at 10:30", "due": "2026-12-28T10:30:00"},
    {"task": "do the physiotherapy exercises", "title": "Do physiotherapy exercises", "when": "tonight at 9", "due": "2026-12-15T21:00:00"},
    {"task": "check the furnace filter", "title": "Check furnace filter", "when": "on 2027-01-02 at 09:00", "due": "2027-01-02T09:00:00"},
)

REMINDER_PATTERNS: tuple[str, ...] = (
    "remind me to {task} {when}.{prio}",
    "can you set a reminder for me to {task} {when}?{prio}",
    "I need a reminder to {task} {when}, please.{prio}",
    "don't let me forget: {task} {when}.{prio}",
    "add a reminder - {task}, {when}.{prio}",
    "set an alert for {task} {when}{prio}",
    "put a reminder to {task} in my list {when}.{prio}",
    "{when} I have to {task} - nudge me about it.{prio}",
    "jot this down for me: {task} {when}.{prio}",
    "please remind me {when} to {task}.{prio}",
    "reminder for {when}: {task}.{prio}",
    "could you nudge me about this {when} - {task}?{prio}",
)

REMINDER_PRIORITIES: tuple[tuple[str, str | None], ...] = (
    ("", None),
    (" Mark it high priority.", "high"),
    (" High priority, please.", "high"),
    ("", None),
    (" Set priority to low.", "low"),
    ("", None),
    (" Make it medium priority.", "medium"),
)

LIST_FILTERS: tuple[dict[str, Any], ...] = (
    {"label": "today", "phrase": "today", "args": {"date_from": "2026-12-15", "date_to": "2026-12-15"}},
    {"label": "tomorrow", "phrase": "tomorrow", "args": {"date_from": "2026-12-16", "date_to": "2026-12-16"}},
    {"label": "this_week", "phrase": "this week", "args": {"date_from": "2026-12-15", "date_to": "2026-12-21"}},
    {"label": "next_7_days", "phrase": "over the next 7 days", "args": {"date_from": "2026-12-15", "date_to": "2026-12-22"}},
    {"label": "this_month", "phrase": "this month", "args": {"date_from": "2026-12-01", "date_to": "2026-12-31"}},
    {"label": "any", "phrase": "", "args": {}},
)

LIST_PATTERNS: tuple[tuple[str, str], ...] = (
    ("pending", "what reminders do I have {when}?"),
    ("pending", "show me my pending reminders {when}."),
    ("completed", "list everything I've completed {when}."),
    ("pending", "any reminders still open {when}?"),
    ("pending", "what's left on my list {when}?"),
    ("all", "pull up all my reminders {when}."),
    ("all", "show me every reminder {when}."),
    ("completed", "did I finish anything {when}?"),
    ("pending", "give me my reminders for {when}."),
    ("all", "what does my reminder list look like {when}?"),
    ("all", "everything on my reminder list {when}?"),
    ("pending", "which reminders haven't I finished {when}?"),
)

LIST_LIMITS: tuple[tuple[str, int | None], ...] = (
    ("", None),
    (", just the next 5", 5),
    ("", None),
    (", up to 50", 50),
)

NOTES_ITEMS: tuple[dict[str, Any], ...] = (
    {"query": "Q4 budget meeting", "tag": "finance", "kw": "the Q4 budget meeting"},
    {"query": "latency", "tag": None, "kw": "the streaming latency numbers"},
    {"query": "Hyderabad", "tag": "travel", "kw": "Hyderabad"},
    {"query": "GPU procurement", "tag": None, "kw": "GPU procurement"},
    {"query": "SSE disconnect", "tag": "engineering", "kw": "the SSE disconnect tests"},
    {"query": "forecast", "tag": "finance", "kw": "the forecast"},
    {"query": "flight", "tag": "travel", "kw": "my flight"},
    {"query": "postgres", "tag": None, "kw": "postgres"},
    {"query": "vendor contracts", "tag": "finance", "kw": "the vendor contracts"},
    {"query": "adapter swap", "tag": "engineering", "kw": "the adapter swap"},
    {"query": "hotel reservation", "tag": "travel", "kw": "the hotel reservation"},
    {"query": "sprint retro", "tag": None, "kw": "the sprint retro"},
)

NOTES_PATTERNS: tuple[str, ...] = (
    "what do my notes say about {kw}?",
    "search my notes for {kw}.",
    "look up {kw} in my notes.",
    "anything in my notes about {kw}?",
    "pull up my notes on {kw}.",
    "can you find {kw} in my notes?",
    "dig out my notes on {kw}, please.",
)

NOTES_TAGGED_PATTERNS: tuple[str, ...] = (
    "find the notes tagged {tag}.",
    "search my notes for {kw}, only the {tag} ones.",
    "show me everything in my notes tagged {tag} about {kw}.",
)

EMAIL_ITEMS: tuple[dict[str, Any], ...] = (
    {"name": "Priya", "email": "priya@example.com", "subject": "Deploy schedule for the SSE endpoint", "topic": "confirming the API streaming rollout timeline", "tone": "professional"},
    {"name": "Rohan", "email": "rohan@example.com", "subject": "GPU procurement quotes", "topic": "the GPU vendor quotes he promised to share", "tone": "friendly"},
    {"name": "Ananya", "email": "ananya@finance.example.com", "subject": "Updated Q4 forecast", "topic": "two line items that need clarification in the forecast", "tone": "polite"},
    {"name": "Mohan", "email": "mohan.rao@example.com", "subject": "Leaking tap in the kitchen", "topic": "scheduling a plumber visit this week", "tone": "assertive"},
    {"name": "Dev team", "email": "dev-team@example.com", "subject": "Retro action items", "topic": "the sprint retro action items still open", "tone": "casual"},
    {"name": "Shreya", "email": "shreya@example.com", "subject": "LoRA adapter benchmark numbers", "topic": "the v2 adapter benchmark results", "tone": "professional"},
    {"name": "Arjun", "email": "arjun@example.com", "subject": "Interview loop scheduling", "topic": "two candidate slots for next week", "tone": "polite"},
    {"name": "Riya", "email": "riya@example.com", "subject": "Invoice for the design work", "topic": "the invoice for the November design work", "tone": "assertive"},
    {"name": "Vikram", "email": "vikram@example.com", "subject": "Standup notes", "topic": "yesterday's standup notes", "tone": "casual"},
    {"name": "Neha", "email": "neha@example.com", "subject": "Conference travel approval", "topic": "approval for travel to the Hyderabad conference", "tone": "professional"},
    {"name": "Karan", "email": "karan@example.com", "subject": "Eval results review", "topic": "reviewing the RAGAS eval results together", "tone": "friendly"},
    {"name": "Meera", "email": "meera@example.com", "subject": "Dataset license question", "topic": "which dataset license applies before we publish", "tone": "polite"},
    {"name": "Sana", "email": "sana@example.com", "subject": "Postgres migration plan", "topic": "the Postgres migration timeline", "tone": "professional"},
    {"name": "Faisal", "email": "faisal@example.com", "subject": "Contract renewal", "topic": "the vendor contract renewal terms", "tone": "assertive"},
    {"name": "Ishaan", "email": "ishaan@example.com", "subject": "Retro follow-up", "topic": "the follow-ups from the sprint retro", "tone": "friendly"},
    {"name": "Divya", "email": "divya@example.com", "subject": "Design review slot", "topic": "booking a slot for the design review", "tone": "polite"},
)

EMAIL_PATTERNS: tuple[str, ...] = (
    "draft an email to {name} at {email} about {topic}.",
    "write a {tone} email to {email} about {topic}.",
    "can you put together an email to {name} <{email}> regarding {topic}?",
    "compose a {tone} note to {email} about {topic}.",
    "draft a quick message to {name} ({email}) - {topic}.",
    "save a draft for {email} with the subject '{subject}' about {topic}.",
    "write to {name} at {email} about {topic}, keep the tone {tone}.",
    "help me draft an email about {topic} for {email}.",
)

ASK_USER_ITEMS: tuple[dict[str, str], ...] = (
    {"prompt": "set a reminder for the architecture review", "question": "What date and time should I set the reminder for?"},
    {"prompt": "remind me to submit the review", "question": "When is it due? I need a date and time for the reminder."},
    {"prompt": "add a reminder for the dentist", "question": "What date and time should I schedule the dentist reminder for?"},
    {"prompt": "can you remind me about the offsite?", "question": "What date and time should the offsite reminder fire?"},
    {"prompt": "draft an email to Priya about the deploy", "question": "What email address should I use for Priya?"},
    {"prompt": "write a note to the finance team about the forecast", "question": "Which email address should the draft go to?"},
    {"prompt": "send an email to Rohan", "question": "What should the email to Rohan say, and which address should I use?"},
    {"prompt": "search my notes", "question": "What keyword should I search your notes for?"},
    {"prompt": "look something up in my notes", "question": "What should I look up in your notes?"},
    {"prompt": "remind me about the meeting", "question": "Which meeting, and what date and time should I set the reminder for?"},
    {"prompt": "create a reminder", "question": "What should the reminder say, and when should it fire?"},
    {"prompt": "email the team about the outage", "question": "Which email address should the team email go to?"},
    {"prompt": "remind me to call back the bank", "question": "When should I remind you to call the bank? I need a date and time."},
    {"prompt": "put the tax filing on my list", "question": "What date and time should I set for the tax filing reminder?"},
    {"prompt": "draft a reply to Meera", "question": "Which email address should the draft go to, and what should it say?"},
    {"prompt": "email the vendor about the delay", "question": "Which vendor email address should I use?"},
    {"prompt": "write an email apologising for the outage", "question": "Which address should the apology email go to?"},
    {"prompt": "search my notes for it", "question": "What should I search your notes for?"},
    {"prompt": "find that note about the offsite", "question": "Which offsite note should I look for? A keyword or tag would help."},
    {"prompt": "look through my notes for the vendor thing", "question": "What keyword or tag should I use to find the vendor notes?"},
    {"prompt": "add a reminder", "question": "What should the reminder say, and when should it fire?"},
    {"prompt": "set a reminder for Friday", "question": "What should I remind you about on Friday, and at what time?"},
    {"prompt": "draft an email about the budget", "question": "Which email address should the budget email go to?"},
    {"prompt": "remind me to follow up", "question": "Who or what should I remind you to follow up on, and when?"},
)

DIRECT_ITEMS: tuple[dict[str, str], ...] = (
    {"prompt": "what's the weather in Bengaluru tomorrow?", "answer": "I don't have a weather tool available, so I can't check tomorrow's forecast. A weather app or site will have that."},
    {"prompt": "what's the USD to EUR exchange rate right now?", "answer": "I can't look up live exchange rates - none of my tools provide market data. Your bank or a finance site will have the current rate."},
    {"prompt": "how many moons does Jupiter have?", "answer": "Jupiter has 95 confirmed moons as of the most recent IAU count."},
    {"prompt": "who won the 2018 FIFA World Cup?", "answer": "France won the 2018 FIFA World Cup, beating Croatia 4-2 in the final."},
    {"prompt": "tell me a joke", "answer": "Why did the database administrator leave? Their relationship had too many one-to-many issues."},
    {"prompt": "what's 15% of 2480?", "answer": "15% of 2480 is 372."},
    {"prompt": "what time is it in Tokyo right now?", "answer": "I can't read the current time in other zones - I don't have a clock tool. Tokyo is UTC+9, so you can offset from your local time."},
    {"prompt": "book me a flight to Delhi for Friday", "answer": "I can't book flights - I only have local reminder, notes and email-draft tools. A travel site can handle the booking."},
    {"prompt": "set an alarm on my phone for 6am", "answer": "I can't control your phone or set device alarms. I can create a local reminder instead if you give me a time."},
    {"prompt": "reply to the latest email from Priya", "answer": "I can't read or reply to your inbox. If you give me the address and the text, I can save a local draft that you send yourself."},
    {"prompt": "what's the capital of Australia?", "answer": "Canberra is the capital of Australia."},
    {"prompt": "convert 250 USD to INR", "answer": "I don't have a currency-conversion tool, so I can't give you a live rate. I can remind you to check it if that helps."},
    {"prompt": "what's the population of Brazil?", "answer": "Brazil's population is about 216 million, based on the most recent census estimates."},
    {"prompt": "who wrote Pride and Prejudice?", "answer": "Jane Austen wrote Pride and Prejudice, published in 1813."},
    {"prompt": "what's the boiling point of water at 2000 metres?", "answer": "At about 2000 m the boiling point drops to roughly 93 C because of lower air pressure."},
    {"prompt": "give me a synonym for 'quick'", "answer": "Fast, swift, rapid and brisk all work as synonyms for 'quick'."},
    {"prompt": "how do I reverse a list in Python?", "answer": "Use list.reverse() in place, or slicing [::-1] for a reversed copy."},
    {"prompt": "play some music", "answer": "I can't control audio playback - I only have local reminder, notes and email-draft tools."},
    {"prompt": "order groceries for tonight", "answer": "I can't place orders. If you tell me what to buy and when, I can set a local reminder instead."},
    {"prompt": "what's the latest news on the election?", "answer": "I can't browse news - none of my tools fetch current events. A news site will have the latest."},
    {"prompt": "how many kilometres is a marathon?", "answer": "A marathon is 42.195 kilometres."},
    {"prompt": "what's the square root of 1764?", "answer": "The square root of 1764 is 42."},
    {"prompt": "open my calendar for tomorrow", "answer": "I can't open apps or read your calendar. I can list local reminders for tomorrow if that helps."},
    {"prompt": "who is the current CEO of Nvidia?", "answer": "Jensen Huang is Nvidia's CEO and co-founder."},
)


def _fill(pattern: str, **values: str) -> str:
    text = pattern
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    for broken, fixed in ((" ,", ","), (" .", "."), (" ?", "?"), ("  ", " ")):
        text = text.replace(broken, fixed)
    return text.strip()


def _select_local_tools(index: int, primary: str | None, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rotate through realistic tool lists: focused, with `ask_user`, and with distractors."""
    by_name = {tool["function"]["name"]: tool for tool in tools}
    order = [tool["function"]["name"] for tool in tools]
    mode = index % 5
    if mode == 0 and primary:
        names = [primary]
    elif mode == 1 and primary:
        names = [primary, "ask_user"]
    elif mode == 3 and primary:
        distractor = next((name for name in order if name not in {primary, "ask_user"}), "query_notes_db")
        names = [primary, distractor]
    else:
        names = order
    selected = [by_name[name] for name in names if name in by_name]
    if not selected and primary and primary in by_name:
        return [by_name[primary]]
    return selected


def build_local_examples() -> list[dict[str, Any]]:
    """Author natural, non-templated local rows: tool calls, clarifications, and abstentions."""
    tools = _local_tool_schemas()
    rows: list[dict[str, Any]] = []
    counter = 0

    def add(
        domain: str,
        prompt: str,
        action: str,
        tool_name: str | None,
        arguments: dict[str, Any] | None,
        plain_content: str,
        needs_date: bool,
        tool_index: int,
    ) -> None:
        nonlocal counter
        messages: list[dict[str, Any]] = []
        if needs_date:
            messages.append({"role": "system", "content": LOCAL_SYSTEM_DATE})
        messages.append({"role": "user", "content": prompt})
        if action == ACTION_CLARIFY and tool_name == "ask_user":
            messages.append(_assistant_message([{"name": "ask_user", "arguments": {"question": plain_content}}]))
        elif action == ACTION_TOOL_CALL and tool_name:
            messages.append(_assistant_message([{"name": tool_name, "arguments": arguments or {}}]))
        else:
            messages.append({"role": "assistant", "content": plain_content})
        rows.append(
            {
                "id": f"local_{domain}_{counter:04d}",
                "source": LOCAL_SOURCE,
                "domain": f"local_{domain}",
                "tools": _select_local_tools(tool_index, tool_name, tools),
                "messages": messages,
                "expected_action": action,
                "expected_tool": tool_name,
                "expected_arguments": arguments,
            }
        )
        counter += 1

    # --- create_reminder -----------------------------------------------------
    for item_index, item in enumerate(REMINDER_ITEMS):
        for pattern_index, pattern in enumerate(REMINDER_PATTERNS):
            prio_phrase, priority = REMINDER_PRIORITIES[(item_index + pattern_index) % len(REMINDER_PRIORITIES)]
            prompt = _fill(pattern, task=item["task"], when=item["when"], prio=prio_phrase)
            arguments: dict[str, Any] = {"title": item["title"], "due_datetime": item["due"]}
            if priority:
                arguments["priority"] = priority
            add(
                "tools",
                prompt,
                ACTION_TOOL_CALL,
                "create_reminder",
                arguments,
                "",
                needs_date=True,
                tool_index=item_index * len(REMINDER_PATTERNS) + pattern_index,
            )

    # --- list_reminders ------------------------------------------------------
    for pattern_index, (status, pattern) in enumerate(LIST_PATTERNS):
        for filter_index, date_filter in enumerate(LIST_FILTERS):
            limit_phrase, limit = LIST_LIMITS[(pattern_index + filter_index) % len(LIST_LIMITS)]
            prompt = (_fill(pattern, when=date_filter["phrase"]) + limit_phrase).strip()
            arguments = {"status": status, **date_filter["args"]}
            if limit is not None:
                arguments["limit"] = limit
            add(
                "tools",
                prompt,
                ACTION_TOOL_CALL,
                "list_reminders",
                arguments,
                "",
                needs_date=bool(date_filter["phrase"]),
                tool_index=pattern_index * len(LIST_FILTERS) + filter_index,
            )

    # --- query_notes_db ------------------------------------------------------
    for item_index, item in enumerate(NOTES_ITEMS):
        patterns: list[str] = list(NOTES_PATTERNS)
        if item["tag"]:
            patterns = patterns + list(NOTES_TAGGED_PATTERNS)
        for pattern_index, pattern in enumerate(patterns):
            prompt = _fill(pattern, kw=item["kw"], tag=item["tag"] or "")
            arguments = {"query": item["query"]}
            if item["tag"]:
                arguments["tag"] = item["tag"]
            add(
                "tools",
                prompt,
                ACTION_TOOL_CALL,
                "query_notes_db",
                arguments,
                "",
                needs_date=False,
                tool_index=item_index * 11 + pattern_index,
            )

    # --- draft_email ---------------------------------------------------------
    for item_index, item in enumerate(EMAIL_ITEMS):
        first_name = item["name"].split()[0]
        body = (
            f"Hi {first_name},\n\nWriting about {item['topic']} - could you take a look and "
            f"let me know what works?\n\nBest,\nShasank"
        )
        for pattern_index, pattern in enumerate(EMAIL_PATTERNS):
            prompt = _fill(
                pattern,
                name=item["name"],
                email=item["email"],
                topic=item["topic"],
                subject=item["subject"],
                tone=item["tone"],
            )
            arguments = {
                "to": [item["email"]],
                "subject": item["subject"],
                "body": body,
                "tone": item["tone"],
            }
            add(
                "tools",
                prompt,
                ACTION_TOOL_CALL,
                "draft_email",
                arguments,
                "",
                needs_date=False,
                tool_index=item_index * len(EMAIL_PATTERNS) + pattern_index,
            )

    # --- ask_user clarifications --------------------------------------------
    for item_index, item in enumerate(ASK_USER_ITEMS):
        add(
            "clarify",
            item["prompt"],
            ACTION_CLARIFY,
            "ask_user",
            {"question": item["question"]},
            item["question"],
            needs_date=False,
            tool_index=item_index,
        )

    # --- direct answers / abstentions ---------------------------------------
    for item_index, item in enumerate(DIRECT_ITEMS):
        add(
            "direct_answer",
            item["prompt"],
            ACTION_DIRECT,
            None,
            None,
            item["answer"],
            needs_date=False,
            tool_index=item_index,
        )

    _validate_local_rows(rows)
    return rows


def _validate_local_rows(rows: list[dict[str, Any]]) -> None:
    """Fail fast if any authored local tool call would be rejected by `src/tools.py`."""
    failures: list[str] = []
    for row in rows:
        name = row.get("expected_tool")
        arguments = row.get("expected_arguments") or {}
        if row["expected_action"] == ACTION_TOOL_CALL and name:
            result = validate_tool_call(name, arguments)
            if not result.ok:
                failures.append(f"{row['id']} ({name}): {'; '.join(result.errors)}")
        elif row["expected_action"] == ACTION_CLARIFY and name == "ask_user":
            question = arguments.get("question")
            if not isinstance(question, str) or not question.strip():
                failures.append(f"{row['id']} (ask_user): empty question")
    if failures:
        raise RuntimeError("Local tool rows failed schema validation:\n  " + "\n  ".join(failures[:20]))


def _looks_like_clarify(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if stripped.endswith("?"):
        return True
    lowered = stripped.lower()
    return any(
        marker in lowered
        for marker in (
            "could you provide",
            "could you please provide",
            "can you provide",
            "please provide",
            "please specify",
            "i need more information",
            "could you clarify",
            "can you clarify",
            "what is the name of",
            "please tell me",
        )
    )


# =============================================================================
# Source adapters
# =============================================================================


def _make_row(
    row_id: str,
    source: str,
    domain: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    last = messages[-1]
    if last.get("role") != "assistant":
        raise ValueError(f"{row_id}: conversation must end with an assistant turn")
    if last.get("tool_calls"):
        action = ACTION_TOOL_CALL
    elif _looks_like_clarify(last.get("content") or ""):
        action = ACTION_CLARIFY
    else:
        action = ACTION_DIRECT
    return {
        "id": row_id,
        "source": source,
        "domain": domain,
        "tools": tools,
        "messages": messages,
        "expected_action": action,
    }


def _when2call_train_rows(rng: random.Random, limit: int) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    rows: list[dict[str, Any]] = []
    half = max(limit // 2, 1)

    sft_path = hf_hub_download(
        WHEN2CALL_REPO, "train/when2call_train_sft.jsonl", repo_type="dataset", cache_dir=str(CACHE_DIR)
    )
    sft_raw: list[dict[str, Any]] = []
    with open(sft_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                sft_raw.append(json.loads(line))
    rng.shuffle(sft_raw)
    for index, record in enumerate(sft_raw[:half]):
        tools = _to_openai_tools(record.get("tools"))
        messages: list[dict[str, Any]] = []
        for message in record.get("messages") or []:
            role = message.get("role")
            content = _clean_text(message.get("content"))
            if role == "user" and content:
                messages.append({"role": "user", "content": content})
            elif role == "assistant" and content:
                calls = _parse_toolcall_tag(content)
                messages.append(_assistant_message(calls) if calls else {"role": "assistant", "content": content})
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            continue
        rows.append(_make_row(f"w2c_sft_{index:06d}", WHEN2CALL_REPO, "when2call_train_sft", tools, messages))

    pref_path = hf_hub_download(
        WHEN2CALL_REPO, "train/when2call_train_pref.jsonl", repo_type="dataset", cache_dir=str(CACHE_DIR)
    )
    pref_raw: list[dict[str, Any]] = []
    with open(pref_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                pref_raw.append(json.loads(line))
    rng.shuffle(pref_raw)
    for index, record in enumerate(pref_raw[:half]):
        tools = _to_openai_tools(record.get("tools"))
        messages: list[dict[str, Any]] = []
        for message in record.get("messages") or []:
            role = message.get("role")
            content = _clean_text(message.get("content"))
            if role == "user" and content:
                messages.append({"role": "user", "content": content})
            elif role == "assistant" and content:
                calls = _parse_toolcall_tag(content)
                messages.append(_assistant_message(calls) if calls else {"role": "assistant", "content": content})
        chosen = record.get("chosen_response") or {}
        chosen_content = _clean_text(chosen.get("content") if isinstance(chosen, dict) else str(chosen))
        if chosen_content:
            chosen_calls = _parse_toolcall_tag(chosen_content)
            messages.append(
                _assistant_message(chosen_calls) if chosen_calls else {"role": "assistant", "content": chosen_content}
            )
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            continue
        rows.append(_make_row(f"w2c_pref_{index:06d}", WHEN2CALL_REPO, "when2call_train_pref", tools, messages))
    return rows


def _when2call_mcq_rows() -> list[dict[str, Any]]:
    """Keep the published MCQ benchmark verbatim so zero-shot and LoRA scoring stay comparable."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        WHEN2CALL_REPO, "test/when2call_test_mcq.jsonl", repo_type="dataset", cache_dir=str(CACHE_DIR)
    )
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            raw_tools = record.get("tools") or []
            answers = record.get("answers") if isinstance(record.get("answers"), dict) else {}
            correct = record.get("correct_answer")
            choices = list(answers)
            rows.append(
                {
                    "id": f"w2c_mcq_{record.get('uuid')}",
                    "source": WHEN2CALL_REPO,
                    "domain": "when2call_mcq",
                    "question": record.get("question"),
                    "choices": choices,
                    "answers": answers,
                    "correct_answer": correct,
                    "answer_index": choices.index(correct) if correct in choices else None,
                    "target_tool": record.get("target_tool"),
                    "tools": _to_openai_tools(raw_tools, rename=False),
                    "tools_raw": raw_tools,
                    "bfcl_source": record.get("source"),
                    "source_id": record.get("source_id"),
                    "uuid": record.get("uuid"),
                }
            )
    return rows


def _malformed_tool_name_count(rows: list[dict[str, Any]]) -> int:
    """Count MCQ tools whose published name needed sanitizing (names are kept verbatim there)."""
    count = 0
    for row in rows:
        for raw in row.get("tools_raw") or []:
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
            name = parsed.get("name") if isinstance(parsed, dict) else None
            if isinstance(name, str) and _sanitize_tool_name(name) != name:
                count += 1
    return count


def _extract_tools_from_system_text(text: str) -> list[Any]:
    """Recover the JSON function list embedded in a ToolACE system prompt."""
    start = text.find("[")
    if start < 0:
        return []
    try:
        payload, _ = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def _toolace_rows(rng: random.Random, limit: int) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(TOOLACE_REPO, "data.json", repo_type="dataset", cache_dir=str(CACHE_DIR))
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    order = list(range(len(raw)))
    rng.shuffle(order)

    rows: list[dict[str, Any]] = []
    for index in order[:limit]:
        record = raw[index]
        tools = _to_openai_tools(_extract_tools_from_system_text(record.get("system") or ""))
        if not tools:
            continue
        messages: list[dict[str, Any]] = []
        call_positions: list[int] = []
        for turn in record.get("conversations") or []:
            speaker = turn.get("from")
            value = _clean_text(turn.get("value"))
            if speaker == "user":
                if value:
                    messages.append({"role": "user", "content": value})
            elif speaker == "assistant":
                calls = _parse_pythonic_calls(value)
                if calls:
                    messages.append(_assistant_message(calls))
                    call_positions.append(len(messages) - 1)
                elif value:
                    messages.append({"role": "assistant", "content": value})
            elif speaker == "tool" and value:
                messages.append({"role": "tool", "content": value[:TOOL_RESPONSE_MAX_CHARS]})
        if not call_positions:
            continue
        messages = messages[: call_positions[-1] + 1]
        if not any(m["role"] == "user" for m in messages[:-1]):
            continue
        multi_turn = any(m["role"] == "tool" for m in messages[:-1])
        rows.append(
            _make_row(
                f"toolace_{index:06d}",
                TOOLACE_REPO,
                "toolace_multi_turn" if multi_turn else "toolace_single_turn",
                tools,
                messages,
            )
        )
    return rows


def _apigen_rows(rng: random.Random, limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(APIGEN_REPO, cache_dir=str(CACHE_DIR))["train"]
    order = list(range(len(dataset)))
    rng.shuffle(order)

    rows: list[dict[str, Any]] = []
    for index in order[:limit]:
        record = dataset[index]
        tools = _to_openai_tools(record.get("tools"))
        query = _clean_text(record.get("query"))
        if not tools or not query:
            continue
        try:
            calls_raw = json.loads(record.get("answers") or "[]")
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(calls_raw, dict):
            calls_raw = [calls_raw]
        calls = [
            {"name": item["name"], "arguments": _coerce_arguments(item.get("arguments", {}))}
            for item in calls_raw
            if isinstance(item, dict) and item.get("name")
        ]
        if not calls:
            continue
        messages = [{"role": "user", "content": query}, _assistant_message(calls)]
        rows.append(_make_row(f"apigen_{index:06d}", APIGEN_REPO, "apigen_function_calling", tools, messages))
    return rows


_GLAIVE_TURN_RE = re.compile(r"(?:\A|\n{2,})(?P<role>USER|ASSISTANT|FUNCTION RESPONSE):[ \t]*")


def _parse_glaive_system_tools(system_text: str) -> list[dict[str, Any]]:
    """Extract the function description JSON blob(s) embedded in glaive's SYSTEM string."""
    text = system_text or ""
    marker = text.find("Use them if required")
    position = text.find("\n", marker) if marker >= 0 else 0
    if position < 0:
        position = 0
    decoder = json.JSONDecoder()
    found: list[Any] = []
    while position < len(text):
        brace = text.find("{", position)
        if brace < 0:
            break
        try:
            payload, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            position = brace + 1
            continue
        found.append(payload)
        position = end
    return _to_openai_tools(found)


def _glaive_rows(rng: random.Random, limit: int) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        GLAIVE_REPO, "glaive-function-calling-v2.json", repo_type="dataset", cache_dir=str(CACHE_DIR)
    )
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    order = list(range(len(raw)))
    rng.shuffle(order)

    rows: list[dict[str, Any]] = []
    for index in order[:limit]:
        record = raw[index]
        chat = record.get("chat") or ""
        tools = _parse_glaive_system_tools(record.get("system") or "")
        if not tools or not chat:
            continue
        matches = list(_GLAIVE_TURN_RE.finditer(chat))
        if not matches:
            continue
        messages: list[dict[str, Any]] = []
        call_positions: list[int] = []
        for position, match in enumerate(matches):
            role = match.group("role")
            end = matches[position + 1].start() if position + 1 < len(matches) else len(chat)
            body = _clean_text(chat[match.end() : end].replace("<|endoftext|>", ""))
            if not body:
                continue
            if role == "USER":
                messages.append({"role": "user", "content": body})
            elif role == "ASSISTANT":
                calls = _parse_functioncall_blocks(body)
                if calls:
                    messages.append(_assistant_message(calls))
                    call_positions.append(len(messages) - 1)
                else:
                    messages.append({"role": "assistant", "content": body})
            else:
                messages.append({"role": "tool", "content": body[:TOOL_RESPONSE_MAX_CHARS]})
        if not call_positions:
            continue
        messages = messages[: call_positions[-1] + 1]
        if not any(m["role"] == "user" for m in messages[:-1]):
            continue
        multi_turn = any(m["role"] == "tool" for m in messages[:-1])
        rows.append(
            _make_row(
                f"glaive_{index:06d}",
                GLAIVE_REPO,
                "glaive_multi_turn" if multi_turn else "glaive_single_turn",
                tools,
                messages,
            )
        )
    return rows


# =============================================================================
# Assembly: token filter, dedup, splits, caps
# =============================================================================


def _role_for_key(key: str, seed: int) -> str:
    digest = hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return "val" if int(digest[:8], 16) % 100 < VAL_HASH_PCT else "train"


def _local_role_for_key(domain: str, key: str, seed: int) -> str:
    """Stratify the local split by domain so test covers every tool and every action."""
    digest = hashlib.sha1(f"{seed}:local:{domain}:{key}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < LOCAL_TEST_PCT:
        return "test"
    if bucket < LOCAL_TEST_PCT + LOCAL_VAL_PCT:
        return "val"
    return "train"


def _token_filter(
    rows: Iterable[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    drop_stats: Counter,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for row in rows:
        count = _token_count(tokenizer, row["messages"], row["tools"])
        if count is None:
            drop_stats[f"{row['source']}::render_error"] += 1
            continue
        if count > max_seq_len:
            drop_stats[f"{row['source']}::oversized"] += 1
            continue
        row["n_tokens"] = count
        kept.append(row)
    return kept


def _dedup(rows: list[dict[str, Any]], priority: dict[str, int], drops: Counter) -> list[dict[str, Any]]:
    """Keep one row per normalized user prompt, preferring the highest-priority role."""
    best: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        key = row["_prompt_key"]
        current = best.get(key)
        if current is None:
            best[key] = row
            order.append(key)
            continue
        if priority[row["_role"]] < priority[current["_role"]]:
            drops[f"dup_{current['_role']}_{current['source']}_superseded_by_{row['_role']}"] += 1
            best[key] = row
        else:
            drops[f"dup_{row['_role']}_{row['source']}_dropped"] += 1
    return [best[key] for key in order]


def _cap(rows: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return rows
    shuffled = list(rows)
    rng.shuffle(shuffled)
    return shuffled[:limit]


def _balanced_cap(rows: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Cap across sources proportionally so per-source diversity survives the trim."""
    if len(rows) <= limit:
        return rows
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    total = len(rows)
    kept: list[dict[str, Any]] = []
    for source, group in sorted(by_source.items()):
        share = max(1, round(limit * len(group) / total))
        kept.extend(_cap(group, share, rng))
    return _cap(kept, limit, rng)


def _enforce_glaive_share(
    rows: list[dict[str, Any]], max_share: float, rng: random.Random
) -> tuple[list[dict[str, Any]], int]:
    glaive = [row for row in rows if row["source"] == GLAIVE_REPO]
    others = [row for row in rows if row["source"] != GLAIVE_REPO]
    if not others or not glaive:
        return rows, 0
    allowed = int(max_share * len(others) / (1.0 - max_share))
    if len(glaive) <= allowed:
        return rows, 0
    trimmed = _cap(glaive, allowed, rng)
    return others + trimmed, len(glaive) - len(trimmed)


def _token_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = sorted(int(row["n_tokens"]) for row in rows if isinstance(row.get("n_tokens"), int))
    if not counts:
        return {"count": 0}
    return {
        "count": len(counts),
        "min": counts[0],
        "mean": round(statistics.fmean(counts), 2),
        "p50": counts[len(counts) // 2],
        "p90": counts[min(len(counts) - 1, int(len(counts) * 0.90))],
        "p99": counts[min(len(counts) - 1, int(len(counts) * 0.99))],
        "max": counts[-1],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_revision(repo: str) -> str:
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(repo)
        return info.sha or "unknown"
    except Exception:  # noqa: BLE001 - revision pinning is best-effort metadata
        return "unknown"


# =============================================================================
# Main
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--val-target", type=int, default=1500)
    parser.add_argument("--glaive-share", type=float, default=0.15)
    parser.add_argument("--local-train-cap", type=int, default=TRAIN_CAPS[LOCAL_SOURCE])
    parser.add_argument("--no-token-filter", action="store_true", help="Skip tokenizer length filtering.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tokenizer = None
    if not args.no_token_filter:
        from transformers import AutoTokenizer

        _log(f"Loading tokenizer {TOKENIZER_ID} from {CACHE_DIR}")
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, cache_dir=str(CACHE_DIR))

    skipped: list[dict[str, Any]] = []
    drops: Counter = Counter()
    token_stats: dict[str, Any] = {}

    _log("[1/6] When2Call MCQ benchmark")
    mcq_rows = _when2call_mcq_rows()
    mcq_len = len(mcq_rows)
    mcq_renamed = _malformed_tool_name_count(mcq_rows)
    _log(f"      {mcq_len} MCQ rows, {mcq_renamed} published tool names needing sanitization")
    if tokenizer is not None:
        prompt_lengths: list[int] = []
        for row in mcq_rows:
            count = _token_count(tokenizer, [{"role": "user", "content": row["question"] or ""}], row["tools"])
            if count is not None:
                prompt_lengths.append(count)
        token_stats["test_when2call_mcq"] = _token_stats([{"n_tokens": n} for n in prompt_lengths])
        over = sum(1 for n in prompt_lengths if n > args.max_seq_len)
        token_stats["test_when2call_mcq"]["over_max_seq_len"] = over
        _log(f"      prompt tokens max={max(prompt_lengths) if prompt_lengths else 0}, over {args.max_seq_len}: {over} (kept: frozen benchmark)")

    _log("[2/6] xlam (gated) probe")
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(XLAM_REPO, "xlam_function_calling_60k.json", repo_type="dataset", cache_dir=str(CACHE_DIR))
        _log("      xlam reachable")
        skipped.append(
            {
                "repo": XLAM_REPO,
                "license": SOURCE_LICENSES[XLAM_REPO],
                "reason": "reachable but its adapter is not enabled in this build",
            }
        )
    except Exception as exc:  # noqa: BLE001 - a gated dataset must never abort the build
        first_line = str(exc).splitlines()[0][:300] if str(exc) else ""
        _log(f"      xlam unavailable ({type(exc).__name__}); recording in skipped_datasets")
        skipped.append(
            {
                "repo": XLAM_REPO,
                "license": SOURCE_LICENSES[XLAM_REPO],
                "reason": "gated dataset, conditional access not granted for this account; accept the "
                "terms on the dataset page and re-run",
                "error_type": type(exc).__name__,
                "error": first_line,
            }
        )

    _log("[3/6] Local natural tool examples")
    local_rows = build_local_examples()
    for row in local_rows:
        row["_prompt_key"] = _prompt_key(row["messages"])
        row["_role"] = _local_role_for_key(row["domain"], row["_prompt_key"], args.seed)
    _log(f"      {len(local_rows)} authored rows")

    _log("[4/6] HF source adapters")
    candidates: list[dict[str, Any]] = []
    adapters = (
        (WHEN2CALL_REPO, lambda: _when2call_train_rows(rng, INGEST_LIMITS[WHEN2CALL_REPO])),
        (TOOLACE_REPO, lambda: _toolace_rows(rng, INGEST_LIMITS[TOOLACE_REPO])),
        (APIGEN_REPO, lambda: _apigen_rows(rng, INGEST_LIMITS[APIGEN_REPO])),
        (GLAIVE_REPO, lambda: _glaive_rows(rng, INGEST_LIMITS[GLAIVE_REPO])),
    )
    for repo, build in adapters:
        try:
            produced = build()
        except Exception as exc:  # noqa: BLE001 - one broken source must not sink the build
            _log(f"      {repo}: FAILED ({type(exc).__name__}: {str(exc)[:160]})")
            skipped.append(
                {
                    "repo": repo,
                    "license": SOURCE_LICENSES[repo],
                    "reason": f"adapter error: {type(exc).__name__}",
                    "error": str(exc)[:300],
                }
            )
            continue
        action_counts = Counter(row["expected_action"] for row in produced)
        _log(f"      {repo}: {len(produced)} rows {dict(action_counts)}")
        candidates.extend(produced)

    for row in candidates:
        row["_prompt_key"] = _prompt_key(row["messages"])
        row["_role"] = _role_for_key(row["_prompt_key"], args.seed)

    _log("[5/6] Token filter, dedup, splits")
    if tokenizer is not None:
        before = len(candidates)
        candidates = _token_filter(candidates, tokenizer, args.max_seq_len, drops)
        _log(f"      HF rows: {before} -> {len(candidates)} (<= {args.max_seq_len} tokens)")
        before_local = len(local_rows)
        local_rows = _token_filter(local_rows, tokenizer, args.max_seq_len, drops)
        _log(f"      local rows: {before_local} -> {len(local_rows)}")

    reserved = {_norm_prompt(row["question"] or "") for row in mcq_rows}
    reserved |= {row["_prompt_key"] for row in local_rows if row["_role"] == "test"}

    leak_guard = 0
    filtered: list[dict[str, Any]] = []
    for row in candidates:
        if row["_prompt_key"] in reserved:
            leak_guard += 1
            continue
        filtered.append(row)
    if leak_guard:
        drops["hf_rows_dropped_as_benchmark_leak"] = leak_guard

    priority = {"test": 0, "val": 1, "train": 2}
    combined = _dedup(filtered + local_rows, priority, drops)

    train_pool = [row for row in combined if row["_role"] == "train"]
    val_pool = [row for row in combined if row["_role"] == "val"]
    local_test_rows = [row for row in combined if row["_role"] == "test"]

    train_rows: list[dict[str, Any]] = []
    for source, cap in TRAIN_CAPS.items():
        limit = args.local_train_cap if source == LOCAL_SOURCE else cap
        group = [row for row in train_pool if row["source"] == source]
        _log(f"      train {source}: {len(group)} available, cap {limit}")
        train_rows.extend(_cap(group, limit, rng))
    train_rows, glaive_trimmed = _enforce_glaive_share(train_rows, args.glaive_share, rng)
    if glaive_trimmed:
        drops["glaive_trimmed_for_share_cap"] = glaive_trimmed

    val_rows = _balanced_cap(val_pool, args.val_target, rng)

    sort_key = lambda row: (row["source"], row["id"])  # noqa: E731
    train_rows.sort(key=sort_key)
    val_rows.sort(key=sort_key)
    local_test_rows.sort(key=sort_key)

    _log("[6/6] Writing files and manifest")
    out_dir: Path = args.out_dir
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    mcq_path = out_dir / "test_when2call_mcq.jsonl"
    local_test_path = out_dir / "test_local_tools.jsonl"

    def public(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if not k.startswith("_")}

    _write_jsonl(train_path, [public(row) for row in train_rows])
    _write_jsonl(val_path, [public(row) for row in val_rows])
    _write_jsonl(mcq_path, mcq_rows)
    _write_jsonl(local_test_path, [public(row) for row in local_test_rows])

    train_counts = Counter(row["source"] for row in train_rows)
    val_counts = Counter(row["source"] for row in val_rows)
    test_counts = Counter(row["source"] for row in local_test_rows)
    test_counts[WHEN2CALL_REPO] += mcq_len
    glaive_share = 100.0 * train_counts.get(GLAIVE_REPO, 0) / len(train_rows) if train_rows else 0.0

    token_stats["train"] = _token_stats(train_rows)
    token_stats["val"] = _token_stats(val_rows)
    token_stats["test_local_tools"] = _token_stats(local_test_rows)

    render_checked = 0
    render_ok = 0
    if tokenizer is not None:
        for row in train_rows:
            if row["expected_action"] != ACTION_TOOL_CALL:
                continue
            render_checked += 1
            text = _render(tokenizer, row["messages"], row["tools"])
            if "<tool_call>" in text and "<function=" in text:
                render_ok += 1
            if render_checked >= 500:
                break

    train_keys = {row["_prompt_key"] for row in train_rows}
    val_keys = {row["_prompt_key"] for row in val_rows}
    local_test_keys = {row["_prompt_key"] for row in local_test_rows}
    mcq_keys = {_norm_prompt(row["question"] or "") for row in mcq_rows}
    prompt_overlap = {
        "train_val": len(train_keys & val_keys),
        "train_test_local": len(train_keys & local_test_keys),
        "train_test_when2call": len(train_keys & mcq_keys),
        "val_test_local": len(val_keys & local_test_keys),
        "val_test_when2call": len(val_keys & mcq_keys),
        "test_local_test_when2call": len(local_test_keys & mcq_keys),
    }
    id_overlap = {
        "train_val": len({row["id"] for row in train_rows} & {row["id"] for row in val_rows}),
        "train_test_local": len({row["id"] for row in train_rows} & {row["id"] for row in local_test_rows}),
        "val_test_local": len({row["id"] for row in val_rows} & {row["id"] for row in local_test_rows}),
    }
    zero_leakage = all(count == 0 for count in prompt_overlap.values()) and all(
        count == 0 for count in id_overlap.values()
    )

    manifest = {
        "task": "fncall",
        "version": "v2",
        "generated_by": "scripts/data/prep_fncall.py",
        "generated_at_utc": _now_utc(),
        "seed": args.seed,
        "output_dir": str(out_dir.relative_to(ROOT)),
        "format": {
            "base_model": TOKENIZER_ID,
            "cache_dir": str(CACHE_DIR.relative_to(ROOT)),
            "renderer": "tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=False)",
            "tools_rendering": "tools list is JSON-encoded inside a <tools> block of the system turn",
            "tool_call_rendering": "<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>",
            "tool_response_rendering": "<tool_response>...</tool_response> in a role=\"tool\" turn",
            "assistant_tool_call_shape": {
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "...", "arguments": {}}}],
            },
            "max_seq_len": args.max_seq_len,
            "thinking": "disabled (enable_thinking=False)",
            "native_render_verified": render_checked > 0 and render_ok == render_checked,
        },
        "action_conventions": {
            "tool_call": "assistant turn invokes a tool via `tool_calls`",
            "clarify": "assistant asks for missing information: through the local `ask_user` tool call, or plain `content` for published text clarifications",
            "direct_answer": "assistant answers or abstains in plain `content`, no tool call",
        },
        "local_tools": {
            "source": "src/tools.py TOOL_REGISTRY (four allowlisted tools) plus one registered fifth tool",
            "tools": [tool["function"]["name"] for tool in _local_tool_schemas()],
            "ask_user": ASK_USER_TOOL,
            "date_anchor": LOCAL_SYSTEM_DATE,
            "note": "rows relying on relative dates carry a system turn with the anchor date; local rows also store expected_tool and expected_arguments",
        },
        "source_repos": {
            repo: _resolve_revision(repo) for repo in (WHEN2CALL_REPO, TOOLACE_REPO, APIGEN_REPO, GLAIVE_REPO)
        },
        "source_licenses": SOURCE_LICENSES,
        "files": {
            "train": str(train_path.relative_to(ROOT)),
            "val": str(val_path.relative_to(ROOT)),
            "test_when2call_mcq": str(mcq_path.relative_to(ROOT)),
            "test_local_tools": str(local_test_path.relative_to(ROOT)),
        },
        "splits": {
            "train": {
                "path": str(train_path.relative_to(ROOT)),
                "total": len(train_rows),
                "by_source": dict(sorted(train_counts.items())),
                "by_domain": dict(sorted(Counter(row["domain"] for row in train_rows).items())),
                "by_action": dict(sorted(Counter(row["expected_action"] for row in train_rows).items())),
                "ids": [row["id"] for row in train_rows],
            },
            "val": {
                "path": str(val_path.relative_to(ROOT)),
                "total": len(val_rows),
                "by_source": dict(sorted(val_counts.items())),
                "by_domain": dict(sorted(Counter(row["domain"] for row in val_rows).items())),
                "by_action": dict(sorted(Counter(row["expected_action"] for row in val_rows).items())),
                "ids": [row["id"] for row in val_rows],
            },
            "test": {
                "path": [str(mcq_path.relative_to(ROOT)), str(local_test_path.relative_to(ROOT))],
                "total": mcq_len + len(local_test_rows),
                "by_source": dict(sorted(test_counts.items())),
                "by_file": {
                    "test_when2call_mcq": {
                        "path": str(mcq_path.relative_to(ROOT)),
                        "total": mcq_len,
                        "by_correct_answer": dict(sorted(Counter(row["correct_answer"] for row in mcq_rows).items())),
                        "by_bfcl_source": dict(sorted(Counter(str(row["bfcl_source"]) for row in mcq_rows).items())),
                        "preserves_published_fields": [
                            "question",
                            "answers",
                            "correct_answer",
                            "target_tool",
                            "tools_raw",
                            "bfcl_source",
                            "source_id",
                            "uuid",
                        ],
                        "tools_note": "`tools_raw` holds the published JSON strings verbatim; `tools` holds the same tool set normalized to OpenAI schemas for apply_chat_template(tools=...)",
                        "options_note": "`choices` lists the published answer-type labels in published order; `answers` maps each label to its candidate response text; `correct_answer` (label) and `answer_index` (0-based position in `choices`) are the ground truth, so `scripts/eval_v2_baselines.py` scores the MCQ as log-likelihood over `choices`",
                        "published_tool_names_needing_sanitization": mcq_renamed,
                    },
                    "test_local_tools": {
                        "path": str(local_test_path.relative_to(ROOT)),
                        "total": len(local_test_rows),
                        "by_domain": dict(sorted(Counter(row["domain"] for row in local_test_rows).items())),
                        "by_action": dict(sorted(Counter(row["expected_action"] for row in local_test_rows).items())),
                        "by_expected_tool": dict(
                            sorted(Counter(str(row["expected_tool"]) for row in local_test_rows).items())
                        ),
                    },
                },
                "ids": [row["id"] for row in mcq_rows] + [row["id"] for row in local_test_rows],
            },
        },
        "source_counts": {
            "train": dict(sorted(train_counts.items())),
            "val": dict(sorted(val_counts.items())),
            "test": dict(sorted(test_counts.items())),
        },
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "glaive_share_pct": round(glaive_share, 3),
        "glaive_share_limit_pct": round(args.glaive_share * 100.0, 2),
        "token_length_stats": token_stats,
        "token_filter": {
            "enabled": not args.no_token_filter,
            "max_seq_len": args.max_seq_len,
            "dropped": {
                key: value
                for key, value in sorted(drops.items())
                if key.endswith(("::oversized", "::render_error"))
            },
        },
        "dedup": {
            "strategy": "each normalized user-turn sequence belongs to exactly one role, priority test > val > train",
            "normalization": "lowercase + whitespace-collapse + strip over every user turn, joined by ' || '",
            "reserved_benchmark_prompts": len(reserved),
            "leak_guard_dropped_hf_rows": leak_guard,
            "drops": dict(sorted(drops.items())),
        },
        "verification": {
            "rows_per_file": {
                "train": len(train_rows),
                "val": len(val_rows),
                "test_when2call_mcq": mcq_len,
                "test_local_tools": len(local_test_rows),
            },
            "prompt_overlap": prompt_overlap,
            "id_overlap": id_overlap,
            "zero_leakage": zero_leakage,
            "native_tool_call_render_checked": render_checked,
            "native_tool_call_render_ok": render_ok,
            "native_tool_call_render_ok_all": render_checked > 0 and render_ok == render_checked,
            "max_seq_len_respected": all(
                int(row["n_tokens"]) <= args.max_seq_len
                for row in train_rows + val_rows + local_test_rows
                if "n_tokens" in row
            ),
            "assistant_final_turn_all_rows": all(
                row["messages"][-1].get("role") == "assistant" for row in train_rows + val_rows + local_test_rows
            ),
        },
        "skipped_datasets": skipped,
    }

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    _log("")
    _log("=== summary ===")
    _log(f"train {len(train_rows)}  val {len(val_rows)}  test_when2call_mcq {mcq_len}  test_local_tools {len(local_test_rows)}")
    _log(f"train by source: {dict(sorted(train_counts.items()))}")
    _log(f"train by action: {dict(sorted(Counter(row['expected_action'] for row in train_rows).items()))}")
    _log(f"glaive share: {glaive_share:.2f}% (limit {args.glaive_share * 100:.0f}%)")
    _log(f"train tokens p50/p90/p99/max: {token_stats['train'].get('p50')}/{token_stats['train'].get('p90')}/{token_stats['train'].get('p99')}/{token_stats['train'].get('max')}")
    _log(f"prompt overlap: {prompt_overlap}")
    _log(f"native tool_call render: {render_ok}/{render_checked}")
    _log(f"skipped datasets: {[item['repo'] for item in skipped]}")
    _log(f"manifest: {args.manifest.relative_to(ROOT)}")

    return 0 if (zero_leakage and render_checked > 0 and render_ok == render_checked) else 1


if __name__ == "__main__":
    raise SystemExit(main())
