"""Single source of truth for Integrated LoRA local mock-tool schemas, validation, and safe local backends.

Defines the four allowlisted local tools (`create_reminder`, `list_reminders`,
`draft_email`, `query_notes_db`), strict Pydantic v2 argument models, read/write
confirmation classification, JSON Schema export, structured validation helpers,
and local parameterized SQLite + file-backed outbox execution (`LocalToolStore`)
shared by M4 (`fncall`), M9 (orchestrator runtime + bounded retries), and M10 (API).
No external email sending, raw SQL interpolation, or network calls occur here.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
ISO_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?$")
ISO_DATE_OR_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?$"
)


def _reject_bool_for_int(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected an integer, got {type(value).__name__}.")
    return value


def _validate_iso_datetime(value: str) -> str:
    if not isinstance(value, str) or not ISO_DATETIME_RE.match(value):
        raise ValueError("Must be ISO-8601 datetime (YYYY-MM-DDTHH:MM[:SS][Z|±HH:MM]).")
    norm = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(norm)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date/time: {exc}") from exc
    return value


def _validate_iso_date_or_datetime(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not ISO_DATE_OR_DATETIME_RE.match(value):
        raise ValueError("Must be ISO-8601 date (YYYY-MM-DD) or datetime (YYYY-MM-DDTHH:MM[:SS]).")
    norm = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(norm) if "T" in norm else date.fromisoformat(norm)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date/time: {exc}") from exc
    return value


def _parse_date(value: str) -> date:
    if "T" in value:
        return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value).date()
    return date.fromisoformat(value)


def _validate_email_list(emails: list[str], field_label: str) -> list[str]:
    cleaned: list[str] = []
    for raw in emails:
        if not isinstance(raw, str):
            raise ValueError(f"{field_label} entries must be strings.")
        addr = raw.strip()
        if "\r" in addr or "\n" in addr or not EMAIL_RE.match(addr):
            raise ValueError(f"Invalid email address in {field_label}: {addr!r}")
        cleaned.append(addr)
    return cleaned


class StrictToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ListRemindersArgs(StrictToolArgs):
    status: Literal["all", "pending", "completed"] = Field(default="pending", description="Filter by status.")
    date_from: str | None = Field(default=None, description="Inclusive start ISO-8601 date/datetime.")
    date_to: str | None = Field(default=None, description="Inclusive end ISO-8601 date/datetime.")
    limit: int = Field(default=20, ge=1, le=100, description="Max reminders to return (1-100).")

    @field_validator("limit", mode="before")
    @classmethod
    def check_limit_int(cls, v: Any) -> Any:
        return _reject_bool_for_int(v)

    @field_validator("date_from", "date_to")
    @classmethod
    def check_dates(cls, v: str | None) -> str | None:
        return _validate_iso_date_or_datetime(v)

    @model_validator(mode="after")
    def check_date_order(self) -> "ListRemindersArgs":
        if self.date_from and self.date_to and _parse_date(self.date_from) > _parse_date(self.date_to):
            raise ValueError("date_from must not be later than date_to.")
        return self


class QueryNotesDbArgs(StrictToolArgs):
    query: str = Field(..., min_length=1, max_length=200, description="Keyword search query (no raw SQL).")
    tag: str | None = Field(default=None, min_length=1, max_length=50, description="Optional tag filter.")
    limit: int = Field(default=10, ge=1, le=50, description="Max matching notes to return (1-50).")

    @field_validator("limit", mode="before")
    @classmethod
    def check_limit_int(cls, v: Any) -> Any:
        return _reject_bool_for_int(v)


class CreateReminderArgs(StrictToolArgs):
    title: str = Field(..., min_length=1, max_length=160, description="Short reminder title.")
    due_datetime: str = Field(..., description="Due ISO-8601 datetime (YYYY-MM-DDTHH:MM[:SS]).")
    notes: str | None = Field(default=None, max_length=500, description="Optional reminder notes.")
    priority: Literal["low", "medium", "high"] = Field(default="medium", description="Priority level.")

    @field_validator("due_datetime")
    @classmethod
    def check_due_datetime(cls, v: str) -> str:
        return _validate_iso_datetime(v)


class DraftEmailArgs(StrictToolArgs):
    to: list[str] = Field(..., min_length=1, max_length=10, description="Recipient email addresses (1-10).")
    subject: str = Field(..., min_length=1, max_length=200, description="Single-line email subject.")
    body: str = Field(..., min_length=1, max_length=4000, description="Plain-text local draft body.")
    cc: list[str] = Field(default_factory=list, max_length=10, description="Optional CC email addresses.")
    tone: Literal["professional", "friendly", "polite", "assertive", "casual"] | None = Field(
        default=None, description="Optional tone label."
    )

    @field_validator("to")
    @classmethod
    def check_to_emails(cls, v: list[str]) -> list[str]:
        return _validate_email_list(v, "to")

    @field_validator("cc")
    @classmethod
    def check_cc_emails(cls, v: list[str]) -> list[str]:
        return _validate_email_list(v, "cc")

    @field_validator("subject")
    @classmethod
    def check_subject_single_line(cls, v: str) -> str:
        if "\r" in v or "\n" in v:
            raise ValueError("subject must not contain newline characters.")
        return v


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[StrictToolArgs]
    access_mode: Literal["read", "write"]
    requires_confirmation: bool

    def to_schema_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "access_mode": self.access_mode,
            "requires_confirmation": self.requires_confirmation,
            "parameters": self.args_model.model_json_schema(),
        }


TOOL_REGISTRY = MappingProxyType(
    {
        "list_reminders": ToolSpec(
            name="list_reminders",
            description="List saved reminders from the local SQLite database (read-only).",
            args_model=ListRemindersArgs,
            access_mode="read",
            requires_confirmation=False,
        ),
        "query_notes_db": ToolSpec(
            name="query_notes_db",
            description="Search local notes by keyword and optional tag (read-only, no raw SQL).",
            args_model=QueryNotesDbArgs,
            access_mode="read",
            requires_confirmation=False,
        ),
        "create_reminder": ToolSpec(
            name="create_reminder",
            description="Create a reminder in the local SQLite database (requires user confirmation).",
            args_model=CreateReminderArgs,
            access_mode="write",
            requires_confirmation=True,
        ),
        "draft_email": ToolSpec(
            name="draft_email",
            description="Save an email draft to the local file outbox without sending (requires confirmation).",
            args_model=DraftEmailArgs,
            access_mode="write",
            requires_confirmation=True,
        ),
    }
)
ALLOWLISTED_TOOLS: tuple[str, ...] = tuple(TOOL_REGISTRY.keys())


class FnCallEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["tool_call", "clarify", "no_tool"]
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    question: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def check_action_fields(self) -> "FnCallEnvelope":
        if self.action == "tool_call":
            if not self.tool_name or self.arguments is None or self.question is not None:
                raise ValueError("tool_call requires tool_name and arguments (and no question).")
        elif self.action == "clarify":
            if not self.question or self.tool_name is not None or self.arguments is not None:
                raise ValueError("clarify requires a non-empty question (and no tool_name/arguments).")
        elif self.tool_name is not None or self.arguments is not None or self.question is not None:
            raise ValueError("no_tool must not include tool_name, arguments, or question.")
        return self


@dataclass(frozen=True)
class ToolValidationResult:
    ok: bool
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    requires_confirmation: bool = False
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class FnCallValidationResult:
    ok: bool
    action: Literal["tool_call", "clarify", "no_tool"] | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    question: str | None = None
    reason: str | None = None
    requires_confirmation: bool = False
    errors: tuple[str, ...] = ()


def get_tool_spec(tool_name: str) -> ToolSpec:
    if tool_name not in TOOL_REGISTRY:
        raise KeyError(f"Tool {tool_name!r} is not allowlisted. Allowed: {', '.join(ALLOWLISTED_TOOLS)}.")
    return TOOL_REGISTRY[tool_name]


def is_write_tool(tool_name: str) -> bool:
    return get_tool_spec(tool_name).access_mode == "write"


def requires_confirmation(tool_name: str) -> bool:
    return get_tool_spec(tool_name).requires_confirmation


def export_tool_schemas() -> list[dict[str, Any]]:
    return [spec.to_schema_dict() for spec in TOOL_REGISTRY.values()]


ASK_USER_TOOL_SCHEMA: dict[str, Any] = {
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
                "question": {
                    "type": "string",
                    "description": "One specific question for the user.",
                }
            },
            "required": ["question"],
        },
    },
}


def export_openai_tool_schemas(include_ask_user: bool = True) -> list[dict[str, Any]]:
    """Export allowlisted tool schemas in OpenAI/Qwen3.5 native `tools=` chat-template format."""
    schemas: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.args_model.model_json_schema(),
            },
        }
        for spec in TOOL_REGISTRY.values()
    ]
    if include_ask_user:
        schemas.append(ASK_USER_TOOL_SCHEMA)
    return schemas


_QWEN_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([\w.-]+)>\s*(.*?)</function>\s*</tool_call>\s*", re.S
)
_QWEN_PARAM_RE = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>\s*", re.S)
_QWEN_MARKER_RE = re.compile(r"</?(?:tool_call|function|parameter)|^\s*(?:[\[{]|```)", re.I)


def _schema_prop_kind(prop: dict[str, Any]) -> tuple[str | None, bool]:
    """Return `(base_json_type, is_nullable)` for a Pydantic v2 JSON Schema property."""
    if "type" in prop:
        return prop.get("type"), False
    any_of = prop.get("anyOf")
    if isinstance(any_of, list):
        is_null = any(isinstance(x, dict) and x.get("type") == "null" for x in any_of)
        non_null = [x.get("type") for x in any_of if isinstance(x, dict) and x.get("type") != "null"]
        return (non_null[0] if non_null else None), is_null
    return None, False


def parse_native_qwen_tool_call(raw_text: str) -> FnCallValidationResult:
    """Parse and strictly validate a Qwen3.5 native `<tool_call>` response (v2 `fncall`).

    - Plain text with no tool/JSON markers -> `action="no_tool"` (triggers Base-Model Fallback).
    - Valid `<tool_call><function=ask_user>...</function></tool_call>` -> `action="clarify"`.
    - Valid `<tool_call>` for an allowlisted tool -> validated via `validate_tool_call`.
    - Malformed tags, multiple calls, unallowlisted tools, or bad args -> `ok=False`.
    """
    text = raw_text.strip()
    if not text:
        return FnCallValidationResult(ok=False, errors=("payload: empty tool-call response.",))
    if not _QWEN_MARKER_RE.search(text):
        return FnCallValidationResult(ok=True, action="no_tool", reason="model_direct_response")

    pos = text.find("<tool_call>")
    if pos < 0 or _QWEN_MARKER_RE.search(text[:pos]):
        return FnCallValidationResult(
            ok=False, errors=("payload: malformed native <tool_call> wrapper.",)
        )

    calls: list[tuple[str, dict[str, Any]]] = []
    while pos < len(text):
        match = _QWEN_CALL_RE.match(text, pos)
        if not match:
            return FnCallValidationResult(
                ok=False, errors=("payload: incomplete or malformed <tool_call> block.",)
            )
        name, body = match.groups()
        props: dict[str, Any] = {}
        if name in TOOL_REGISTRY:
            props = TOOL_REGISTRY[name].args_model.model_json_schema().get("properties", {})
        elif name == "ask_user":
            props = ASK_USER_TOOL_SCHEMA["function"]["parameters"]["properties"]

        args: dict[str, Any] = {}
        offset = 0
        while offset < len(body):
            param = _QWEN_PARAM_RE.match(body, offset)
            if (
                not param
                or param[1] in args
                or re.search(r"</?(?:parameter|function|tool_call)", param[2])
            ):
                return FnCallValidationResult(
                    ok=False,
                    action="tool_call",
                    tool_name=name,
                    errors=("payload: malformed or duplicate <parameter> tag.",),
                )
            key, raw_val = param[1], param[2].strip()
            kind, is_nullable = _schema_prop_kind(props.get(key, {}))
            val: Any = raw_val
            if is_nullable and raw_val in {"null", "None", ""}:
                val = None
            elif kind == "boolean" and raw_val in {"True", "False"}:
                val = raw_val == "True"
            elif kind in {"integer", "number", "boolean", "object", "array"}:
                try:
                    val = json.loads(raw_val)
                except (ValueError, RecursionError):
                    pass
            args[key] = val
            offset = param.end()
        calls.append((name, args))
        pos = match.end()

    if len(calls) != 1:
        return FnCallValidationResult(
            ok=False,
            action="tool_call",
            errors=(f"payload: expected exactly 1 tool call, got {len(calls)}.",),
        )

    tool_name, tool_args = calls[0]
    if tool_name == "ask_user":
        extra_keys = set(tool_args.keys()) - {"question"}
        q = tool_args.get("question")
        if extra_keys or not isinstance(q, str) or not q.strip():
            return FnCallValidationResult(
                ok=False,
                action="clarify",
                errors=("ask_user: requires a single non-empty string 'question' parameter.",),
            )
        return FnCallValidationResult(ok=True, action="clarify", question=q.strip())

    res = validate_tool_call(tool_name, tool_args)
    if not res.ok:
        return FnCallValidationResult(
            ok=False,
            action="tool_call",
            tool_name=tool_name,
            requires_confirmation=res.requires_confirmation,
            errors=res.errors,
        )
    return FnCallValidationResult(
        ok=True,
        action="tool_call",
        tool_name=res.tool_name,
        arguments=res.arguments,
        requires_confirmation=res.requires_confirmation,
    )


def _format_errors(exc: ValidationError) -> tuple[str, ...]:
    return tuple(
        f"{'.'.join(str(p) for p in e.get('loc', ())) or '<root>'}: {e.get('msg', 'validation error')}"
        for e in exc.errors()
    )


def validate_tool_call(tool_name: str, arguments: dict[str, Any] | str) -> ToolValidationResult:
    if not isinstance(tool_name, str) or tool_name not in TOOL_REGISTRY:
        return ToolValidationResult(
            ok=False,
            tool_name=tool_name if isinstance(tool_name, str) else None,
            errors=(f"tool_name: {tool_name!r} is not allowlisted. Allowed: {', '.join(ALLOWLISTED_TOOLS)}.",),
        )
    parsed: Any = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return ToolValidationResult(
                ok=False, tool_name=tool_name, errors=(f"arguments: malformed JSON ({exc.msg} at pos {exc.pos}).",)
            )
    if not isinstance(parsed, dict):
        return ToolValidationResult(
            ok=False, tool_name=tool_name, errors=(f"arguments: expected a JSON object, got {type(parsed).__name__}.",)
        )
    spec = TOOL_REGISTRY[tool_name]
    try:
        validated = spec.args_model.model_validate(parsed)
    except ValidationError as exc:
        return ToolValidationResult(
            ok=False, tool_name=tool_name, requires_confirmation=spec.requires_confirmation, errors=_format_errors(exc)
        )
    return ToolValidationResult(
        ok=True,
        tool_name=spec.name,
        arguments=validated.model_dump(),
        requires_confirmation=spec.requires_confirmation,
    )


def validate_fncall_output(
    payload: dict[str, Any] | str,
    *,
    allow_native_qwen: bool = False,
) -> FnCallValidationResult:
    if allow_native_qwen and isinstance(payload, str):
        stripped = payload.strip()
        if not stripped.startswith("{"):
            return parse_native_qwen_tool_call(stripped)

    parsed: Any = payload
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            return FnCallValidationResult(
                ok=False, errors=(f"payload: malformed JSON ({exc.msg} at pos {exc.pos}).",)
            )
    if not isinstance(parsed, dict):
        return FnCallValidationResult(
            ok=False, errors=(f"payload: expected a JSON object, got {type(parsed).__name__}.",)
        )
    try:
        env = FnCallEnvelope.model_validate(parsed)
    except ValidationError as exc:
        return FnCallValidationResult(ok=False, errors=_format_errors(exc))

    if env.action == "tool_call":
        assert env.tool_name is not None and env.arguments is not None
        res = validate_tool_call(env.tool_name, env.arguments)
        if not res.ok:
            return FnCallValidationResult(
                ok=False, action="tool_call", tool_name=env.tool_name,
                requires_confirmation=res.requires_confirmation, errors=res.errors,
            )
        return FnCallValidationResult(
            ok=True, action="tool_call", tool_name=res.tool_name,
            arguments=res.arguments, requires_confirmation=res.requires_confirmation,
        )
    return FnCallValidationResult(ok=True, action=env.action, question=env.question, reason=env.reason)


# =============================================================================
# Milestone 9: Safe Local Mock-Tool Execution Backends (SQLite + File Outbox)
# =============================================================================

DEFAULT_MOCK_STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "mock_store"
DEFAULT_SQLITE_PATH = DEFAULT_MOCK_STORE_DIR / "assistant.db"
DEFAULT_OUTBOX_DIR = DEFAULT_MOCK_STORE_DIR / "outbox"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class LocalToolStore:
    """Safe local SQLite + file-outbox mock backend for the four allowlisted tools.

    Security invariants:
    - All SQLite queries use strictly parameterized `?` placeholders (never interpolated SQL).
    - `draft_email` writes only safe generated filenames inside resolved `outbox_dir` (never sends email).
    - `execute_validated_tool` re-validates via `validate_tool_call` and refuses any write tool
      unless `confirmed=True` is explicitly passed.
    """

    def __init__(
        self,
        db_path: Path | str = DEFAULT_SQLITE_PATH,
        outbox_dir: Path | str = DEFAULT_OUTBOX_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        self.outbox_dir = Path(outbox_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_datetime TEXT NOT NULL,
                    notes TEXT,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tag TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def seed_demo_data(self, force: bool = False) -> dict[str, int]:
        """Populate deterministic local demo reminders and notes if empty (or `force=True`)."""
        with self._connect() as conn:
            if force:
                conn.execute("DELETE FROM reminders")
                conn.execute("DELETE FROM notes")
            rem_count = int(conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0])
            note_count = int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
            if rem_count == 0:
                conn.executemany(
                    """
                    INSERT INTO reminders (title, due_datetime, notes, priority, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("Submit Q4 architecture review", "2026-12-16T10:00:00", "Include VRAM benchmarks", "high", "pending", "2026-12-10T09:00:00Z"),
                        ("Team standup sync", "2026-12-17T09:30:00", "Share adapter swap latency", "medium", "pending", "2026-12-10T09:15:00Z"),
                        ("Renew cloud sandbox keys", "2026-12-09T16:00:00", "Completed before freeze", "low", "completed", "2026-12-01T11:00:00Z"),
                    ],
                )
            if note_count == 0:
                conn.executemany(
                    """
                    INSERT INTO notes (title, content, tag, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            "Q4 Budget Meeting Notes",
                            "Finance approved $45,000 for local workstation upgrades and froze external vendor contracts until January 15. Ananya will circulate the updated forecast by Friday, and Rohan will confirm GPU procurement quotes.",
                            "finance",
                            "2026-12-11T14:30:00Z",
                        ),
                        (
                            "API Latency Retrospective",
                            "Streaming endpoint p95 dropped from 840 ms to 310 ms after moving the embedding router to CPU and keeping all four LoRA adapters loaded in VRAM. Next action: add automated SSE disconnect tests.",
                            "engineering",
                            "2026-12-12T11:00:00Z",
                        ),
                        (
                            "Hyderabad Travel Logistics",
                            "Flight AI-542 departs at 07:15 AM from Terminal 2. Hotel reservation is confirmed near HITEC City; remember to bring the conference badge confirmation.",
                            "travel",
                            "2026-12-13T08:00:00Z",
                        ),
                    ],
                )
            conn.commit()
        return {"reminders": self.count_reminders(), "notes": self.count_notes()}

    def add_note(self, title: str, content: str, tag: str | None = None, created_at: str | None = None) -> int:
        """Insert a note via parameterized SQL (helpful for tests & demo fixtures)."""
        ts = created_at or _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO notes (title, content, tag, created_at) VALUES (?, ?, ?, ?)",
                (title, content, tag, ts),
            )
            conn.commit()
            return int(cur.lastrowid)

    def count_reminders(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0])

    def count_notes(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])

    def count_outbox_drafts(self) -> int:
        return len(list(self.outbox_dir.glob("draft_*.json")))

    def execute_list_reminders(self, args: dict[str, Any]) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if args["status"] != "all":
            clauses.append("status = ?")
            params.append(args["status"])
        if args.get("date_from"):
            d_from = args["date_from"]
            clauses.append("substr(due_datetime, 1, 10) >= ?" if "T" not in d_from else "due_datetime >= ?")
            params.append(d_from)
        if args.get("date_to"):
            d_to = args["date_to"]
            clauses.append("substr(due_datetime, 1, 10) <= ?" if "T" not in d_to else "due_datetime <= ?")
            params.append(d_to)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(args["limit"]))
        query_sql = (
            "SELECT id, title, due_datetime, notes, priority, status, created_at "
            f"FROM reminders {where_sql} ORDER BY due_datetime ASC LIMIT ?"
        )
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query_sql, params).fetchall()]
        return {
            "tool": "list_reminders",
            "untrusted_document_data": True,
            "count": len(rows),
            "reminders": rows,
        }

    def execute_query_notes_db(self, args: dict[str, Any]) -> dict[str, Any]:
        escaped = f"%{_escape_like(args['query'])}%"
        clauses = ["(title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\' OR COALESCE(tag, '') LIKE ? ESCAPE '\\')"]
        params: list[Any] = [escaped, escaped, escaped]
        if args.get("tag"):
            clauses.append("LOWER(COALESCE(tag, '')) = LOWER(?)")
            params.append(args["tag"])
        params.append(int(args["limit"]))
        query_sql = (
            "SELECT id, title, content, tag, created_at FROM notes "
            f"WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?"
        )
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query_sql, params).fetchall()]
        return {
            "tool": "query_notes_db",
            "untrusted_document_data": True,
            "count": len(rows),
            "notes": rows,
        }

    def execute_create_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        created_at = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reminders (title, due_datetime, notes, priority, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (args["title"], args["due_datetime"], args.get("notes"), args["priority"], created_at),
            )
            conn.commit()
            row_id = int(cur.lastrowid)
        return {
            "tool": "create_reminder",
            "status": "created",
            "reminder": {
                "id": row_id,
                "title": args["title"],
                "due_datetime": args["due_datetime"],
                "notes": args.get("notes"),
                "priority": args["priority"],
                "status": "pending",
                "created_at": created_at,
            },
        }

    def execute_draft_email(self, args: dict[str, Any]) -> dict[str, Any]:
        created_at = _utc_now_iso()
        draft_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:12]}"
        file_name = f"draft_{draft_id}.json"
        outbox_root = self.outbox_dir.resolve()
        target_path = (outbox_root / file_name).resolve()
        if target_path.parent != outbox_root:
            raise PermissionError("Refused to write email draft outside configured local outbox directory.")
        payload = {
            "draft_id": draft_id,
            "status": "saved_local_draft_not_sent",
            "sent": False,
            "created_at": created_at,
            "to": list(args["to"]),
            "cc": list(args.get("cc", [])),
            "subject": args["subject"],
            "body": args["body"],
            "tone": args.get("tone"),
        }
        target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {
            "tool": "draft_email",
            "status": "saved_local_draft",
            "sent": False,
            "draft_id": draft_id,
            "file_name": file_name,
            "file_path": str(target_path),
            "draft": payload,
        }

    def execute_validated_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | str,
        *,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Validate tool call strictly against M3 schemas and enforce write-confirmation gate."""
        res = validate_tool_call(tool_name, arguments)
        if not res.ok or res.tool_name is None or res.arguments is None:
            raise ValueError(f"Tool call rejected by schema validation: {'; '.join(res.errors)}")
        if res.requires_confirmation and not confirmed:
            raise PermissionError(
                f"Write tool {res.tool_name!r} requires explicit user confirmation before execution."
            )
        if res.tool_name == "list_reminders":
            return self.execute_list_reminders(res.arguments)
        if res.tool_name == "query_notes_db":
            return self.execute_query_notes_db(res.arguments)
        if res.tool_name == "create_reminder":
            return self.execute_create_reminder(res.arguments)
        if res.tool_name == "draft_email":
            return self.execute_draft_email(res.arguments)
        raise KeyError(f"Tool {res.tool_name!r} is not allowlisted.")


def create_isolated_store(base_dir: Path | str, seed: bool = True) -> LocalToolStore:
    """Create an isolated SQLite + file-outbox store inside `base_dir` (ideal for `pytest` `tmp_path`)."""
    root = Path(base_dir)
    store = LocalToolStore(db_path=root / "assistant.db", outbox_dir=root / "outbox")
    if seed:
        store.seed_demo_data()
    return store
