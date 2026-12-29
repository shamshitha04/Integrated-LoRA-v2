# Milestone 3 Plan — Local Tool Registry (Single Source of Truth)

## Goal

Define the allowlisted local mock tools (`create_reminder`, `list_reminders`, `draft_email`, `query_notes_db`), their strict **Pydantic** argument schemas, their read-only vs. write-confirmation metadata, and a unified validation helper in **`src/tools.py`** under **PRD v4.2** (`docs/PRD.md`). This single source of truth will later power `fncall` synthetic data validation and prompt schemas (**M4**), runtime validation with bounded error-feedback retries (**M9**), and approval cards in the UI (**M10–M11**).

This milestone implements **schemas, registry metadata, validation helpers, and unit tests only**. It does **not** implement SQLite/outbox execution handlers (M9), generate final `fncall` training data (M4), download datasets/models, or run training. Creating this plan is preparation only.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Requires strict Pydantic validation in `src/tools.py` for four allowlisted local tools, explicitly separating read-only tools (`list_reminders`, `query_notes_db`) from write tools requiring user confirmation (`create_reminder`, `draft_email`).
- **Pending prerequisites:**
  - **M0 (`plan0.md`)**, **M1 (`plan1.md`)**, and **M2 (`plan2.md`)** have not been executed or approved yet.
  - Availability of `pydantic` (v2) and `pytest` in `.venv` has not yet been audited in M0.
  - `src/` and `tests/` directories do not exist yet.
- **Note on legacy plans:** In the superseded Oct 27 plan set, this milestone was numbered `M2b_plan.md` (and `M3_plan.md` was adapter training). Under PRD v4.2, the Local Tool Registry is **M3**, preceding M4 (`fncall` adapter training).

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0**, **M1**, and **M2** in order before starting M3.
2. **Dependency gate:** If `pydantic` or `pytest` is missing or incompatible in `.venv` (from M0's audit), list the exact package versions and request explicit user approval before installing them.
3. **Contract sign-off before coding:** Before writing `src/tools.py`, present the proposed exact field names, types, optionality, string/date/limit constraints, and `tool_call` / `clarify` / `no_tool` envelope shape to the user for quick confirmation so M4's synthetic data matches the approved schema from day one.
4. **No scope creep:** Do **not** download datasets/models, generate final `fncall` training examples, implement SQLite/file-outbox handlers, or touch orchestrator/API/frontend code during M3.

## Allowed Scope & Files

Once M3 is approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `src/tools.py` — Single source of truth for:
    - Strict Pydantic argument models for the 4 allowlisted tools (`extra="forbid"`, explicit field types, descriptions, and input bounds).
    - Tool registry metadata mapping each tool name to its Pydantic model, description, exported JSON Schema (`model_json_schema()`), and safety classification (`is_write` / `requires_confirmation`: `False` for `list_reminders` and `query_notes_db`; `True` for `create_reminder` and `draft_email`).
    - Validation entry point (validating a tool name + arguments dict or raw JSON string against the allowlist and Pydantic schema, returning structured, human/model-readable validation errors usable by M9's bounded retry loop and M4's dataset validator).
    - Optional unified `fncall` action schema (`tool_call` | `clarify` | `no_tool`) aligned with M2/M4's `fncall` prompt format.
  - `tests/test_tools.py` — Comprehensive unit tests covering all schemas, allowlist enforcement, safety classification, and error-reporting behavior.
  - `docs/PROGRESS.md` — Updated at M3 completion.
- **Strictly excluded:** SQLite database creation/queries, file-outbox writers, prompt-injection orchestrator logic (M9), `scripts/prep.py`, datasets (`data/`), model code, or external service integrations (no `send_email`, no arbitrary SQL, no filesystem path arguments).

## Ordered Execution Steps

1. **Confirm M0–M2 gates and dependencies.**
   - Read `docs/PROGRESS.md` to confirm M0, M1, and M2 are completed and explicitly approved, and confirm `pydantic` and `pytest` availability (asking approval before installing if missing).

2. **Propose and lock the exact tool contracts.**
   - Present the exact proposed Pydantic fields, types, required vs. optional parameters, validation bounds, and safety classification for each of the four allowlisted tools:
     - **`list_reminders`** *(Read-only, `requires_confirmation=False`)* — e.g., optional status/date-range filter and bounded `limit`.
     - **`query_notes_db`** *(Read-only, `requires_confirmation=False`)* — structured search fields only (e.g., keyword query, optional tag/category, bounded `limit`); **strictly no raw SQL strings**.
     - **`create_reminder`** *(Write, `requires_confirmation=True`)* — e.g., non-empty `title`, validated `due_datetime` / ISO date-time string, optional `notes`/`priority`.
     - **`draft_email`** *(Write, `requires_confirmation=True`)* — local outbox draft only (never sends real email); e.g., validated recipient address(es), non-empty `subject`, non-empty `body`, optional `cc`/tone metadata; **strictly no file-path or SMTP/send parameters**.
   - Also align the `fncall` response modes (`tool_call`, `clarify`, `no_tool`) with the prompt contract defined in M2 so M4 synthetic examples and M9 runtime parsing share one contract.

3. **Implement `src/tools.py` as the single source of truth.**
   - Implement strict Pydantic v2 models (`ConfigDict(extra="forbid", str_strip_whitespace=True)` where appropriate) with clear field descriptions so `model_json_schema()` produces clean, compact JSON Schemas for `fncall` prompts.
   - Implement an immutable tool registry exposing:
     - `ALLOWLISTED_TOOLS` / tool lookup by exact name
     - `is_write_tool(tool_name)` / `requires_confirmation(tool_name)`
     - `export_tool_schemas()` (JSON-serializable list/dict of tool definitions for M4 prompts & evaluation)
     - `validate_tool_call(tool_name, arguments)` (validates allowlist membership, JSON parsing if raw string, and strict Pydantic field validation; returns normalized validated arguments or structured error details suitable for M9's bounded retry prompt).
   - Keep `src/tools.py` flat, concise (well under 400 lines), and free of any database/filesystem I/O or side effects.

4. **Write and run unit tests in `tests/test_tools.py`.**
   - Test all four tools thoroughly with `pytest`:
     - Valid minimal and full calls for `create_reminder`, `list_reminders`, `draft_email`, and `query_notes_db`.
     - Missing required fields rejected with clear field-level validation errors.
     - Wrong types (e.g., non-integer limit, invalid date/email format, empty whitespace-only required strings) rejected.
     - Unexpected/extra properties rejected (`extra="forbid"`).
     - Malformed JSON argument strings rejected cleanly without crashing.
     - Unknown / non-allowlisted tool names (e.g., `send_email`, `delete_all`, `run_sql`) rejected.
     - Explicit assertions that `list_reminders` and `query_notes_db` are read-only (`requires_confirmation == False`) while `create_reminder` and `draft_email` are write tools (`requires_confirmation == True`).
     - JSON-serializability check on `export_tool_schemas()` (round-trip `json.dumps` / `json.loads`).
   - Run `.venv/bin/python -m pytest -v tests/test_tools.py` and verify 100% pass rate.

5. **Verify M4/M9 downstream readiness and present approval report.**
   - Confirm `src/tools.py` can be imported directly by both M4 (`fncall` synthetic data validation & prompt formatting) and M9 (orchestrator validation & write-confirmation gating) with zero schema duplication.
   - Report exact commands run, `pytest` output, exported JSON Schema summary, files created (`src/tools.py`, `tests/test_tools.py`), and any open schema questions.
   - Update `docs/PROGRESS.md` and propose **M4 (`fncall` Adapter Training & Evaluation)** as the single next step.

## Validation & Acceptance Criteria

- `src/tools.py` defines all four required tools (`create_reminder`, `list_reminders`, `draft_email`, `query_notes_db`) with strict Pydantic schemas as the single source of truth.
- Read-only tools (`list_reminders`, `query_notes_db`) and write tools requiring explicit user confirmation (`create_reminder`, `draft_email`) are explicitly separated in registry metadata and verified by unit tests.
- No unsafe capabilities exist in the registry (no real email sending, no arbitrary SQL parameter, no arbitrary filesystem paths, no external APIs).
- `tests/test_tools.py` passes completely via `pytest`, proving rejection of unknown tools, malformed JSON, missing required fields, wrong types, invalid bounds, and extra/unexpected fields, while returning structured validation errors suitable for M9 retries.
- Exported schemas are JSON-serializable and ready for M4 `fncall` prompt/data validation with zero duplicate definitions.
- Zero datasets downloaded, zero `fncall` training data generated, zero SQLite/outbox handlers implemented, and zero training runs executed.

## Progress Update & Stop Condition

At M3 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M3 complete (awaiting approval to proceed to M4 — `fncall` adapter).
- **Completed:** Implemented `src/tools.py` (4 strict Pydantic schemas, read/write confirmation split, validation helper, JSON Schema export) and `tests/test_tools.py` (all tests passing).
- **Approved decisions:** Exact approved tool schemas, argument constraints, and `fncall` action envelope (`tool_call` / `clarify` / `no_tool`), plus any approved `pydantic`/`pytest` installs.
- **Commands/actions run:** Exact `pytest` command and pass summary, files created (`src/tools.py`, `tests/test_tools.py`).
- **Known issues:** Any edge cases or schema fields flagged for M4 synthetic data generation or M9 SQLite mapping.

**STOP after presenting the verified tool registry, schemas, and `pytest` results and updating `docs/PROGRESS.md`. Wait for explicit user approval of all tool schemas before finalizing `fncall` data or starting M4.**
