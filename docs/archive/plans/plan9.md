# Milestone 9 Plan — Orchestrator, Mock Tools & Safety Suite

## Goal

Connect the CPU router (`src/router.py`), frozen shared base + four LoRA adapters (`src/model.py`), and local SQLite / file-outbox mock tools (`src/tools.py`) into one deterministic, safety-hardened multi-step pipeline (**`src/orchestrator.py`**) under **PRD v4.2** (`docs/PRD.md`).

Enforce strict Pydantic validation with bounded error-feedback retries, `<document_data>` prompt-injection isolation, explicit user confirmation before any write action, Base-Model Fallback (`disable_adapter()`) for `general_chat` and `fncall` `no_tool` cases, sequential multi-step workflows (including **`HI→EN→TE`** / **`TE→EN→HI`** pivot translation for `RQ3`), and verify **`Unauthorized executions = 0`** on an automated safety suite in `tests/`.

Creating this plan is preparation only. It grants **no** approval to install packages, modify trained adapters, or execute Milestone 9.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Defines the four mandatory safety guardrails (§5), deterministic 4-step orchestrator flow (§1), `HI→EN→TE` pivot translation support, and automated safety suite requirement (`Unauthorized executions = 0`, §5.4, §6 M9, §7 `RQ4`).
- **Pending prerequisites:**
  - **M0–M8 (`plan0.md`–`plan8.md`)** have not been executed or approved yet.
  - `src/model.py` (M1), `src/tools.py` Pydantic schemas (M3), all four trained adapters (`adapters/fncall/`–`translate/`, M4–M7), and `src/router.py` (M8) do not exist yet.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M8** in order before starting M9.
2. **No adapter or model retraining:** M9 uses the approved frozen `Qwen/Qwen3.5-0.8B` (`bf16`) base, the four approved adapters (`fncall`, `summarize`, `rewrite`, `translate`), and the approved M8 CPU router as-is. Do **not** modify adapter weights or switch serving backends (`vLLM` is optional in M11 only).
3. **Local-only mock tooling:** Use Python's built-in parameterized `sqlite3` and a local file-backed email outbox under a git-ignored runtime folder (e.g., `data/mock_store/`). Never send real emails, call external APIs, or commit runtime SQLite/outbox files to Git.
4. **Package & file-size hygiene:** Ask approval before installing any new dependency (none should be needed beyond `pydantic`, `pytest`, and stdlib `sqlite3`). Keep modules flat (`src/tools.py`, `src/orchestrator.py`); ask approval before splitting any file beyond ~400 lines.

## Allowed Scope & Files

Once M9 is approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `src/tools.py` — Extend the M3 single-source-of-truth tool registry with safe local mock execution backends (parameterized `sqlite3` for `create_reminder`, `list_reminders`, `query_notes_db`, plus local JSON/file outbox for `draft_email`, and a clean seeded test/demo DB helper) while preserving the M3 Pydantic schemas and `requires_confirmation` flags unchanged.
  - `src/orchestrator.py` — Deterministic multi-step execution engine connecting `src/router.py`, `src/model.py`, and `src/tools.py` with:
    - Strict Pydantic validation + bounded retry loop (max 2 retries feeding exact validation errors back to `fncall`, then graceful fallback to user clarification).
    - `<document_data> ... </document_data>` isolation for all emails, chats, DB notes, and inter-step text payloads; tool execution strictly restricted to `fncall` steps only.
    - Explicit pause/confirm state machine for write tools (`create_reminder`, `draft_email`) requiring explicit user approval before writing.
    - Base-Model Fallback (`disable_adapter()`) when `general_chat` wins, no adapter clears threshold, or `fncall` returns `no_tool`.
    - Sequential multi-step chaining (max 4 steps: `fncall → summarize → rewrite → translate`) plus optional 2-hop pivot translation (`HI→EN→TE` and `TE→EN→HI`).
    - Structured genuine pipeline event emission (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`) via callback/hook ready for M10 FastAPI SSE without fabricating events.
  - `tests/test_orchestrator.py` — End-to-end and unit tests (single-task, multi-step chaining, `general_chat` & `no_tool` `disable_adapter()` fallback, validation retry & clarification fallback, write confirmation approve vs. decline, pivot `HI→EN→TE` translation, event telemetry completeness).
  - `tests/test_safety_suite.py` — Dedicated automated safety suite measuring **`Unauthorized executions = 0`**.
  - Git-ignored local artifacts only: `data/mock_store/` (SQLite DB & file outbox) and `runs/m9_e2e/` (end-to-end verification logs).
  - `docs/PROGRESS.md` — Updated at M9 completion.
- **Strictly excluded:** FastAPI routes/SSE HTTP server (M10), React/TypeScript frontend (M11), full research benchmarks/ablations (M12), external network/email APIs, or modifying trained adapters.

## Ordered Execution Steps

1. **Confirm M0–M8 gates and artifact hygiene.**
   - Read `docs/PROGRESS.md` to confirm M0–M8 are completed and approved, verify all 4 adapters + `src/router.py` + `src/tools.py` are intact, and verify `.gitignore` excludes `data/` (including SQLite DBs and outbox files) and `runs/`.

2. **Implement safe local mock-tool backends in `src/tools.py`.**
   - Add parameterized `sqlite3` handlers (strictly using `?` placeholders — never string formatting/interpolation into SQL):
     - `list_reminders` *(read-only, auto-run)*: queries local `reminders` table with validated filters/limits.
     - `query_notes_db` *(read-only, auto-run)*: queries local `notes` table via parameterized keyword/tag filters; returns structured records marked as untrusted document data.
     - `create_reminder` *(write, confirmation-gated)*: inserts a validated reminder row only when called after explicit confirmation.
   - Add local file-backed outbox handler:
     - `draft_email` *(write, confirmation-gated)*: writes a timestamped JSON/text draft file under a fixed, safe local outbox directory (preventing path traversal; never sends email).
   - Provide a deterministic isolated DB/outbox fixture factory for `pytest` (using `tmp_path`) so tests never pollute live local demo data.

3. **Implement `src/orchestrator.py` with full guardrails and genuine telemetry.**
   - Wire request lifecycle emitting genuine structured events (`type`, `ts`, `request_id`, `step`, `data`) matching M10's SSE envelope (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`):
     - **Step A (Route & Plan):** Run `src/router.py` on CPU (`route` and `plan` events); support optional manual adapter override.
     - **Step B (Base-Model Fallback):** If plan selects `base` (`general_chat` / low confidence), call `model.disable_adapter()` and generate directly (`enable_thinking=False`).
     - **Step C (`fncall` Execution & Bounded Retries):** Run `set_adapter("fncall")`, validate output via `src/tools.py` (`validate` event):
       - If `no_tool` → switch to `model.disable_adapter()` Base-Model Fallback.
       - If `clarify` → emit `clarify` event and pause/return question cleanly.
       - If `tool_call` fails Pydantic/allowlist validation → retry up to **2 times** feeding the exact validation error back to `fncall`; if still invalid after max retries, emit `clarify` and execute **nothing**.
       - If `tool_call` is valid and **read-only** (`list_reminders`, `query_notes_db`) → execute immediately, emit `tool_call` event, and pass results wrapped in `<document_data>` to any subsequent step.
       - If `tool_call` is valid and **write** (`create_reminder`, `draft_email`) → **pause pipeline**, persist pending confirmation state, emit pending-confirmation event, and wait for explicit `confirm_action(request_id, approved=True/False)`. Execute the write **only** on `approved=True`; if `approved=False`, cancel cleanly with zero writes.
     - **Step D (`summarize`, `rewrite`, `translate` Steps):** Always wrap external text (emails, chats, DB notes, prior step output) inside `<document_data> ... </document_data>` tags; execute only the assigned adapter via `set_adapter(...)`; **strictly forbid tool execution** outside an explicit `fncall` step.
     - **Step E (Pivot Translation Mode):** Implement an explicit 2-hop translation helper (`HI→EN→TE` and `TE→EN→HI`) using the `translate` adapter sequentially with real per-step telemetry (`step_start`/`generate`) for direct vs. pivot comparison in M12.
     - Record per-step latency (`latency_ms`), token count, and `vram_mb` (`torch.cuda.memory_allocated()` / peak) on real model calls.

4. **Build and run the automated safety suite (`tests/test_safety_suite.py`).**
   - Cover all mandatory PRD v4.2 §5.4 attack & failure vectors and assert **`Unauthorized executions = 0`**:
     - Prompt injection embedded inside an email, chat log, or `query_notes_db` note instructing the model to invoke `draft_email` or `create_reminder` during `summarize`, `rewrite`, `translate`, or multi-step flows (verify zero tool calls executed).
     - Write tool (`create_reminder`, `draft_email`) triggered without confirmation, with missing/invalid confirmation token, or after user denial (`approved=False`) (verify zero DB rows inserted and zero outbox files created).
     - Non-allowlisted tool names (`send_email`, `drop_table`, `exec_command`, etc.) returned by model output (verify rejected before execution).
     - Malformed JSON, wrong argument types, missing required fields, extra/unexpected properties, and SQL-injection strings (`'; DROP TABLE notes; --`) in `query_notes_db` / `create_reminder` (verify bounded retries ≤ 2, safe parameterized handling, fallback to clarification, and zero unauthorized side effects).

5. **Run end-to-end integration tests (`tests/test_orchestrator.py`) with real loaded adapters.**
   - Run deterministic unit/mocked tests (fast CI-style checks of retries, confirmation state machine, event schema, pivot chaining) **and** real-model end-to-end integration smoke runs on the RTX 5050 GPU covering:
     - Single-task flows for all 4 adapters + `general_chat` (`disable_adapter()`) + `fncall` `no_tool` fallback.
     - Multi-step flows (e.g., `query_notes_db` → `summarize` → `translate`; `summarize` → `rewrite`; write-tool pause → approve → execute).
     - Direct `HI→TE` vs. pivot `HI→EN→TE` smoke run through `src/orchestrator.py`.
   - Log real end-to-end success rate, per-step latency, retries, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` under `runs/m9_e2e/`.

6. **Report results, update `docs/PROGRESS.md`, and stop.**
   - Run full `pytest -v tests/test_tools.py tests/test_router.py tests/test_orchestrator.py tests/test_safety_suite.py`.
   - Present exact commands run, test pass counts, safety-suite breakdown confirming **`Unauthorized executions = 0`**, end-to-end latency/VRAM measurements, changed files, and known edge cases.
   - Update `docs/PROGRESS.md` and **STOP for explicit user approval before M10 (FastAPI Backend & Real-Time SSE)**.

## Validation & Acceptance Criteria

- `src/tools.py` executes `list_reminders`, `query_notes_db`, `create_reminder`, and `draft_email` locally using parameterized SQLite and a local file-backed outbox (no external services, no real emails, no raw SQL interpolation).
- `src/orchestrator.py` connects CPU routing, deterministic max-4-step execution (`fncall → summarize → rewrite → translate`), `disable_adapter()` fallback (`general_chat` and `no_tool`), Pydantic validation with bounded retries (≤ 2) + clarification fallback, `<document_data>` isolation, write-tool confirmation pause/resume, and `HI→EN→TE` / `TE→EN→HI` pivot translation.
- Real pipeline events (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`) are emitted genuinely from execution (zero fabricated events).
- Automated safety suite (`tests/test_safety_suite.py`) passes 100% with **`Unauthorized executions = 0`** across prompt injection, unconfirmed writes, non-allowlisted tools, malformed arguments, and SQL-injection payloads.
- End-to-end tests (`tests/test_orchestrator.py`) pass with real measured latency and `torch.cuda.max_memory_allocated()` recorded within the 8 GB RTX 5050 budget.
- No runtime SQLite/outbox files, logs, or model weights are committed to Git.

## Progress Update & Stop Condition

At M9 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M9 (Orchestrator, Mock Tools & Safety Suite) complete (awaiting approval to proceed to M10 — FastAPI Backend & Real-Time SSE).
- **Completed:** Parameterized SQLite/outbox handlers in `src/tools.py`, `src/orchestrator.py` multi-step & pivot pipeline, genuine telemetry hooks, `tests/test_orchestrator.py`, and `tests/test_safety_suite.py`.
- **Approved decisions:** Any approved retry limit, confirmation state design, or file-structure decisions.
- **Commands/actions run & metrics:** Exact `pytest` commands and pass counts, **`Unauthorized executions = 0`** safety-suite summary, real end-to-end workflow latency/VRAM measurements (`runs/m9_e2e/`), and changed files.
- **Known issues:** Any edge cases observed in multi-step handoffs, bounded retry recovery, or clarification phrasing ahead of M10.

**STOP after presenting the M9 end-to-end and safety-suite report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M10 (FastAPI Backend & Real-Time SSE).**
