# Milestone 10 Plan — FastAPI Backend & Real-Time SSE

## Goal

Expose the M9 deterministic orchestrator (`src/orchestrator.py`), M8 CPU router (`src/router.py`), M3/M9 local mock tools (`src/tools.py`), and shared frozen **`Qwen/Qwen3.5-0.8B`** (`bf16` HF `PEFT`) base + four LoRA adapters (`src/model.py`) over a local **FastAPI** backend (**`src/api.py`**) with **real-time Server-Sent Events (SSE)**, single-GPU FIFO request queueing, manual-override passthrough, and explicit write-tool confirmation endpoints under **PRD v4.2** (`docs/PRD.md`).

All streamed SSE events (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`) must be emitted **genuinely** from real pipeline execution — never fabricated progress events.

Creating this plan is preparation only. It grants **no** approval to install packages (`fastapi`, `uvicorn`, `httpx`), create `src/api.py`, or execute Milestone 10.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Defines the FastAPI REST + SSE interface (`POST /api/requests`, `GET /api/requests/{id}/events`), confirmation endpoints, single-GPU request queueing, and genuine pipeline telemetry driving the M11 React + TypeScript UI (§1, §6 M10).
- **Pending prerequisites:**
  - **M0–M9 (`plan0.md`–`plan9.md`)** have not been executed or approved yet.
  - `src/model.py`, `src/tools.py`, `src/router.py`, `src/orchestrator.py`, and all four trained adapters do not exist yet.
  - Availability of `fastapi`, `uvicorn`, and `httpx` in `.venv` has not yet been audited in M0.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M9** in order (including `Unauthorized executions = 0` on M9's `tests/test_safety_suite.py`) before starting M10.
2. **Dependency approval gate:** If `fastapi`, `uvicorn`, or `httpx` (for async/SSE testing) is missing from `.venv`, list exact package names/reasons and obtain explicit user approval before installing them.
3. **No fabricated events & no serving-stack switch:**
   - Every SSE event must originate directly from real `src/orchestrator.py` / `src/router.py` / `src/model.py` / `src/tools.py` callbacks.
   - Keep pure **HF `PEFT` (`bf16`)** serving in M10 (`vLLM` is an optional, separately approval-gated evaluation in M11 only).
4. **Local-only security & file hygiene:**
   - Bind to `127.0.0.1` by default, restrict CORS explicitly to local M11 dev origins (`http://localhost:5173`, `http://127.0.0.1:5173`), and never log or return `HF_TOKEN` or secrets.
   - Keep `src/api.py` flat (≤ ~400 lines; ask before splitting). Do not modify trained adapter weights or bypass M9 safety guardrails.

## Allowed Scope & Files

Once M10 (and any required package installs) are approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `src/api.py` — FastAPI app, lifespan model/router loader, single-GPU async FIFO request queue + worker, per-request SSE event replay buffer + live `text/event-stream` generator, confirmation endpoint, health/status endpoints, and localhost CORS config.
  - `tests/test_api.py` — Automated API & SSE integration test suite (queue serialization, SSE framing & genuine event ordering, manual override, `general_chat`/`no_tool` fallback, write-tool confirmation approve/deny/404/409, error/retry streaming, malformed input validation).
  - Optional small non-secret config in `configs/` (e.g., `configs/api.yaml`) only if needed for host/port/CORS/queue limits.
  - Git-ignored local artifacts only: `runs/m10_api/` (live SSE smoke verification logs & latency/VRAM measurements).
  - `docs/PROGRESS.md` — Updated at M10 completion.
- **Strictly excluded:** React/TypeScript frontend code (`frontend/` belongs to M11), `vLLM` migration, M12 research benchmarks/ablations, modifying trained adapters (`adapters/fncall/`–`translate/`), or exposing the server publicly.

## Ordered Execution Steps

1. **Confirm M0–M9 gates and API dependencies.**
   - Read `docs/PROGRESS.md` to confirm M0–M9 are completed and approved (including M9 safety suite `Unauthorized executions = 0`).
   - Verify whether `fastapi`, `uvicorn`, and `httpx` are installed in `.venv`; if any are missing, stop and request explicit installation approval first.

2. **Lock the REST + SSE API contract for M11 parity.**
   - Define strict Pydantic request/response schemas and exact endpoints in `src/api.py`:
     - **`GET /api/health`:** Reports server health, pinned base model ID/revision, loaded adapter names (with UI color metadata from PRD §1: `fncall` `#E5484D`, `summarize` `#30A46C`, `rewrite` `#F5A524`, `translate` `#8E4EC6`), current queue depth, and real GPU VRAM stats.
     - **`POST /api/requests`:** Validates request body (`prompt`, optional `manual_adapter` override for M11 auto-route/manual-override toggle, optional `tone` / `target_language` / `pivot_mode`), assigns a `request_id` (UUID), enqueues the job, and returns `202 Accepted` with `{"request_id": "<uuid>", "status": "queued"}`.
     - **`GET /api/requests/{request_id}/events`:** Streams genuine live Server-Sent Events (`media_type="text/event-stream"`, `Cache-Control: no-cache`) using the exact JSON envelope:
       - `{"type":"<event_type>","ts":0.0,"request_id":"uuid","step":null,"data":{}}`
       - Supported genuine event types: `input`, `route` (5-label CPU scores + chosen adapter(s) or `base` fallback + CPU `latency_ms`), `plan` (ordered steps, max 4), `step_start`, `generate` (`adapter` or `base`, `latency_ms`, `tokens`, `vram_mb`), `validate` (`ok`, `errors`, `retries`), `tool_call` (tool name, validated args, `requires_confirmation` / pending vs. executed result), `clarify`, and `final` (final text, adapter badge metadata, total latency/peak VRAM, or explicit error details).
     - **`POST /api/requests/{request_id}/confirm`:** Accepts `{"approved": true | false}` for a request currently paused on a write tool (`create_reminder` or `draft_email`). Rejects unknown `request_id` (`404`) and non-pending/already-resolved requests (`409`). Resumes execution (if `approved=True`) or cancels with zero writes (if `approved=False`) and streams the genuine follow-up `tool_call` and `final` events on the SSE stream.
     - **`GET /api/requests/{request_id}`:** Returns current request status (`queued`, `running`, `awaiting_confirmation`, `completed`, `cancelled`, `failed`) and recorded event snapshot for clean reconnects/debugging.

3. **Implement `src/api.py` with single-GPU FIFO queueing and event replay.**
   - Use FastAPI `lifespan` to load the frozen `Qwen/Qwen3.5-0.8B` (`bf16`) base, all 4 trained LoRA adapters, `src/router.py` (CPU), and `src/orchestrator.py` once at startup (with dependency-injection support so `tests/test_api.py` can inject deterministic test doubles cleanly without reloading weights on every unit test).
   - Serialize all GPU execution through a **single-GPU async FIFO queue (`asyncio.Queue`) + worker executing blocking model calls in a dedicated single worker thread** (`asyncio.to_thread` / single-thread `ThreadPoolExecutor`), preventing `set_adapter()`/`disable_adapter()` races and concurrent VRAM spikes while keeping the async event loop unblocked so SSE frames flush immediately.
   - Maintain a bounded in-memory per-`request_id` event replay log + subscriber queue so a client opening `GET /api/requests/{id}/events` slightly after `POST /api/requests` receives every genuine event from `input` through `final` in exact order without missing early events.
   - Configure explicit localhost-only CORS for M11 (`http://localhost:5173`, `http://127.0.0.1:5173`).

4. **Write and run automated API & SSE integration tests (`tests/test_api.py`).**
   - Test with `pytest` + FastAPI `TestClient` / `httpx.AsyncClient`:
     - `GET /api/health` returns accurate status and adapter/queue metadata.
     - `POST /api/requests` + `GET /api/requests/{id}/events` streams properly formatted SSE lines (`data: {...}\n\n`) conforming to the exact JSON envelope (`type`, `ts`, `request_id`, `step`, `data`) with real event ordering.
     - Concurrent `POST /api/requests` submissions execute strictly sequentially via the single-GPU FIFO queue with zero adapter-state collisions.
     - Manual-override mode routes directly to the requested adapter while preserving genuine telemetry events.
     - `general_chat` and `fncall` `no_tool` flows stream real `disable_adapter()` Base-Model Fallback events.
     - Write-tool confirmation flow: pauses at pending confirmation, rejects duplicate/invalid confirmation (`404`/`409`), executes write + streams `tool_call` & `final` on `approved=True`, and performs zero writes + streams clean cancellation on `approved=False`.
     - Validation retry & error visibility: malformed tool outputs stream genuine `validate` retry events (`ok: false`, `errors`, `retries`) and fallback cleanly to `clarify`.
     - Malformed HTTP request payloads return `422 Unprocessable Entity` without enqueuing work.
   - Run `.venv/bin/python -m pytest -v tests/test_api.py` (and re-run `tests/test_safety_suite.py` to ensure zero regressions).

5. **Run a live local `uvicorn` + real-model SSE smoke check.**
   - Launch `uvicorn src.api:app --host 127.0.0.1 --port 8000` locally and execute real HTTP + SSE requests against the loaded `Qwen/Qwen3.5-0.8B` (`bf16`) + 4 adapters + CPU router covering:
     - One single-task adapter request (e.g., `translate` or `summarize`)
     - One `general_chat` Base-Model Fallback request
     - One write-tool pause → `POST /api/requests/{id}/confirm` (`approved=True` and `approved=False`) flow
     - One multi-step workflow (e.g., `query_notes_db` → `summarize`)
   - Verify live SSE events arrive incrementally as steps execute (not buffered until completion), record real end-to-end latency, per-step `latency_ms`, and `vram_mb` under `runs/m10_api/`, and shut down the server cleanly.

6. **Report results, update `docs/PROGRESS.md`, and stop.**
   - Present exact commands run, `pytest` pass counts, verified REST + SSE contract summary for M11, live smoke-test latency/VRAM measurements, changed files, and any known issues.
   - Update `docs/PROGRESS.md` and **STOP for explicit user approval before M11 (React + TypeScript Frontend & Pipeline Inspector)**.

## Validation & Acceptance Criteria

- `src/api.py` exposes `GET /api/health`, `POST /api/requests`, `GET /api/requests/{request_id}/events` (SSE), `POST /api/requests/{request_id}/confirm`, and `GET /api/requests/{request_id}` with strict Pydantic validation and localhost-only CORS.
- Concurrent requests are serialized cleanly through a single-GPU FIFO queue with zero adapter-switching race conditions and responsive real-time SSE flushing.
- Every streamed SSE event strictly matches `{"type","ts","request_id","step","data"}` and originates genuinely from `src/orchestrator.py` execution (zero fabricated progress events; early events preserved via replay buffer).
- Write-tool confirmation requires explicit `POST /api/requests/{id}/confirm` (`approved=True`); unconfirmed, denied, duplicate, or invalid confirmations perform zero writes and preserve M9's `Unauthorized executions = 0` invariant.
- `pytest -v tests/test_api.py` passes 100%, and a live local `uvicorn` SSE smoke test with the real loaded base + 4 adapters succeeds with measured latency and `vram_mb` recorded under `runs/m10_api/`.
- No trained adapters were modified, and no runtime DBs, logs, or model weights were committed to Git.

## Progress Update & Stop Condition

At M10 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M10 (FastAPI Backend & Real-Time SSE) complete (awaiting approval to proceed to M11 — React + TypeScript Frontend & Pipeline Inspector).
- **Completed:** `src/api.py` (REST + SSE + single-GPU FIFO queue + confirmation endpoint), `tests/test_api.py`, and live `uvicorn` real-model SSE smoke verification.
- **Approved decisions:** Any approved package installs (`fastapi`, `uvicorn`, `httpx`), locked REST/SSE contract for M11, and localhost CORS/port config.
- **Commands/actions run & metrics:** Exact `pytest` and live smoke commands, pass counts, measured end-to-end API/SSE latency and `vram_mb` (`runs/m10_api/`), and changed files.
- **Known issues:** Any SSE reconnect/timeout notes, observed latency measurements (informing whether optional `vLLM` evaluation in M11 is warranted), or edge cases for M11 UI wiring.

**STOP after presenting the M10 API/SSE test and live smoke report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M11 (React + TypeScript Frontend & Pipeline Inspector).**
