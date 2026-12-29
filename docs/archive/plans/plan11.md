# Milestone 11 Plan — React + TypeScript Frontend & Pipeline Inspector

## Goal

Build the **React + TypeScript** web interface inside **`frontend/`** under **PRD v4.2** (`docs/PRD.md`), featuring a two-pane layout connected strictly to the real M10 FastAPI backend (`POST /api/requests`, `GET /api/requests/{id}/events` SSE, `POST /api/requests/{id}/confirm`, `GET /api/health`):

- **Left pane — Chat:** Conversation UI displaying color-coded adapter badges on every assistant message (`fncall` Red `#E5484D`, `summarize` Green `#30A46C`, `rewrite` Amber `#F5A524`, `translate` Purple `#8E4EC6`, plus a distinct neutral badge for `Base / General Chat` fallback), an **Auto-Route / Manual Override** toggle, interactive **write-tool approval cards** (`create_reminder`, `draft_email`), and visible clarification/error states.
- **Right pane — Live Pipeline Inspector:** Driven **solely by genuine FastAPI SSE events** (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`), visualizing real 5-label CPU router scores, step-by-step plan status, generation latency (`latency_ms`), tokens, real GPU `vram_mb`, validation retries/errors, and tool requests/responses.

*(Optional, separately approval-gated sub-track: evaluate swapping the serving backend from HF `PEFT` to `vLLM` (`--enable-lora`) **only** if M10's measured latency warrants it and the user explicitly approves.)*

Creating this plan is preparation only. It grants **no** approval to install Node/npm packages, install `vLLM`, create `frontend/` files, or execute Milestone 11.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Specifies the two-pane React + TypeScript chat and SSE Pipeline Inspector, exact adapter colors (§1), Auto-Route + Manual Override toggle, write-tool approval cards, strict no-fabricated-events rule, and the optional approval-gated `vLLM` evaluation (§3.3, §6 M11).
- **Pending prerequisites:**
  - **M0–M10 (`plan0.md`–`plan10.md`)** have not been executed or approved yet.
  - `node` / `npm` availability in WSL2 has not yet been verified in M0.
  - `frontend/` does not exist yet, and M10's FastAPI backend (`src/api.py`) has not yet been built or latency-benchmarked.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M10** in order before starting M11.
2. **Tooling & package installation gate:** Confirm `node` and `npm` versions from M0; before running `npm create` / `npm install` (e.g., Vite, React, TypeScript, and any testing/styling libraries), list the exact packages and reasons and wait for explicit user approval.
3. **Zero fabricated telemetry & zero leftover fixtures:**
   - Every item rendered in the Pipeline Inspector must come from real M10 FastAPI SSE events.
   - If any temporary mock fixture is used purely during layout prototyping, it must be clearly isolated and **completely removed before M11 acceptance** (and never reported as real results).
4. **Optional `vLLM` serving evaluation gate (§3.3):**
   - Keep pure **HF `PEFT` (`bf16`)** serving by default.
   - Only propose evaluating `vLLM` (`--enable-lora`, no GGUF conversion) if M10's real measured latency warrants it; never install `vLLM` or swap the backend without explicit separate user approval and parity re-verification.

## Allowed Scope & Files

Once M11 (and its package installs) are approved:

- **Allowed files to create/update (per PRD v4.2 §8):**
  - `frontend/` — Clean Vite + React + TypeScript application containing:
    - Typed API & SSE client matching M10's exact REST/SSE contract (`POST /api/requests`, `GET /api/requests/{id}/events`, `POST /api/requests/{id}/confirm`, `GET /api/health`).
    - Chat pane with color-coded adapter badges (`#E5484D`, `#30A46C`, `#F5A524`, `#8E4EC6`, plus neutral `Base / General Chat` badge), Auto-Route / Manual Override controls (including optional tone/language selectors when manually overriding `rewrite`/`translate`), interactive write-tool approval cards, and clarification/error messages.
    - Pipeline Inspector pane displaying live 5-label CPU router score bars, ordered plan step statuses, per-step `latency_ms` / `tokens` / `vram_mb`, validation errors & retry counts, and tool request/response cards.
    - Focused frontend unit/component tests (e.g., SSE envelope parser, adapter badge color mapping, approval card approve/deny actions, inspector state reducer).
  - `.gitignore` update (if needed) ensuring `frontend/node_modules/` and `frontend/dist/` are ignored.
  - `docs/PROGRESS.md` — Updated at M11 completion.
- **Strictly excluded:** Modifying trained adapters (`adapters/fncall/`–`translate/`), changing M9 safety rules, running M12 research benchmarks/ablations, or installing `vLLM` without separate explicit approval.

## Ordered Execution Steps

1. **Confirm M0–M10 gates, Node/npm tooling, and `.gitignore`.**
   - Read `docs/PROGRESS.md` to confirm M0–M10 are approved and inspect M10's verified REST + SSE contract and measured backend latency.
   - Verify `node --version` and `npm --version` in WSL2, confirm `.gitignore` ignores `frontend/node_modules/` and `frontend/dist/`, and request explicit approval before scaffolding `frontend/` and installing npm packages.

2. **Scaffold the Vite + React + TypeScript project (`frontend/`).**
   - Create a minimal, clean React + TypeScript app in `frontend/` configured to talk to the local M10 FastAPI backend (`http://127.0.0.1:8000` via environment config or Vite dev proxy).
   - Define strict TypeScript interfaces mirroring M10's exact JSON SSE envelope (`type`, `ts`, `request_id`, `step`, `data`) and all 9 genuine event types (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`), plus adapter color constants (`#E5484D`, `#30A46C`, `#F5A524`, `#8E4EC6`).

3. **Implement the real-time SSE client & state management.**
   - Wire `POST /api/requests` → `EventSource` (or `fetch` streaming reader) on `GET /api/requests/{id}/events` with clean connection lifecycle handling (open, incremental event ingestion, clean close on `final`, and visible error banner on disconnect/backend failure).
   - Wire `POST /api/requests/{id}/confirm` (`{"approved": true | false}`) with in-flight disable state so double-clicks cannot submit duplicate confirmations.
   - Wire `GET /api/health` on startup to display real backend status (loaded model, loaded adapters, queue status) without faking readiness.

4. **Build the Chat Pane (Left) and Pipeline Inspector (Right).**
   - **Left Pane (Chat):**
     - Prompt composer with **Auto-Route / Manual Override** toggle (`auto` vs. `fncall` / `summarize` / `rewrite` / `translate` / `general_chat`), plus clean optional selector controls when manually choosing a `rewrite` tone (`professional`, `friendly`, `polite`, `assertive`, `casual`) or `translate` direction (`EN↔HI`, `EN↔TE`, `HI↔TE`).
     - Every assistant response renders its exact color-coded badge (`fncall` Red `#E5484D`, `summarize` Green `#30A46C`, `rewrite` Amber `#F5A524`, `translate` Purple `#8E4EC6`, or neutral `Base / General Chat` when `disable_adapter()` ran).
     - Interactive **Approval Cards** rendered whenever a genuine SSE event signals a pending write tool (`create_reminder`, `draft_email`), showing the exact tool name and validated arguments alongside **Approve** and **Cancel** buttons, updating visibly to `Approved & Executed` or `Cancelled (No Changes Made)` upon server response.
     - Clear display of `clarify` follow-up questions and real validation/runtime errors.
   - **Right Pane (Pipeline Inspector):**
     - **Router Scores:** Horizontal confidence bars for all 5 labels (`fncall`, `summarize`, `rewrite`, `translate`, `general_chat`), chosen adapter(s) / fallback indicator, and real CPU routing latency.
     - **Plan Steps:** Ordered list (max 4 steps) showing live step status badges (`queued` / `running` / `awaiting_confirmation` / `completed` / `error`).
     - **Telemetry & Validation:** Real per-step `latency_ms`, token count, `vram_mb`, `validate` status (`ok`, exact Pydantic errors, retry count), and tool request/response JSON viewer.
     - Verify zero fabricated progress animations or hardcoded placeholder events exist anywhere.

5. **Run frontend build, type checks, and automated tests.**
   - Run TypeScript type check (`npx tsc --noEmit`), production build (`npm run build`), and automated frontend tests verifying SSE parsing, badge color accuracy, approval card state transitions, manual-override payloads, and error rendering.

6. **Run full end-to-end UI walkthrough against the live M10 FastAPI backend.**
   - Start the real M10 FastAPI backend (`uvicorn src.api:app --host 127.0.0.1 --port 8000` with frozen `Qwen/Qwen3.5-0.8B` + 4 adapters + CPU router) and the `frontend/` Vite dev server (`http://127.0.0.1:5173`).
   - Verify end-to-end in the browser across all core user journeys:
     1. Auto-routed single-task request (e.g., `summarize` or `translate` in English/Hindi/Telugu) showing live SSE updates, real latency/VRAM, and exact adapter badge color.
     2. `general_chat` Base-Model Fallback (`disable_adapter()`) showing neutral base badge and router scores.
     3. Manual-override toggle forcing a chosen adapter (e.g., `rewrite` with a specific tone).
     4. Multi-step workflow (e.g., `query_notes_db` → `summarize` → `translate`) updating ordered plan steps live.
     5. Write-tool approval card (`create_reminder` and/or `draft_email`): verify **Approve** executes the local mock write and updates the UI, and **Cancel** cancels cleanly with zero writes.
     6. Missing-argument `clarify` flow and visible error/retry handling.

7. **(Optional, Strictly Approval-Gated) Evaluate `vLLM` (`--enable-lora`) serving upgrade.**
   - Review M10/M11 real measured serving latency on HF `PEFT` (`bf16`).
   - Only if latency is a practical bottleneck **and** the user explicitly approves, benchmark `vLLM` (`--enable-lora`) on the exact same saved adapters (no GGUF conversion), verify output/VRAM parity and `disable_adapter()` equivalent behavior, and record measured comparison before deciding whether to adopt it. Otherwise, keep HF `PEFT` (`bf16`) unchanged.

8. **Report results, update `docs/PROGRESS.md`, and stop.**
   - Present exact commands run, type-check/build/test outputs, end-to-end UI walkthrough checklist results, changed files, optional `vLLM` decision (skipped vs. approved), and known UI/UX limitations.
   - Update `docs/PROGRESS.md` and **STOP for explicit user approval before M12 (Full Evaluation & Research Ablations)**.

## Validation & Acceptance Criteria

- `frontend/` builds cleanly with zero TypeScript errors (`tsc --noEmit` and `npm run build` succeed) and passes automated frontend tests.
- Every assistant chat message displays the exact PRD §1 adapter badge and color (`#E5484D`, `#30A46C`, `#F5A524`, `#8E4EC6`, or neutral `Base / General Chat` fallback).
- Pipeline Inspector renders only genuine M10 FastAPI SSE telemetry (5-label CPU router scores, ordered plan step statuses, real `latency_ms`/`tokens`/`vram_mb`, `validate` errors/retries, tool requests/responses, and `clarify` messages) with zero fabricated events or leftover dev fixtures.
- Auto-Route / Manual Override toggle and write-tool approval cards (`Approve` vs. `Cancel` via `POST /api/requests/{id}/confirm`) work end-to-end against the real backend without breaking M9's `Unauthorized executions = 0` guardrail.
- Full end-to-end UI walkthrough passes across single-task, multi-step, `general_chat` fallback, manual override, write approval/cancellation, and clarification/error flows.
- `frontend/node_modules/` and `frontend/dist/` are git-ignored; `vLLM` is untouched unless separately approved.

## Progress Update & Stop Condition

At M11 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M11 (React + TypeScript Frontend & Pipeline Inspector) complete (awaiting approval to proceed to M12 — Full Evaluation & Research Ablations).
- **Completed:** `frontend/` Vite + React + TypeScript app, real SSE client, Chat + color-coded badges + Auto-Route/Manual Override + Approval Cards, live Pipeline Inspector, build/test passes, and live end-to-end UI walkthrough.
- **Approved decisions:** Approved npm packages, frontend layout/API configuration, and `vLLM` decision (kept HF `PEFT` `bf16` vs. separately approved `vLLM` evaluation).
- **Commands/actions run & metrics:** Exact build, type-check, test, and live UI walkthrough commands/results, plus changed files.
- **Known issues:** Any browser SSE reconnect quirks, responsive-layout notes, or latency observations ahead of M12.

**STOP after presenting the M11 build/test and end-to-end UI walkthrough report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M12 (Full Evaluation & Research Ablations).**
