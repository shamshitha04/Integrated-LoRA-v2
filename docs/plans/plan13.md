# Milestone 13 Plan — Final Demo & Documentation

## Goal

Finalize accurate, reproducible project documentation — **`README.md`**, **`ARCHITECTURE.md`**, **`docs/research/PAPER_OUTLINE.md`**, reproducible setup/verification commands, honest limitations, and a live local demo script — grounded strictly in the completed implementation (M0–M11) and verified measured findings in `docs/research/RESULTS.md` (M12) under **PRD v4.2** (`docs/PRD.md`).

Verify full repository cleanliness, Git/artifact hygiene (zero secrets, weights, datasets, or stray fixtures tracked), end-to-end reproducibility, and live demo sign-off.

Creating this plan is preparation only. It grants **no** approval to write final documentation, modify repository files, publish externally, or execute Milestone 13.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Places final documentation (`README.md`, `ARCHITECTURE.md`, `docs/research/PAPER_OUTLINE.md`), reproducible setup commands, limitations, clean repository verification, and demo sign-off in **M13** (§6 M13, §7, §8).
- **Pending prerequisites:**
  - **M0–M12 (`plan0.md`–`plan12.md`)** have not been executed or approved yet.
  - Application code (`src/`, `scripts/`, `frontend/`, `tests/`), `requirements.txt`, `docs/DATASETS.md`, and `docs/research/*` (`LITERATURE_REVIEW.md`, `EXPERIMENT_PROTOCOL.md`, `RESULTS.md`) do not exist yet.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M12** in order (including verified `docs/research/RESULTS.md` and `Unauthorized executions = 0` on `tests/test_safety_suite.py`) before starting M13.
2. **Strict evidence & citation integrity (§7):**
   - Every metric, latency, VRAM number, and comparison cited in `README.md`, `ARCHITECTURE.md`, and `docs/research/PAPER_OUTLINE.md` must match verified entries in `docs/research/RESULTS.md` (with run IDs / metric signatures).
   - Never promote unverified references from `docs/research/LITERATURE_REVIEW.md` into `PAPER_OUTLINE.md`, never claim unsupported novelty or guaranteed venue acceptance, and never call an unperformed check a human evaluation.
3. **No unapproved external publication or code changes:**
   - Do **not** run `git push`, publish weights/datasets to Hugging Face, or submit papers externally.
   - Do **not** retrain adapters or alter application behavior in M13 (if a bug is uncovered during demo rehearsal, stop, report it, and ask approval before fixing).

## Allowed Scope & Files

Once M13 is approved:

- **Allowed files to create/update (per PRD v4.2 §8):**
  - `README.md` — Beginner-friendly setup instructions (WSL2 Ubuntu, `.venv`, `requirements.txt`, `frontend/`, HF authentication/gated-dataset notes without secrets), reproducible commands for training/evaluation/serving, summary evaluation tables referencing `docs/research/RESULTS.md`, licensing/academic-use summary referencing `docs/DATASETS.md`, known limitations, and the step-by-step live demo script.
  - `ARCHITECTURE.md` — Clear technical overview and architecture diagram of the final implemented system (React + TS UI → FastAPI + single-GPU FIFO queue + SSE → Deterministic Orchestrator + `<document_data>` isolation + write-confirmation gate → CPU 5-label Router [0 VRAM] + Local Parameterized SQLite/Outbox Tools → Frozen `Qwen/Qwen3.5-0.8B` `bf16` HF `PEFT` [or approved `vLLM`] + 4 LoRA adapters + `disable_adapter()` fallback).
  - `docs/research/PAPER_OUTLINE.md` — Evidence-backed paper outline structured around `RQ1`–`RQ5` (Abstract, Introduction, Related Work, Methodology, Experimental Setup, Results, Discussion, Limitations/Ethics, Conclusion, References) using only verified references and measured findings from `docs/research/RESULTS.md`.
  - `requirements.txt` — Audited, reproducible Python dependency list matching the verified `.venv` environment.
  - Repository hygiene polish (only with confirmation where deleting/archiving files): remove any leftover temporary scratch files or completed milestone plans in `docs/plans/` per §8 once approved, and verify `.gitignore` coverage.
  - `docs/PROGRESS.md` — Final M13 completion entry.
- **Strictly excluded:** Retraining adapters, modifying frozen test splits (`configs/splits/`), committing `data/`, `adapters/`, `runs/`, `.venv/`, `.env`, `frontend/node_modules/`, weights, or tokens.

## Ordered Execution Steps

1. **Confirm M0–M12 gates and audit final repository state.**
   - Read `docs/PROGRESS.md`, `docs/DATASETS.md`, and `docs/research/RESULTS.md` to gather exact verified model revisions, package versions, dataset licenses, run IDs, and measured `RQ1`–`RQ5` metrics.
   - Audit the repository tree against PRD v4.2 §8 (`git status`, `git ls-files` if initialized, hidden-file check, secret/token scan confirming zero `HF_TOKEN` or API keys in tracked files, and confirming zero weights/datasets/runs/SQLite DBs/dev fixtures are tracked).

2. **Freeze `requirements.txt` and verify reproducible setup commands.**
   - Generate/audit `requirements.txt` from the verified `.venv` packages actually required to reproduce training, evaluation, and serving (no unused clutter; document exact Python/PyTorch/CUDA/`node`/`npm` versions verified in M0–M11).
   - Verify exact commands for running the full automated test suite (`pytest -v tests/`), frontend build (`npm run build`), FastAPI backend (`uvicorn src.api:app --host 127.0.0.1 --port 8000`), and React UI (`npm run dev`).

3. **Write `ARCHITECTURE.md`.**
   - Document the actual implemented system architecture with a clean diagram (Mermaid + ASCII), covering:
     - Shared frozen `Qwen/Qwen3.5-0.8B` (`bf16` HF `PEFT`, non-thinking mode `enable_thinking=False`) + 4 adapters (`fncall`, `summarize`, `rewrite`, `translate`) + `disable_adapter()` Base-Model Fallback.
     - CPU-only 5-label multilingual router (`0 MB` GPU VRAM) and deterministic max-4-step planner (`fncall → summarize → rewrite → translate`) + `HI→EN→TE` pivot path.
     - Safety architecture (`src/tools.py` Pydantic schemas, bounded retry loop, `<document_data>` prompt-injection defense, parameterized SQLite/file-outbox writes behind explicit user confirmation, `Unauthorized executions = 0`).
     - FastAPI single-GPU FIFO queue, genuine SSE event contract (`input`..`final`), and React + TypeScript Chat + Pipeline Inspector.

4. **Write `README.md` (with evaluation summary, limitations & live demo script).**
   - Include:
     - Project overview, hardware target (RTX 5050 8 GB VRAM, WSL2 Ubuntu), and academic/non-commercial license notice summarizing dataset/model terms in `docs/DATASETS.md`.
     - Step-by-step reproducible setup, HF login & gated-dataset acceptance instructions (never embedding tokens), and exact commands for tests, evaluation, backend, and frontend.
     - Concise headline evaluation tables linked directly to `docs/research/RESULTS.md` (with run IDs & metric signatures; distinguishing measured VRAM from disk size).
     - Honest **Known Limitations** section (e.g., 8 GB VRAM ceiling, single-GPU serialized queue throughput, domain shifts such as LTRC technical Hindi–Telugu vs. conversational text, synthetic-data bias notes, non-commercial dataset restrictions, and any deferred ablations).
     - **Live Demo Script:** Ordered, repeatable prompts and expected UI/Pipeline Inspector behaviors covering:
       1. Auto-routed single-task requests (`summarize` Green, `rewrite` Amber, `translate` Purple across `EN`/`HI`/`TE`)
       2. `general_chat` Base-Model Fallback (`disable_adapter()`)
       3. Manual-override toggle
       4. Multi-step workflow (`query_notes_db` → `summarize` → `translate` / `rewrite`)
       5. Write-tool approval card (`create_reminder` / `draft_email` — demonstrating both **Approve** and **Cancel**)
       6. Missing-argument `clarify` prompt and `<document_data>` prompt-injection resistance.

5. **Draft `docs/research/PAPER_OUTLINE.md`.**
   - Organize the manuscript outline cleanly around `RQ1`–`RQ5` (Abstract, Introduction, Related Work, Methodology, Experimental Setup, Results, Discussion, Limitations/Ethics, Conclusion, References).
   - Ground every contribution statement strictly in measured `docs/research/RESULTS.md` evidence and verified `docs/research/LITERATURE_REVIEW.md` references (explicitly marking any deferred ablation as future work, and avoiding unverified claims).

6. **Run final end-to-end reproducibility check & live demo dry run.**
   - Execute the documented test suite (`pytest -v tests/` — confirming all unit, router, orchestrator, API/SSE, and safety-suite tests pass with **`Unauthorized executions = 0`**) and frontend type-check/build (`npx tsc --noEmit && npm run build`).
   - Walk through the live demo script end-to-end against the running FastAPI backend + React frontend to verify every prompt, badge color, SSE Pipeline Inspector panel, and write-confirmation flow matches `README.md` verbatim.
   - Verify `git status` is clean of ignored artifacts, weights, datasets, caches, and secrets.

7. **Present final M13 sign-off report and update `docs/PROGRESS.md`.**
   - Present exact commands run, test/build/demo verification results, final repository inventory, changed files (`README.md`, `ARCHITECTURE.md`, `docs/research/PAPER_OUTLINE.md`, `requirements.txt`, `docs/PROGRESS.md`), and any remaining follow-up items.
   - Update `docs/PROGRESS.md` and **STOP for final user demo sign-off**.

## Validation & Acceptance Criteria

- `README.md`, `ARCHITECTURE.md`, `docs/research/PAPER_OUTLINE.md`, and `requirements.txt` are complete, accurate, mutually consistent, and match the actual implemented code and verified `docs/research/RESULTS.md` numbers (zero fabricated claims or unverified citations).
- Every documented setup, test, build, and serving command in `README.md` was actually executed and verified.
- Full test suite passes (`pytest -v tests/`, including **`Unauthorized executions = 0`** on `tests/test_safety_suite.py`), `frontend/` builds cleanly, and the live demo script runs cleanly end-to-end.
- Repository hygiene audit confirms PRD v4.2 §8 layout compliance and zero tracked weights, datasets, runs, local DBs/outbox files, `node_modules/`, leftover dev fixtures, or secrets/tokens.
- No external push or publication occurred without explicit user action.

## Progress Update & Stop Condition

At M13 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M13 (Final Demo & Documentation) complete — awaiting final user demo sign-off.
- **Completed:** Finalized `README.md` (with live demo script & limitations), `ARCHITECTURE.md`, `docs/research/PAPER_OUTLINE.md`, `requirements.txt`, repository hygiene audit, full test/build verification, and end-to-end demo rehearsal.
- **Approved decisions:** Final documentation scope, repository cleanup confirmation, and any future-work/publication next steps recorded.
- **Commands/actions run & metrics:** Exact final `pytest`, frontend build, hygiene check, and demo verification commands and pass results.
- **Known issues:** Consolidated final limitations list (matching `README.md` and `docs/research/RESULTS.md`).

**STOP after presenting the M13 completion report and live demo walkthrough for final user sign-off.**
