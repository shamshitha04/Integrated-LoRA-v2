# Milestone 8 Plan — CPU Router & Deterministic Planner

## Goal

Build, train, and evaluate a **CPU-only multilingual embedding router + multi-label classifier** (`src/router.py`) scoring every request across 5 labels (**`fncall`**, **`summarize`**, **`rewrite`**, **`translate`**, and **`general_chat`**) with **zero GPU VRAM**, paired with a **deterministic Python multi-step planner** (bounded to max 4 steps in fixed logical priority **`fncall → summarize → rewrite → translate`**) and **Base-Model Fallback (`disable_adapter()`)** whenever `general_chat` wins or no task adapter clears its approved confidence threshold under **PRD v4.2** (`docs/PRD.md`).

Creating this plan is preparation only. It grants **no** approval to download the CPU embedding model, install packages, download datasets, or execute Milestone 8.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Replaces the older LLM-based JSON planner with a **CPU multilingual embedding router + multi-label classifier** (e.g., `intfloat/multilingual-e5-small`) + **deterministic Python ordering rule** (`fncall → summarize → rewrite → translate`, max 4 steps) + `disable_adapter()` fallback for `general_chat` (§1, §2.2, §6 M8, §7 `RQ4`).
- **Pending prerequisites:**
  - **M0–M7 (`plan0.md`–`plan7.md`)** have not been executed or approved yet.
  - The four trained adapters (`adapters/fncall/`, `adapters/summarize/`, `adapters/rewrite/`, `adapters/translate/`) and `src/router.py` do not exist yet.
  - CPU router packages (`sentence-transformers`, `scikit-learn`, etc.) and embedding model download have not been approved yet.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M7** in order (all four task adapters trained, evaluated, saved, and verified for simultaneous reload) before starting M8.
2. **Model & dependency approval gates:**
   - Present the exact proposed CPU multilingual embedding model (e.g., `intfloat/multilingual-e5-small`), its live-verified license, download size, and expected CPU RAM usage; obtain **explicit user approval** before downloading it.
   - Ask approval before installing any missing packages (`sentence-transformers`, `scikit-learn`, `joblib`, etc.) in `.venv`.
3. **Parameter proposal gate (*Measure → Propose → Approve*, §2.2):**
   - Do **not** hardcode classifier hyperparameters, dataset sample counts, or **per-label confidence thresholds**.
   - Propose the CPU embedding model, classifier architecture (e.g., calibrated multi-label Logistic Regression vs. small MLP), labelled dataset composition/size, and validation-tuned confidence thresholds with justification, and obtain explicit user approval before locking them.
4. **CPU-only & deterministic constraints:**
   - The router must run strictly on **CPU (`device="cpu"`)** and consume **0 MB GPU VRAM**.
   - Multi-step planning must use pure deterministic Python ordering (**`fncall → summarize → rewrite → translate`**, max 4 steps) — do **not** add an LLM planner or change architecture without explicit user approval.

## Allowed Scope & Files

Once M8 (and its gated downloads/installs) are approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `src/router.py` — CPU multilingual embedder wrapper, multi-label classifier inference, confidence-threshold decision logic (`general_chat` / low-confidence → `disable_adapter()` Base-Model Fallback), deterministic Python multi-step planner (`fncall → summarize → rewrite → translate`, max 4 steps), and transparent plan/score data structures (ready for M9 orchestrator & M10 SSE `route`/`plan` events).
  - `scripts/prep.py` (router dataset prep function) and `scripts/evaluate.py` (router evaluation function) — or a focused router trainer helper if kept clean and flat without duplicating scripts.
  - `configs/router.yaml` (or `.json`) and `configs/splits/router_splits.json` — Approved embedding model ID/revision, classifier config, locked per-label thresholds, and reproducible split manifest (IDs/hashes, seed, counts).
  - `tests/test_router.py` — Unit tests for CPU-only execution (0 GPU allocation), deterministic ordering (`fncall → summarize → rewrite → translate`), max-4-step cap, `general_chat`/low-confidence Base-Model Fallback (`disable_adapter()`), ambiguous/missing-info behavior, Hinglish & Telugu-script routing, and manual-override passthrough.
  - Git-ignored local artifacts only: `data/router/`, `runs/router/`, saved classifier artifact (e.g., `adapters/router/` or `runs/router/` — git-ignored).
  - `docs/DATASETS.md` (record router prompt dataset provenance: `source=human` vs. `source=synthetic` counts and slice breakdown) and `docs/PROGRESS.md`.
- **Strictly excluded:** SQLite/outbox tool execution and prompt-injection orchestration (M9), FastAPI/SSE endpoints (M10), React frontend (M11), modifying any trained LoRA adapter (`adapters/fncall/`, `summarize/`, `rewrite/`, `translate/`), or committing model weights/datasets to Git.

## Ordered Execution Steps

1. **Confirm M0–M7 gates and propose router design for approval.**
   - Read `docs/PROGRESS.md` to confirm M0–M7 are approved and all four adapters are ready.
   - Present the M8 proposal for explicit user approval:
     - CPU multilingual embedding model (candidate: `intfloat/multilingual-e5-small`, verified license, revision, download size, CPU RAM).
     - Classifier architecture (e.g., One-vs-Rest Logistic Regression vs. small MLP on frozen CPU embeddings).
     - Router labelled dataset plan (target size, source mix, train/val/test split strategy).
   - Install approved missing packages and download the approved embedding model only after sign-off.

2. **Build and freeze the labelled multilingual router dataset (`configs/splits/router_splits.json`).**
   - Construct a balanced labelled prompt dataset covering all 5 labels (`fncall`, `summarize`, `rewrite`, `translate`, `general_chat`) by combining sanitized prompts from M4–M7 task sets with hand-crafted / reviewed examples covering:
     - Single-task requests for each of the 4 adapters + `general_chat` (general Q&A, coding/knowledge questions, chitchat).
     - Multi-task requests spanning 2, 3, and 4 tasks (e.g., `fncall → summarize`, `summarize → rewrite`, `summarize → translate`, `fncall → summarize → rewrite → translate`).
     - Ambiguous and missing-information requests.
     - **Hinglish** (code-mixed Roman Hindi/English) and **Telugu-script** (plus Devanagari Hindi) prompts across single- and multi-task categories.
   - Tag every example with `source=human` or `source=synthetic` and category slice; keep the held-out test set human-written or hand-reviewed with **zero overlap** against training/validation sets (and never overlap with M4–M7 training prompts where leakage would inflate scores).
   - Perform a Stage 3 human spot-check on a sample and commit the reproducible split manifest to `configs/splits/router_splits.json`.

3. **Train multi-label classifier and tune confidence thresholds on validation only.**
   - Compute frozen CPU embeddings (`device="cpu"`; note proper `query: ` prefix if using E5 models!) and verify **0 MB GPU VRAM** is touched.
   - Train the approved multi-label classifier (e.g., Logistic Regression / small MLP, seed fixed) on the training split.
   - Measure validation precision/recall/F1 curves per label and propose justified **per-label confidence thresholds** (plus the `general_chat` dominance / fallback margin) for explicit user approval before locking `configs/router.yaml`. Never tune thresholds on the held-out test set.

4. **Implement `src/router.py` (CPU Router + Deterministic Planner + Base-Model Fallback).**
   - Implement clean, typed data structures (Pydantic or dataclasses) representing:
     - `RouteDecision`: per-label confidence scores (`fncall`, `summarize`, `rewrite`, `translate`, `general_chat`), active labels clearing threshold, `use_base_fallback: bool`, and primary/manual-override metadata.
     - `ExecutionPlan`: ordered list of `PlanStep` objects (step index, task, adapter name or `"base"`, inputs, dependency reference to prior step output).
   - Implement the **deterministic Python ordering rule**:
     - If `general_chat` wins or **no** task adapter clears its approved threshold, emit a single-step `base` fallback plan signaling **`model.disable_adapter()`**.
     - Otherwise, order all triggered task adapters strictly by fixed logical priority: **`fncall → summarize → rewrite → translate`**, bounded strictly to **max 4 steps**, linking each step's output as input to the next step cleanly.
     - Support an explicit manual-override hook (bypassing auto-routing when requested by the M11 UI toggle while preserving the same transparent event/plan structure).
   - Ensure `src/router.py` runs exclusively on CPU and logs per-request CPU routing latency (ms).

5. **Evaluate on the frozen held-out test set and run unit tests.**
   - Evaluate `src/router.py` on the frozen held-out router test set (`runs/router/`) and report:
     - Overall exact-match accuracy and **macro-F1** (plus per-label precision/recall/F1).
     - **Confusion matrix** (for single-label / primary-task predictions and per-label error breakdown).
     - **Multi-step plan exact-match** (checking both exact task set and exact deterministic step order).
     - Slice-level performance specifically on **Hinglish**, **Telugu-script**, **ambiguous/missing-info**, and **`general_chat` / Base-Model Fallback** prompts.
     - Measured **CPU latency (p50/p95 ms)**, **CPU RAM footprint (RSS delta)**, and verified **0 MB GPU VRAM** (`torch.cuda.memory_allocated() == 0` during routing).
   - Run `.venv/bin/python -m pytest -v tests/test_router.py` confirming deterministic ordering, max-4-step cap, `disable_adapter()` fallback triggering, manual override, and CPU-only execution.

6. **Report results, update `docs/PROGRESS.md`, and stop.**
   - Update `docs/DATASETS.md` (router dataset provenance/counts) and `docs/PROGRESS.md` with measured metrics, latency, CPU memory, run IDs, and known failure modes.
   - Present the M8 completion report and **STOP for explicit user approval before M9 (Orchestrator, Mock Tools & Safety Suite)**.

## Validation & Acceptance Criteria

- CPU embedding model, classifier architecture, dataset size, and per-label confidence thresholds were proposed and explicitly approved (no hardcoded unmeasured thresholds).
- `src/router.py` scores all 5 labels (`fncall`, `summarize`, `rewrite`, `translate`, `general_chat`) strictly on **CPU (0 GPU VRAM)** and produces deterministic ordered plans (`fncall → summarize → rewrite → translate`, bounded to max 4 steps).
- `general_chat` wins and low-confidence (no adapter clearing threshold) requests cleanly select Base-Model Fallback (`disable_adapter()`), verified by unit tests.
- Held-out evaluation reports real measured accuracy, macro-F1, confusion matrix, multi-step plan exact-match, Hinglish & Telugu-script slice metrics, CPU latency (ms), and CPU RAM usage with run IDs and log paths under `runs/router/`.
- Reproducible split manifest is committed to `configs/splits/router_splits.json`, zero test leakage occurred, and `pytest tests/test_router.py` passes completely.
- No trained LoRA adapter (`adapters/fncall/`–`translate/`) was modified, and no model weights or datasets were committed to Git.

## Progress Update & Stop Condition

At M8 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M8 (CPU Router & Deterministic Planner) complete (awaiting approval to proceed to M9 — Orchestrator, Mock Tools & Safety Suite).
- **Completed:** Router dataset & split manifest, CPU embedding + multi-label classifier training, validation threshold tuning, `src/router.py` deterministic planner + `disable_adapter()` fallback, held-out evaluation, and `tests/test_router.py`.
- **Approved decisions:** Approved CPU embedding model/revision/license, classifier type, dataset size, and locked per-label confidence thresholds in `configs/router.yaml`.
- **Commands/actions run & metrics:** Exact commands, run ID, `runs/router/` paths, accuracy, macro-F1, confusion matrix summary, multi-step plan exact-match, Hinglish & Telugu-script slice scores, CPU latency (ms), CPU RAM footprint, 0 GPU VRAM verification, and `pytest` output.
- **Known issues:** Any recurring confusions (e.g., `rewrite` vs. `summarize`, Hinglish/Telugu edge cases, ambiguous multi-step phrasing) to handle cleanly in M9.

**STOP after presenting the M8 evaluation report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M9 (Orchestrator, Mock Tools & Safety Suite).**
