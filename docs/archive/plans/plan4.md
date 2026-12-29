# Milestone 4 Plan — `fncall` Adapter Training & Evaluation

## Goal

Prepare validated function-calling data, measure the frozen zero-shot baseline, propose and lock shared LoRA architecture parameters, and train, evaluate, save, and reload the **`fncall`** LoRA adapter (UI color Red `#E5484D`) on the shared frozen **`Qwen/Qwen3.5-0.8B`** base model (`bf16` via HF `PEFT`, non-thinking mode `enable_thinking=False`) under **PRD v4.2** (`docs/PRD.md`).

Because **M4 is the first adapter milestone**, it also establishes two reusable foundations:
1. The **cross-adapter LoRA policy** (shared LoRA rank and language-path target modules enumerated in M1) that will stay consistent across **M5–M7** for efficient multi-LoRA hot-swapping.
2. The single flat generic training/prep/eval scaffolding (`scripts/prep.py`, `scripts/train.py`, `scripts/evaluate.py`) reused across **M4–M7**.

Creating this plan is preparation only. It grants **no** approval to download datasets, invoke synthetic-generation APIs/models, install packages, or start a full training run.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Splits adapter training into four separate sequential milestones (**M4 `fncall` → M5 `summarize` → M6 `rewrite` → M7 `translate`**), each following the **Standard 6-Step Loop** and **Measure → Propose → Approve** parameter policy (§2.2, §6).
- **Pending prerequisites:**
  - **M0 (`plan0.md`)**, **M1 (`plan1.md`)**, **M2 (`plan2.md`)**, and **M3 (`plan3.md`)** have not been executed or approved yet.
  - `src/tools.py` (M3 single source of truth for the 4 local SQLite tools), `docs/DATASETS.md` (M2), and `scripts/` do not exist yet.
- **Note on legacy plans:** The superseded Oct 27 `docs/plans/M3_plan.md` bundled all four adapters into one milestone with hardcoded `Qwen3-4B` / 4-bit NF4 defaults. Under PRD v4.2, `fncall` is standalone **M4** on `Qwen/Qwen3.5-0.8B` (`bf16`) with zero hardcoded hyperparameters.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0**, **M1** (pinned `Qwen/Qwen3.5-0.8B` revision, `bf16` feasibility, enumerated language-path linear modules), **M2** (audited licenses & sampling plan in `docs/DATASETS.md` + `EXPERIMENT_PROTOCOL.md`), and **M3** (approved Pydantic schemas in `src/tools.py`) before starting M4.
2. **Dataset & synthetic-source approval gate:** Obtain explicit user approval before downloading `glaiveai/glaive-function-calling-v2` (stating source, verified Apache-2.0 license, and sample size) and before using any external free-tier API (e.g., Gemini 2.5 Flash) or local generator model (e.g., `Qwen/Qwen3-4B-Instruct-2507`) for custom `fncall` synthetic examples.
3. **Parameter proposal gate (*Measure → Propose → Approve*):** Do **not** hardcode LoRA rank, alpha, dropout, learning rate, batch size, gradient accumulation, epochs, or `max_seq_len`. Measure tokenized length distributions and VRAM headroom first, propose values with clear justification, and obtain approval before training. Explicitly confirm the **shared LoRA rank and target-module policy** to be kept consistent across M4–M7.
4. **Full-training approval gate:** A smoke test is **not** permission for a full training run. Present smoke-test loss, peak VRAM, throughput, exact data counts, split manifest, and estimated wall-clock runtime, then wait for explicit approval before full training.
5. **Hardware & isolation guardrails:**
   - Never run concurrent GPU jobs.
   - Keep `Qwen/Qwen3.5-0.8B` strictly frozen (`requires_grad = False` on base weights, Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm) and never merge adapters into the base model.
   - Use standard `bf16` LoRA; if VRAM exceeds the 8 GB RTX 5050 budget, stop and report options rather than silently switching to 4-bit QLoRA or altering sequence lengths.

## Allowed Scope & Files

Once M4 (and its gated downloads/runs) are approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `scripts/prep.py` — Add the `fncall` preparation pipeline (reused/extended for M5–M7; no duplicate versioned scripts).
  - `scripts/train.py` — Single generic LoRA SFT trainer supporting completion-only loss masking, `bf16` HF `PEFT`, seed control, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` logging (reused across M4–M7).
  - `scripts/evaluate.py` — Add `fncall` evaluation logic validating outputs directly against `src/tools.py`.
  - `configs/fncall.yaml` (or `.json`) and `configs/splits/fncall_splits.json` — Approved hyperparameters, prompt format, and reproducible split manifest (IDs/hashes, seed, counts).
  - `tests/test_fncall_prep.py` (or focused unit tests in `tests/`) — Verify completion-only loss masking, schema validation against `src/tools.py`, and split leakage checks.
  - Git-ignored local artifacts only: `data/raw/`, `data/cleaned/`, `data/train/` (`fncall`), `runs/fncall_baseline/`, `runs/fncall_smoke/`, `runs/fncall/`, and `adapters/fncall/`.
  - `docs/DATASETS.md` (record final `source=human` vs. `source=synthetic` counts and truncation/drop stats) and `docs/PROGRESS.md`.
- **Strictly excluded:** Data prep or training for `summarize`, `rewrite`, or `translate` (M5–M7); router/orchestrator/SQLite execution/API/UI code (M8–M11); evaluating `Qwen/Qwen3.5-2B` (M12); committing datasets, checkpoints, or adapter weights to Git.

## Ordered Execution Steps (PRD v4.2 Standard 6-Step Loop)

1. **Lock Format & Data (`scripts/prep.py` + `configs/splits/`).**
   - Verify M0–M3 approvals and confirm `.gitignore` ignores `data/`, `adapters/`, and `runs/`.
   - Request approval and download `glaiveai/glaive-function-calling-v2` into `data/raw/`; inspect actual downloaded schema and sample records.
   - Define the locked `fncall` chat prompt format using `tokenizer.apply_chat_template(..., enable_thinking=False)` with exported tool schemas from `src/tools.py` and explicit response modes (`tool_call`, `clarify`, `no_tool`).
   - Apply Stage 1 Python filtering to Glaive (drop empty/malformed rows, broken JSON, markup/noise, duplicates) and apply Stage 2 only if justified and approved in M2.
   - Generate custom examples for the 4 local SQLite tools (`create_reminder`, `list_reminders`, `draft_email`, `query_notes_db`) covering single/multi-tool `tool_call`, missing-argument `clarify`, and `no_tool` cases; validate **100%** of custom tool-call examples against `src/tools.py` Pydantic schemas.
   - Perform Stage 3 human spot-check on a random sample before freezing splits.
   - Create frozen Train / Validation / Test splits with zero overlap/leakage, keep held-out test examples human-written or hand-reviewed (never LLM-filtered), label every example `source=human` or `source=synthetic`, and commit the reproducible split manifest to `configs/splits/fncall_splits.json`.
   - Implement and unit-test **assistant/completion-only loss masking** (confirm System and User prompt tokens have label `-100` and only assistant completion tokens contribute to loss).

2. **Record Zero-Shot Baseline (`scripts/evaluate.py`).**
   - Run untouched frozen `Qwen/Qwen3.5-0.8B` (`bf16`, `enable_thinking=False`, deterministic decoding) on the exact frozen `fncall` test set.
   - Compute and save under `runs/fncall_baseline/`:
     - JSON validity rate
     - Tool-name accuracy
     - Argument exact-match (validated via `src/tools.py`)
     - Correct `clarify` rate
     - Correct `no_tool` rate
     - Separate reporting for human/Glaive vs. custom/reviewed test slices, plus latency, tokens/sec, and peak allocated/reserved VRAM.
   - Save raw predictions and run ID so Step 6 compares on the **exact same examples and decoding settings**. Never tune on the test set.

3. **Propose Parameters (*Measure → Propose → Approve* + Cross-Adapter Lock).**
   - Tokenize the prepared `fncall` train/val sets with the pinned `Qwen/Qwen3.5-0.8B` tokenizer and report length percentiles (p50, p90, p95, p99, max) and exact truncation/drop counts for candidate `max_seq_len` values.
   - Using M1's enumerated language-path linear layers and measured `bf16` VRAM headroom, propose in `configs/fncall.yaml` and present for **explicit user approval**:
     - **Shared LoRA rank (`r`) and target-module policy** (language-path Attention / Gated DeltaNet + MLP linear projections only; Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm frozen) — noting these will stay consistent across **M4–M7**.
     - LoRA alpha, dropout, learning rate, scheduler, warmup, optimizer, micro-batch size, gradient accumulation (effective batch size), gradient checkpointing, epochs, `max_seq_len`, and seed.

4. **Run Smoke Test (`scripts/train.py`).**
   - Implement the single reusable `scripts/train.py` trainer and run a short smoke test (a few optimizer steps) on the approved `fncall` config.
   - Verify:
     - Only intended LoRA parameters have `requires_grad == True` (base, Vision Encoder, embeddings/`lm_head`, RMSNorm all frozen).
     - Completion-only loss masking works and training loss is finite and behaves sensibly.
     - Throughput (tokens/sec) and peak `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` stay safely within the 8 GB RTX 5050 budget without OOM or severe host swap.
   - If any gate fails, stop, diagnose, and propose adjustments for approval before proceeding.

5. **Run Full Training (Approval-Gated).**
   - Present the full-run approval packet: exact train/val/test counts (`source=human` vs. `source=synthetic`), truncation/drop counts, split manifest path, approved config, smoke-test metrics (loss, tokens/sec, peak allocated/reserved VRAM), and estimated wall-clock duration.
   - After **explicit user approval**, train `fncall` via `scripts/train.py` (single GPU job, base frozen and unmerged).
   - Log config, seed, package versions, GPU name, train/val loss curves, runtime, throughput, truncation/drop counts, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` under `runs/fncall/`.
   - Save adapter weights and adapter config to `adapters/fncall/` (git-ignored).

6. **Evaluate, Verify Reload, Report & Stop.**
   - Evaluate `adapters/fncall/` via `scripts/evaluate.py` on the **exact same frozen test set**, prompt format, and decoding settings as Step 2.
   - Produce a side-by-side comparison table (**Zero-Shot `Qwen3.5-0.8B` vs. `fncall` LoRA**) across JSON validity, tool accuracy, argument exact-match, `clarify` rate, `no_tool` rate, latency, and peak VRAM (reporting synthetic/custom vs. Glaive/human slices separately, plus any failure categories).
   - Reload `adapters/fncall/` cleanly from disk onto a fresh frozen `Qwen/Qwen3.5-0.8B` base (`set_adapter("fncall")`), run a quick reload smoke check covering `tool_call` (validated with `src/tools.py`), `clarify`, and `no_tool`, and confirm `disable_adapter()` still restores base fallback cleanly.
   - Update `docs/DATASETS.md` and `docs/PROGRESS.md`, present the M4 completion report, and **STOP for explicit user approval before M5 (`summarize`)**.

## Validation & Acceptance Criteria

- `glaiveai/glaive-function-calling-v2` and custom examples have approved provenance/counts in `docs/DATASETS.md`, a committed reproducible split manifest in `configs/splits/fncall_splits.json`, Stage 3 spot-check sign-off, and 100% Pydantic validation of custom examples against `src/tools.py`.
- Unit tests verify assistant/completion-only loss masking and zero train/val/test overlap.
- Shared LoRA rank, language-path target-module policy (excluding Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm), and all training hyperparameters were measured, proposed, and explicitly approved before training.
- Zero-shot `Qwen3.5-0.8B` baseline and trained `fncall` adapter were evaluated on the **identical** frozen test set with all 5 required metrics (`JSON validity`, `tool accuracy`, `argument exact-match`, `clarify` rate, `no_tool` rate) reported honestly alongside run IDs and log paths.
- Smoke test and approval-gated full training completed cleanly in `bf16` within the 8 GB RTX 5050 budget with `torch.cuda.max_memory_allocated()` and reserved memory logged; base model remained frozen and unmerged.
- `adapters/fncall/` reloads cleanly from disk, passes a post-reload smoke test with `src/tools.py` validation, and preserves `disable_adapter()` fallback.
- No other adapters (`summarize`, `rewrite`, `translate`) were trained, and no weights/datasets/runs were committed to Git.

## Progress Update & Stop Condition

At M4 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M4 (`fncall`) complete (awaiting approval to proceed to M5 — `summarize`).
- **Completed:** `fncall` data prep & split manifest, zero-shot baseline, smoke test, full training, head-to-head evaluation, and fresh reload verification.
- **Approved decisions:** Approved `fncall` dataset sources/counts, **locked cross-adapter LoRA rank & language-path target-module policy (for M4–M7)**, approved `fncall` hyperparameters, and full-run approval.
- **Commands/actions run & metrics:** Exact commands, run IDs, log paths (`runs/fncall_baseline/`, `runs/fncall/`), baseline vs. adapter metric table, truncation/drop counts, runtime, tokens/sec, peak allocated/reserved VRAM, and changed files.
- **Known issues:** Any observed `fncall` error modes (e.g., argument formatting edge cases, multi-tool confusion, `clarify`/`no_tool` boundary errors) or VRAM headroom notes for M5–M7.

**STOP after presenting the M4 evaluation and reload report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M5 (`summarize`).**
