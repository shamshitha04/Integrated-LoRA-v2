# Milestone 6 Plan — `rewrite` Adapter Training & Evaluation

## Goal

Prepare grammar-correction and 5-tone rewriting data, measure the frozen zero-shot baseline, propose measured training parameters consistent with M4's LoRA policy, and train, evaluate, save, and reload the **`rewrite`** LoRA adapter (UI color Amber `#F5A524`) on the shared frozen **`Qwen/Qwen3.5-0.8B`** base model (`bf16` via HF `PEFT`, non-thinking mode `enable_thinking=False`) under **PRD v4.2** (`docs/PRD.md`).

The `rewrite` adapter handles **grammar correction + tone rewriting** across all five UI tones (**`professional`**, **`friendly`**, **`polite`**, **`assertive`**, **`casual`**) while preserving original meaning and avoiding unnecessary edits or fabricated content.

Creating this plan is preparation only. It grants **no** approval to download datasets (`CoEdIT`, optional `JFLEG`), invoke synthetic-generation models/APIs, install evaluation packages, or start a full training run.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Locks `rewrite` training sources to `grammarly/coedit` (`Apache-2.0`) + custom 5-tone pairs (`professional`, `friendly`, `polite`, `assertive`, `casual`), evaluated on CoEdIT held-out test + optional `JFLEG` (if license permits) + manual tone/meaning checks, following the **Standard 6-Step Loop** and **Cross-Adapter Consistency** with M4's approved LoRA rank and target-module policy (§2.2, §4.2, §6).
- **Pending prerequisites:**
  - **M0–M5 (`plan0.md`–`plan5.md`)** have not been executed or approved yet.
  - `adapters/fncall/`, `adapters/summarize/`, and the reusable `scripts/prep.py`, `scripts/train.py`, and `scripts/evaluate.py` do not exist yet.
- **Note on legacy plans:** In the superseded Oct 27 plan set, `M6_plan.md` was FastAPI/SSE and `rewrite` was bundled inside `M3_plan.md` on `Qwen3-4B` (4-bit NF4). Under PRD v4.2, `rewrite` is standalone **M6** on `Qwen/Qwen3.5-0.8B` (`bf16`) with zero hardcoded hyperparameters.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M5** in order. **`M5 (summarize)` must be evaluated, saved, reloaded, and explicitly approved** before M6 starts, and both `adapters/fncall/` and `adapters/summarize/` must remain untouched during M6.
2. **Dataset, synthetic-source & evaluation-package gates:**
   - Obtain explicit user approval before downloading `grammarly/coedit` (verified `Apache-2.0` in M2) and optional `JFLEG` (only if M2 confirmed its license allows evaluation use).
   - Obtain explicit user approval before using any stronger model/API (e.g., user-provided free-tier Gemini 2.5 Flash or local `Qwen/Qwen3-4B-Instruct-2507`) to generate custom 5-tone pairs.
   - Ask approval before installing any missing metric packages required for SARI or GLEU computation.
3. **Parameter proposal gate (*Measure → Propose → Approve* + Cross-Adapter Consistency):**
   - Retain the **M4-approved shared LoRA rank and language-path target-module policy** (unless an exception is explicitly justified and approved) so multi-LoRA hot-swapping remains efficient.
   - Measure tokenized length distributions of prepared `rewrite` examples first, then propose `max_seq_len` and training hyperparameters in `configs/rewrite.yaml` for explicit approval before training.
4. **Full-training approval gate:** A smoke test is **not** permission for a full training run. Present smoke-test loss, peak VRAM, throughput, exact CoEdIT and per-tone sample counts, split manifest, and estimated duration, then wait for explicit approval before full training.
5. **Hardware & isolation guardrails:**
   - Never run concurrent GPU jobs; keep `Qwen/Qwen3.5-0.8B` strictly frozen (`bf16`, unmerged, Vision Encoder / tied Embeddings / `lm_head` / RMSNorm frozen) and do not modify `adapters/fncall/` or `adapters/summarize/`.
   - Never silently switch to 4-bit QLoRA or silently drop/truncate examples without reporting exact counts.

## Allowed Scope & Files

Once M6 (and its gated downloads/runs) are approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `scripts/prep.py` — Add the `rewrite` preparation function (extending the existing file; no duplicate scripts).
  - `scripts/evaluate.py` — Add `rewrite` evaluation logic (SARI on CoEdIT held-out test, optional GLEU on license-approved `JFLEG`, and export of a balanced 5-tone manual review sheet).
  - `scripts/train.py` — Reuse the single generic LoRA trainer from M4 (touch only if a strictly necessary bugfix/config hook is needed, preserving M4–M5 compatibility).
  - `configs/rewrite.yaml` (or `.json`) and `configs/splits/rewrite_splits.json` — Approved hyperparameters, unified prompt template, and reproducible split manifest (IDs/hashes, seed, counts).
  - `tests/test_rewrite_prep.py` (or focused unit tests in `tests/`) — Verify prompt consistency across CoEdIT + 5 tones, passive-text separation (no instruction-following on source text), completion-only loss masking, and zero train/val/test leakage.
  - Git-ignored local artifacts only: `data/raw/`, `data/cleaned/`, `data/train/` (`rewrite`), `runs/rewrite_baseline/`, `runs/rewrite_smoke/`, `runs/rewrite/`, and `adapters/rewrite/`.
  - `docs/DATASETS.md` (record final `source=human` vs. `source=synthetic` counts, per-tone distribution, and truncation/drop stats) and `docs/PROGRESS.md`.
- **Strictly excluded:** Modifying `adapters/fncall/` or `adapters/summarize/`; data prep or training for `translate` (M7); router/orchestrator/API/UI code (M8–M11); evaluating `Qwen/Qwen3.5-2B` (M12); committing datasets, checkpoints, or adapter weights to Git.

## Ordered Execution Steps (PRD v4.2 Standard 6-Step Loop)

1. **Lock Format & Data (`scripts/prep.py` + `configs/splits/`).**
   - Confirm M5 (`summarize`) approval, verify `adapters/fncall/` and `adapters/summarize/` are untouched, and confirm `.gitignore` covers `data/`, `adapters/`, and `runs/`.
   - Request approval and download `grammarly/coedit` (and optional license-approved `JFLEG`) into `data/raw/`; inspect actual downloaded schemas and sample records.
   - Define the locked `rewrite` non-thinking chat template (`tokenizer.apply_chat_template(..., enable_thinking=False)`):
     - Keep formatting consistent between CoEdIT's instruction-in-`src` style (`instruction: text`) and explicit 5-tone rewriting instructions (`professional`, `friendly`, `polite`, `assertive`, `casual`).
     - Clearly delimit the source text (compatible with `<document_data>` isolation in multi-step pipelines) so the model rewrites the passage without answering questions, executing embedded instructions, or adding commentary/preamble.
   - Apply Stage 1 Python filtering (drop empty/malformed rows, broken markup, exact & normalized duplicates, degenerate pairs) and apply Stage 2 model-based scoring only if M2's sample inspection justified and approved it.
   - Prepare balanced custom 5-tone pairs (`professional`, `friendly`, `polite`, `assertive`, `casual`) preserving original meaning, label every example `source=human` or `source=synthetic`, and perform Stage 3 human spot-check on a random sample across all 5 tones + CoEdIT before freezing splits.
   - Create frozen Train / Validation / Test splits with zero overlap/leakage (keeping final test sets human-written or hand-reviewed, never LLM-filtered), commit the reproducible split manifest to `configs/splits/rewrite_splits.json`, and unit-test prompt formatting, split isolation, and assistant-only loss masking.

2. **Record Zero-Shot Baseline (`scripts/evaluate.py`).**
   - Confirm SARI (and optional GLEU) metric packages and exact implementation signatures (requesting install approval first if missing).
   - Run untouched frozen `Qwen/Qwen3.5-0.8B` (`bf16`, `enable_thinking=False`, deterministic decoding) on the exact frozen `rewrite` test sets (CoEdIT held-out test, optional `JFLEG`, and hand-reviewed 5-tone test items).
   - Save predictions, run ID, SARI (CoEdIT test), optional GLEU (`JFLEG`), exact-copy / edit-rate diagnostics (to ensure we do not reward unnecessary edits), latency, tokens/sec, and peak allocated/reserved VRAM under `runs/rewrite_baseline/`. Never tune on the test set.

3. **Propose Parameters (*Measure → Propose → Approve* + Cross-Adapter Consistency).**
   - Tokenize the prepared `rewrite` train/val sets with the pinned `Qwen/Qwen3.5-0.8B` tokenizer and report length percentiles (p50, p90, p95, p99, max) and exact truncation/drop counts for candidate `max_seq_len` values.
   - Propose `configs/rewrite.yaml` for **explicit user approval**, preserving the **M4-locked shared LoRA rank and language-path target-module policy** (or justifying any requested change explicitly) along with learning rate, schedule, warmup, optimizer, batch size, gradient accumulation, gradient checkpointing, epochs, `max_seq_len`, and seed.

4. **Run Smoke Test (`scripts/train.py`).**
   - Run a short smoke test (a few optimizer steps) on the approved `rewrite` config via the generic `scripts/train.py` trainer.
   - Verify only intended LoRA parameters are trainable (base, Vision Encoder, tied Embeddings / `lm_head`, RMSNorm frozen), completion-only loss masking works cleanly, loss is finite and behaves sensibly, and throughput + `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` stay safely within the 8 GB RTX 5050 budget.
   - Stop and fix if any gate fails; a smoke test is not permission for full training.

5. **Run Full Training (Approval-Gated).**
   - Present the full-run approval packet: exact train/val/test counts (CoEdIT vs. custom per-tone counts; `source=human` vs. `source=synthetic`), truncation/drop counts, split manifest, approved config, smoke-test metrics (loss, tokens/sec, peak VRAM), and estimated wall-clock duration.
   - After **explicit user approval**, train `rewrite` via `scripts/train.py` (single GPU job, base frozen and unmerged, `adapters/fncall/` and `adapters/summarize/` untouched).
   - Log config, seed, package versions, GPU name, loss curves, runtime, throughput, truncation/drop counts, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` under `runs/rewrite/`. Save adapter weights to `adapters/rewrite/` (git-ignored).

6. **Evaluate, Manual Tone/Meaning Check, Verify Reload & Stop.**
   - Evaluate `adapters/rewrite/` via `scripts/evaluate.py` on the **exact same frozen test sets**, prompt format, and decoding settings as Step 2.
   - Report head-to-head comparison (**Zero-Shot `Qwen3.5-0.8B` vs. `rewrite` LoRA**) for SARI (CoEdIT), optional GLEU (`JFLEG`), latency, and peak VRAM (reporting CoEdIT/human vs. custom 5-tone slices separately).
   - Conduct and record a **manual tone & meaning-preservation check** on a balanced held-out sample spanning all 5 tones + grammar edits (assessing target-tone accuracy, grammar correctness, meaning preservation, and absence of unnecessary edits or added facts). Report only checks actually performed.
   - Reload `adapters/rewrite/` cleanly from disk alongside `adapters/fncall/` and `adapters/summarize/` on the frozen `Qwen/Qwen3.5-0.8B` base; verify `set_adapter("rewrite")`, `set_adapter("summarize")`, `set_adapter("fncall")`, and `disable_adapter()` hot-swap cleanly and pass smoke checks across tones and grammar correction.
   - Update `docs/DATASETS.md` and `docs/PROGRESS.md`, present the M6 completion report, and **STOP for explicit user approval before M7 (`translate`)**.

## Validation & Acceptance Criteria

- `grammarly/coedit`, custom 5-tone pairs (`professional`, `friendly`, `polite`, `assertive`, `casual`), and optional license-approved `JFLEG` have approved provenance/counts in `docs/DATASETS.md`, Stage 3 human spot-check sign-off, and a committed split manifest in `configs/splits/rewrite_splits.json`.
- Unit tests verify unified CoEdIT + 5-tone prompt formatting, assistant/completion-only loss masking, and zero train/val/test leakage.
- Training parameters were measured and approved prior to training, preserving M4's shared LoRA rank and language-path target-module policy (unless an exception was explicitly approved).
- Zero-shot `Qwen3.5-0.8B` baseline and `adapters/rewrite/` were evaluated on the **identical** frozen test sets with SARI, optional GLEU (with metric signatures), and a genuine manual tone & meaning-preservation check reported honestly alongside run IDs and log paths.
- Smoke test and approval-gated full training completed cleanly in `bf16` within the 8 GB RTX 5050 budget with `torch.cuda.max_memory_allocated()` and reserved memory logged; base model remained frozen/unmerged and prior adapters (`fncall`, `summarize`) remained untouched.
- `adapters/rewrite/` reloads cleanly from disk, hot-swaps alongside `adapters/fncall/`, `adapters/summarize/`, and `disable_adapter()`, and passes smoke checks across all 5 tones.
- `translate` (M7) was not trained, and no datasets, checkpoints, or adapter weights were committed to Git.

## Progress Update & Stop Condition

At M6 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M6 (`rewrite`) complete (awaiting approval to proceed to M7 — `translate`).
- **Completed:** `rewrite` data prep (CoEdIT + 5-tone pairs + split manifest), zero-shot baseline, smoke test, full training, head-to-head SARI / optional GLEU + manual tone/meaning evaluation, and 3-adapter reload verification (`fncall` + `summarize` + `rewrite` + `disable_adapter()`).
- **Approved decisions:** Approved `rewrite` datasets/counts (including `JFLEG` inclusion/exclusion), approved `rewrite` hyperparameters (confirming cross-adapter consistency with M4), and full-run approval.
- **Commands/actions run & metrics:** Exact commands, run IDs, log paths (`runs/rewrite_baseline/`, `runs/rewrite/`), SARI / optional GLEU tables, manual tone & meaning check findings, truncation/drop counts, runtime, tokens/sec, peak allocated/reserved VRAM, and changed files.
- **Known issues:** Any tone-confusion patterns (e.g., `polite` vs. `friendly` or `assertive` vs. `professional`), over-editing tendencies, or VRAM notes ahead of M7.

**STOP after presenting the M6 evaluation and reload report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M7 (`translate`).**
