# Milestone 7 Plan — `translate` Adapter Training & Evaluation

## Goal

Prepare cleaned, leakage-free 6-direction translation data (`EN↔HI`, `EN↔TE`, `HI↔TE`), measure the frozen zero-shot baseline on `IN22-Gen`, `IN22-Conv`, and `FLORES`, propose measured training parameters consistent with M4's LoRA policy, and train, evaluate, save, and reload the **`translate`** LoRA adapter (UI color Purple `#8E4EC6`) on the shared frozen **`Qwen/Qwen3.5-0.8B`** base model (`bf16` via HF `PEFT`, non-thinking mode `enable_thinking=False`) under **PRD v4.2** (`docs/PRD.md`).

All **six translation directions are core** (`EN→HI`, `HI→EN`, `EN→TE`, `TE→EN`, `HI→TE`, `TE→HI`). As the fourth and final adapter milestone, M7 also verifies simultaneous loading and hot-swapping of **all four trained adapters** (`fncall`, `summarize`, `rewrite`, `translate`) plus `disable_adapter()` Base-Model Fallback on the single frozen `Qwen/Qwen3.5-0.8B` base.

Creating this plan is preparation only. It grants **no** approval to download datasets (`Samanantar`, `LTRC`, `IN22`, `FLORES`), download Stage 2 scoring models (`LaBSE`/`e5-small`), install packages, or start a full training run.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Locks `translate` training sources to `ai4bharat/samanantar` (`EN↔HI`, `EN↔TE`) + gated `ltrciiith/The-LTRC-Hindi-Telugu-Parallel-Corpus` (`HI↔TE`), frozen benchmarks `ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv`, and `FLORES-200` / `FLORES+` (+ held-out corpus split), enforces split-before-reverse and zero benchmark overlap, follows the **Standard 6-Step Loop**, and requires **Cross-Adapter Consistency** with M4's approved LoRA policy (§2.2, §4.1–§4.3, §6).
- **Pending prerequisites:**
  - **M0–M6 (`plan0.md`–`plan6.md`)** have not been executed or approved yet.
  - `adapters/fncall/`, `adapters/summarize/`, `adapters/rewrite/`, and the reusable `scripts/prep.py`, `scripts/train.py`, and `scripts/evaluate.py` do not exist yet.
  - Gated Hugging Face terms for `ltrciiith/The-LTRC-Hindi-Telugu-Parallel-Corpus`, `ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv` (and `FLORES` if gated) require user acceptance on huggingface.co before download.
- **Note on legacy plans:** In the superseded Oct 27 plan set, `M7_plan.md` was the React frontend and `translate` was bundled inside `M3_plan.md` on `Qwen3-4B` (4-bit NF4). Under PRD v4.2, `translate` is standalone **M7** on `Qwen/Qwen3.5-0.8B` (`bf16`) with zero hardcoded hyperparameters.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M6** in order. **`M6 (rewrite)` must be evaluated, saved, reloaded, and explicitly approved** before M7 starts, and `adapters/fncall/`, `adapters/summarize/`, and `adapters/rewrite/` must remain untouched during M7.
2. **Gated access & dataset/model download gates:**
   - Confirm user has accepted Hugging Face access terms for gated datasets (`LTRC`, `IN22-Gen`, `IN22-Conv`, and `FLORES` if gated) and authenticated via `hf auth login` / `HF_TOKEN` (never print or log tokens).
   - Obtain explicit user approval before downloading `Samanantar`, `LTRC`, `IN22-Gen`, `IN22-Conv`, and `FLORES` (stating exact M2-verified licenses, configs, and sample sizes).
   - Obtain explicit approval before downloading any Stage 2 similarity-scoring model (`sentence-transformers/LaBSE` or `intfloat/multilingual-e5-small`) — **only if** M2's sample inspection demonstrated semantic misalignment noise that Stage 1 Python rules alone cannot catch.
   - Ask approval before installing `sacrebleu` (with `flores200` tokenizer support) if missing from `.venv`.
3. **Parameter proposal gate (*Measure → Propose → Approve* + Cross-Adapter Consistency):**
   - Retain the **M4-approved shared LoRA rank and language-path target-module policy** unless a change (e.g., higher rank if pilot quality requires it) is explicitly justified and approved by the user.
   - Measure tokenized length distributions across all 6 directions (and benchmarks) with the pinned `Qwen/Qwen3.5-0.8B` tokenizer first, then propose `max_seq_len`, per-direction sample sizes (starting with a pilot if throughput warrants measuring before scaling), and training hyperparameters in `configs/translate.yaml` for explicit approval.
4. **Full-training approval gate:** A smoke test is **not** permission for a full training run. Present smoke-test loss, peak VRAM, throughput (tokens/sec), exact per-direction counts, split manifest, and estimated duration, then wait for explicit approval before full training.
5. **Hardware & isolation guardrails:**
   - Never run concurrent GPU jobs; keep `Qwen/Qwen3.5-0.8B` strictly frozen (`bf16`, unmerged, Vision Encoder / tied Embeddings / `lm_head` / RMSNorm frozen) and do not modify `adapters/fncall/`, `adapters/summarize/`, or `adapters/rewrite/`.
   - Never tune on `IN22-Gen`, `IN22-Conv`, or `FLORES`, and never LLM-filter held-out test sets.

## Allowed Scope & Files

Once M7 (and its gated downloads/runs) are approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `scripts/prep.py` — Add the `translate` 6-direction preparation, filtering, split-before-reverse, and cross-benchmark deduplication pipeline (extending the existing file; no duplicate scripts).
  - `scripts/evaluate.py` — Add per-direction `chrF++` and `spBLEU` (`sacrebleu` + `flores200` tokenizer) evaluation across `IN22-Gen`, `IN22-Conv`, `FLORES`, and held-out corpus splits, plus export of a per-direction manual review sheet.
  - `scripts/train.py` — Reuse the single generic LoRA trainer from M4 (touch only if a strictly necessary bugfix/config hook is needed, preserving M4–M6 compatibility).
  - `configs/translate.yaml` (or `.json`) and `configs/splits/translate_splits.json` — Approved hyperparameters, explicit language-tag prompt template, and reproducible split manifest (original pair IDs/hashes, seed, per-direction counts).
  - `tests/test_translate_prep.py` (or focused unit tests in `tests/`) — Verify split-before-reverse non-leakage (no reversed pair crosses splits), zero overlap with `IN22`/`FLORES`, target-script filtering, explicit language-tag formatting, and assistant-only loss masking.
  - Git-ignored local artifacts only: `data/raw/`, `data/cleaned/`, `data/train/` (`translate`), `runs/translate_baseline/`, `runs/translate_smoke/`, `runs/translate/`, and `adapters/translate/`.
  - `docs/DATASETS.md` (record final per-direction counts, `data_source` mix, Stage 1/2/3 drop stats, and truncation counts) and `docs/PROGRESS.md`.
- **Strictly excluded:** Modifying `adapters/fncall/`, `adapters/summarize/`, or `adapters/rewrite/`; router/orchestrator/pivot-pipeline/API/UI implementation (M8–M11); evaluating `Qwen/Qwen3.5-2B` (M12); committing datasets, checkpoints, or adapter weights to Git.

## Ordered Execution Steps (PRD v4.2 Standard 6-Step Loop)

1. **Lock Format & Data (`scripts/prep.py` + `configs/splits/`).**
   - Confirm M6 (`rewrite`) approval, verify `adapters/fncall/`, `adapters/summarize/`, and `adapters/rewrite/` are untouched, and confirm `.gitignore` covers `data/`, `adapters/`, and `runs/`.
   - Verify gated HF access and obtain download approval for `Samanantar` (`EN↔HI`, `EN↔TE`), `LTRC` (`HI↔TE`), `IN22-Gen`, `IN22-Conv`, and `FLORES-200`/`FLORES+`; download into `data/raw/` and inspect actual schemas/configs.
   - Define the locked `translate` non-thinking chat template (`tokenizer.apply_chat_template(..., enable_thinking=False)`) with **explicit source and target language tags** (`EN`, `HI`, `TE`) and clean passive-text delimiting (compatible with `<document_data>` isolation in multi-step pipelines) so the model outputs only the faithful translation in the target script.
   - Apply **Stage 1 Python filtering** (mandatory):
     - Drop empty/malformed pairs and pairs containing placeholders/HTML/markup (`%s`, `&...;`, etc.).
     - Apply word-length, token-length (within approved `max_seq_len`), and length-ratio filters.
     - Enforce target-script checks (Devanagari for `HI`, Telugu script for `TE`, Latin for `EN`).
     - Deduplicate (exact + normalized) and balance across Samanantar `data_source` values so no single web source dominates.
   - Apply **Stage 2 semantic-similarity scoring** (`LaBSE` or `multilingual-e5-small`) **only** on training candidates where M2's sample inspection justified and approved it; never filter held-out test sets.
   - **Enforce split-before-reverse & zero benchmark overlap:** Split cleaned original pairs into Train / Validation / Test **before** generating reversed directions (ensuring both copies of a pair stay in the same split), and remove any exact or normalized overlap with `IN22-Gen`, `IN22-Conv`, and `FLORES` across all directions.
   - Perform **Stage 3 human spot-check** on random cleaned pairs per language pair before freezing splits.
   - Commit the reproducible split manifest to `configs/splits/translate_splits.json`, and run unit tests proving split-before-reverse isolation, zero benchmark overlap, script validation, and completion-only loss masking.

2. **Record Zero-Shot Baseline (`scripts/evaluate.py`).**
   - Confirm `sacrebleu` (and `flores200` tokenizer) version and exact metric signatures (requesting install approval first if missing).
   - Run untouched frozen `Qwen/Qwen3.5-0.8B` (`bf16`, `enable_thinking=False`, deterministic decoding) across **all 6 directions** (`EN→HI`, `HI→EN`, `EN→TE`, `TE→EN`, `HI→TE`, `TE→HI`) on frozen `IN22-Gen`, `IN22-Conv`, `FLORES-200`/`FLORES+`, and the held-out corpus split.
   - Save predictions, run ID, **per-direction** `chrF++` (primary) and `spBLEU` (`flores200` tokenizer, secondary) with exact metric signatures, latency, tokens/sec, and peak allocated/reserved VRAM under `runs/translate_baseline/`. Never tune on final test benchmarks.

3. **Propose Parameters (*Measure → Propose → Approve* + Cross-Adapter Consistency).**
   - Measure tokenized prompt + reference length percentiles (p50, p90, p95, p99, max) across all 6 directions and benchmarks using the pinned `Qwen/Qwen3.5-0.8B` tokenizer; propose a `max_seq_len` covering ≥95% of benchmark prompt+reference lengths while staying within the 8 GB VRAM budget, reporting exact truncation/drop counts.
   - Propose balanced per-direction sample sizes (optionally recommending a smaller pilot first if throughput needs verification before scaling) and `configs/translate.yaml` retaining M4's shared LoRA rank & language-path target-module policy (or explicitly justifying any requested change) for **explicit user approval**.

4. **Run Smoke Test (`scripts/train.py`).**
   - Run a short smoke test (a few optimizer steps covering all 6 directions) via the generic `scripts/train.py` trainer on the approved `translate` config.
   - Verify only intended LoRA parameters are trainable (base, Vision Encoder, tied Embeddings / `lm_head`, RMSNorm frozen), completion-only loss masking works on Indic + English tokens, loss is finite and well-behaved, and measured tokens/sec + `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` fit safely within the 8 GB RTX 5050 budget.
   - Stop and fix if any gate fails; a smoke test is not permission for full training.

5. **Run Full Training (Approval-Gated).**
   - Present the full-run approval packet: exact per-direction train/val/test counts, `data_source` distribution, Stage 1/2/3 filtering stats, truncation/drop counts, split manifest, approved config, smoke-test metrics (loss, tokens/sec, peak VRAM), and estimated wall-clock duration.
   - After **explicit user approval**, train `translate` via `scripts/train.py` (single GPU job, base frozen and unmerged, prior adapters `fncall`/`summarize`/`rewrite` untouched).
   - Log config, seed, package versions, GPU name, loss curves, runtime, throughput, truncation/drop counts, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` under `runs/translate/`. Save adapter weights to `adapters/translate/` (git-ignored).

6. **Evaluate, Manual Check, Verify All-4-Adapter Reload & Stop.**
   - Evaluate `adapters/translate/` via `scripts/evaluate.py` on the **exact same frozen benchmarks** (`IN22-Gen`, `IN22-Conv`, `FLORES`, held-out corpus split) and decoding settings as Step 2.
   - Report head-to-head **per-direction** comparison (**Zero-Shot `Qwen3.5-0.8B` vs. `translate` LoRA**) for `chrF++` and `spBLEU` (`flores200` tokenizer, with signatures) across all 6 directions (never only a pooled average), plus latency and peak VRAM. *(Direct `HI↔TE` vs. pivot `HI→EN→TE` orchestration comparison is wired in M9 and formally evaluated in M12 for `RQ3`.)*
   - Conduct and record a **manual check** across all 6 directions (meaning preservation, target-language/script correctness, omissions, names, and numbers). Report only checks actually performed.
   - Reload **all four trained adapters simultaneously** (`fncall`, `summarize`, `rewrite`, `translate`) from disk onto one fresh frozen `Qwen/Qwen3.5-0.8B` (`bf16`) base; verify `set_adapter(...)` for each of the 4 + `disable_adapter()` Base-Model Fallback pass smoke tests, and log measured 4-adapter serving VRAM (`max_memory_allocated()` / `max_memory_reserved()`) and switch latency.
   - Update `docs/DATASETS.md` and `docs/PROGRESS.md`, present the M7 completion report, and **STOP for explicit user approval before M8 (CPU Router & Deterministic Planner)**.

## Validation & Acceptance Criteria

- `Samanantar` (`EN↔HI`, `EN↔TE`), `LTRC` (`HI↔TE`), `IN22-Gen`, `IN22-Conv`, and `FLORES` have verified licenses, approved counts, Stage 1 (+ conditional Stage 2) cleaning stats, Stage 3 manual spot-check sign-off in `docs/DATASETS.md`, and a committed split manifest in `configs/splits/translate_splits.json`.
- Unit tests verify split-before-reverse non-leakage, zero exact/normalized overlap with `IN22-Gen`/`IN22-Conv`/`FLORES`, target-script filtering, explicit language-tag prompting, and completion-only loss masking.
- Training parameters (`max_seq_len`, per-direction sample sizes, LoRA config) were measured and approved prior to training, preserving M4's shared LoRA policy unless an exception was explicitly approved.
- Zero-shot `Qwen3.5-0.8B` baseline and `adapters/translate/` were evaluated on the **identical** frozen benchmarks with per-direction `chrF++` and `spBLEU` (`flores200` tokenizer, signatures recorded) across all 6 directions plus a genuine manual check reported honestly alongside run IDs and log paths.
- Smoke test and approval-gated full training completed cleanly in `bf16` within the 8 GB RTX 5050 budget with `torch.cuda.max_memory_allocated()` and reserved memory logged; base model remained frozen/unmerged and prior adapters (`fncall`, `summarize`, `rewrite`) remained untouched.
- All four trained adapters (`fncall`, `summarize`, `rewrite`, `translate`) reload simultaneously onto the frozen `Qwen/Qwen3.5-0.8B` base, hot-swap cleanly with `disable_adapter()` fallback, and report measured 4-adapter serving VRAM.
- No datasets, checkpoints, or adapter weights were committed to Git.

## Progress Update & Stop Condition

At M7 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M7 (`translate`) complete — all 4 task adapters trained and verified (awaiting approval to proceed to M8 — CPU Router & Deterministic Planner).
- **Completed:** 6-direction `translate` data prep & leakage-free split manifest, zero-shot baseline, smoke test, full training, per-direction `chrF++`/`spBLEU` + manual evaluation across `IN22-Gen`/`IN22-Conv`/`FLORES`, and simultaneous 4-adapter + fallback reload verification.
- **Approved decisions:** Approved `translate` datasets/counts, conditional Stage 2 scoring decision (if any), approved `translate` hyperparameters (noting consistency or approved exception vs. M4), and full-run approval.
- **Commands/actions run & metrics:** Exact commands, run IDs, log paths (`runs/translate_baseline/`, `runs/translate/`), per-direction `chrF++`/`spBLEU` tables & signatures, manual check findings, truncation/drop counts, runtime, tokens/sec, peak training VRAM, measured 4-adapter serving VRAM, and changed files.
- **Known issues:** Any weaker translation directions (e.g., `HI↔TE` technical domain shift from LTRC vs. `IN22-Conv`), script/entity errors, or throughput notes for M8–M12.

**STOP after presenting the M7 evaluation and 4-adapter reload report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M8 (CPU Router & Deterministic Planner).**
