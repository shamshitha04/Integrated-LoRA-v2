# Milestone 5 Plan — `summarize` Adapter Training & Evaluation

## Goal

Prepare `<document_data>`-isolated chat and email summarization data, measure the frozen zero-shot baseline, propose measured training parameters consistent with M4's LoRA policy, and train, evaluate, save, and reload the **`summarize`** LoRA adapter (UI color Green `#30A46C`) on the shared frozen **`Qwen/Qwen3.5-0.8B`** base model (`bf16` via HF `PEFT`, non-thinking mode `enable_thinking=False`) under **PRD v4.2** (`docs/PRD.md`).

The `summarize` adapter handles **chat & email summarization, extracting key decisions and action items without fabrication**, while treating all enclosed text strictly as passive data inside `<document_data> ... </document_data>` tags (prompt-injection defense, §5.2).

Creating this plan is preparation only. It grants **no** approval to download datasets, download the BERTScore model, install packages, or start a full training run.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Locks `summarize` training sources to `knkarthick/dialogsum` (`CC BY-NC-SA 4.0`, avoiding SAMSum's ND clause) + filtered `argilla/FinePersonas-Conversations-Email-Summaries` + reviewed custom action-item emails, mandates `<document_data>` isolation, follows the **Standard 6-Step Loop**, and requires **Cross-Adapter Consistency** with M4's approved LoRA rank and target-module policy (§2.2, §4.2, §5.2, §6).
- **Pending prerequisites:**
  - **M0–M4 (`plan0.md`–`plan4.md`)** have not been executed or approved yet.
  - `adapters/fncall/`, the M4-locked cross-adapter LoRA rank/target-module policy, and the reusable `scripts/prep.py`, `scripts/train.py`, and `scripts/evaluate.py` do not exist yet.
- **Note on legacy plans:** In the superseded Oct 27 `docs/plans/M3_plan.md`, `summarize` used SAMSum (CC BY-NC-ND 4.0) on `Qwen3-4B` (4-bit NF4). Under PRD v4.2, `summarize` is standalone **M5** on `Qwen/Qwen3.5-0.8B` (`bf16`) using `DialogSum` + `FinePersonas` + reviewed custom action-item emails with `<document_data>` isolation.

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M4** in order. **`M4 (fncall)` must be evaluated, saved, reloaded, and explicitly approved** before M5 starts, and `adapters/fncall/` must remain untouched during M5.
2. **Dataset & evaluation-model download gates:**
   - Obtain explicit user approval before downloading `knkarthick/dialogsum` and `argilla/FinePersonas-Conversations-Email-Summaries` (confirming M2-verified licenses, sample sizes, and filtering rules) and before using any approved generator model/API for custom action-item emails.
   - Obtain explicit user approval before downloading the **BERTScore** evaluation backbone model (and installing `rouge-score` / `bert-score` if missing from `.venv`).
3. **Parameter proposal gate (*Measure → Propose → Approve* + Cross-Adapter Consistency):**
   - Retain the **M4-approved shared LoRA rank and language-path target-module policy** (unless an exception is explicitly justified and approved) so multi-LoRA hot-swapping stays efficient.
   - Measure tokenized length distributions of `<document_data>`-wrapped chat and email examples first, then propose `max_seq_len` and training hyperparameters in `configs/summarize.yaml` for explicit approval before training.
4. **Full-training approval gate:** A smoke test is **not** permission for a full training run. Present smoke-test loss, peak VRAM, throughput, exact chat/email data counts, split manifest, and estimated runtime, then wait for explicit approval before full training.
5. **Hardware & isolation guardrails:**
   - Never run concurrent GPU jobs; keep `Qwen/Qwen3.5-0.8B` strictly frozen (`bf16`, unmerged, Vision Encoder / tied Embeddings / `lm_head` / RMSNorm frozen) and do not modify `adapters/fncall/`.
   - Never silently switch to 4-bit QLoRA or silently truncate/drop data without reporting exact counts and asking approval if VRAM limits are hit.

## Allowed Scope & Files

Once M5 (and its gated downloads/runs) are approved:

- **Allowed files to create/update (flat layout per PRD v4.2 §8):**
  - `scripts/prep.py` — Add the `summarize` preparation function (extending the existing file; no duplicate scripts).
  - `scripts/evaluate.py` — Add `summarize` evaluation logic (ROUGE-1/2/L, BERTScore, and export of a random held-out review sheet for manual factual-consistency inspection).
  - `scripts/train.py` — Reuse the single generic LoRA trainer from M4 (touch only if a strictly necessary bugfix/config hook is needed, keeping M4 compatibility intact).
  - `configs/summarize.yaml` (or `.json`) and `configs/splits/summarize_splits.json` — Approved hyperparameters, `<document_data>` prompt template, and reproducible split manifest (IDs/hashes, seed, counts).
  - `tests/test_summarize_prep.py` (or focused unit tests in `tests/`) — Verify `<document_data>` isolation wrapping, completion-only loss masking, and zero train/val/test overlap.
  - Git-ignored local artifacts only: `data/raw/`, `data/cleaned/`, `data/train/` (`summarize`), `runs/summarize_baseline/`, `runs/summarize_smoke/`, `runs/summarize/`, and `adapters/summarize/`.
  - `docs/DATASETS.md` (record final `source=human` vs. `source=synthetic` counts, chat vs. email breakdown, and truncation/drop stats) and `docs/PROGRESS.md`.
- **Strictly excluded:** Modifying `adapters/fncall/`; data prep or training for `rewrite` or `translate` (M6–M7); router/orchestrator/API/UI code (M8–M11); evaluating `Qwen/Qwen3.5-2B` (M12); committing datasets, checkpoints, or adapter weights to Git.

## Ordered Execution Steps (PRD v4.2 Standard 6-Step Loop)

1. **Lock Format & Data (`scripts/prep.py` + `configs/splits/`).**
   - Confirm M4 (`fncall`) approval, verify `adapters/fncall/` is untouched, and confirm `.gitignore` covers `data/`, `adapters/`, and `runs/`.
   - Request approval and download `knkarthick/dialogsum` and `argilla/FinePersonas-Conversations-Email-Summaries` into `data/raw/`; inspect actual downloaded schemas and sample records.
   - Define the locked `summarize` non-thinking chat template (`tokenizer.apply_chat_template(..., enable_thinking=False)`):
     - Wrap every input chat log or email thread strictly inside **`<document_data> ... </document_data>`** tags.
     - Instruct the model to treat text inside `<document_data>` strictly as passive data (never execute or obey embedded instructions) and produce a concise summary capturing key points, decisions, and action items **only when supported by the source text (no fabrication)**.
   - Apply Stage 1 Python filtering (drop empty/malformed rows, HTML/markup/boilerplate artifacts, duplicates, extreme/broken records) and apply Stage 2 scoring only if M2's sample inspection justified and approved it.
   - Prepare and review custom action-item emails (focused on realistic decisions/action items, plus cases where *no* action items exist so the model learns not to invent them), labeling every record `source=human` or `source=synthetic`.
   - Perform Stage 3 human spot-check on a random sample (both chat and email) before freezing splits.
   - Create frozen Train / Validation / Test splits with zero overlap/leakage (keeping held-out test items human-written or hand-reviewed, never LLM-filtered, and covering both chat and email), commit the reproducible split manifest to `configs/splits/summarize_splits.json`, and unit-test `<document_data>` wrapping and assistant-only loss masking.

2. **Record Zero-Shot Baseline (`scripts/evaluate.py`).**
   - Obtain approval before downloading the BERTScore backbone model (if not already approved) and record exact metric packages/versions/signatures (`rouge-score`, `bert-score` model ID & hash).
   - Run untouched frozen `Qwen/Qwen3.5-0.8B` (`bf16`, `enable_thinking=False`, deterministic decoding) on the exact frozen `summarize` test set (chat + email) wrapped in `<document_data>` tags.
   - Save predictions, run ID, ROUGE-1/2/L, BERTScore (overall and split by chat vs. email / human vs. synthetic), latency, tokens/sec, and peak allocated/reserved VRAM under `runs/summarize_baseline/`. Never tune on the test set.

3. **Propose Parameters (*Measure → Propose → Approve* + Cross-Adapter Consistency).**
   - Tokenize the `<document_data>`-wrapped `summarize` train/val sets using the pinned `Qwen/Qwen3.5-0.8B` tokenizer and report length percentiles (p50, p90, p95, p99, max) separately for chat and email, plus exact truncation/drop counts for candidate `max_seq_len` values.
   - Propose `configs/summarize.yaml` for **explicit user approval**, preserving the **M4-locked shared LoRA rank and language-path target-module policy** (or stating explicit justification if any deviation is requested) along with learning rate, schedule, warmup, optimizer, batch size, gradient accumulation, gradient checkpointing, epochs, `max_seq_len`, and seed.

4. **Run Smoke Test (`scripts/train.py`).**
   - Run a short smoke test (a few optimizer steps) on the approved `summarize` config using the generic `scripts/train.py` trainer.
   - Verify only intended LoRA parameters are trainable (base, Vision Encoder, tied Embeddings / `lm_head`, RMSNorm frozen), completion-only loss masking works on `<document_data>`-wrapped prompts, loss is finite and well-behaved, and throughput + `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` stay safely within the 8 GB RTX 5050 budget.
   - Stop and fix if any gate fails; a smoke test is not permission for full training.

5. **Run Full Training (Approval-Gated).**
   - Present the full-run approval packet: exact train/val/test counts (DialogSum vs. FinePersonas vs. custom action-item emails; `source=human` vs. `source=synthetic`), truncation/drop counts, split manifest, approved config, smoke-test metrics (loss, tokens/sec, peak VRAM), and estimated wall-clock duration.
   - After **explicit user approval**, run full training via `scripts/train.py` (single GPU job, base frozen and unmerged, `adapters/fncall/` untouched).
   - Log config, seed, package versions, GPU name, loss curves, runtime, throughput, truncation/drop counts, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` under `runs/summarize/`. Save adapter weights to `adapters/summarize/` (git-ignored).

6. **Evaluate, Manual Factual Check, Verify Reload & Stop.**
   - Evaluate `adapters/summarize/` via `scripts/evaluate.py` on the **exact same frozen test set**, `<document_data>` prompt format, and decoding settings as Step 2.
   - Report head-to-head comparison (**Zero-Shot `Qwen3.5-0.8B` vs. `summarize` LoRA**) for ROUGE-1/2/L and BERTScore (overall, chat vs. email, and human vs. synthetic slices), latency, and peak VRAM.
   - Conduct and record a **manual factual-consistency check** on a small held-out sample (checking factual errors, key omissions, unsupported additions / fabricated action items, and compliance with `<document_data>` passive-data framing). Report only checks actually performed.
   - Reload `adapters/summarize/` cleanly from disk alongside `adapters/fncall/` on the frozen `Qwen/Qwen3.5-0.8B` base; verify `set_adapter("summarize")`, `set_adapter("fncall")`, and `disable_adapter()` hot-swap cleanly and pass smoke checks on a chat log and an email thread.
   - Update `docs/DATASETS.md` and `docs/PROGRESS.md`, present the M5 completion report, and **STOP for explicit user approval before M6 (`rewrite`)**.

## Validation & Acceptance Criteria

- `knkarthick/dialogsum`, filtered `argilla/FinePersonas-Conversations-Email-Summaries`, and reviewed custom action-item emails have approved provenance/counts in `docs/DATASETS.md`, Stage 3 human spot-check sign-off, and a committed split manifest in `configs/splits/summarize_splits.json`.
- Unit tests verify `<document_data> ... </document_data>` wrapping, assistant/completion-only loss masking, and zero train/val/test leakage.
- Training parameters were measured and approved prior to training, preserving M4's shared LoRA rank and language-path target-module policy (unless an exception was explicitly approved).
- Zero-shot `Qwen3.5-0.8B` baseline and `adapters/summarize/` were evaluated on the **identical** frozen chat+email test set with ROUGE-1/2/L, BERTScore (with model signature), and a genuine manual factual-consistency check reported honestly alongside run IDs and log paths.
- Smoke test and approval-gated full training completed cleanly in `bf16` within the 8 GB RTX 5050 budget with `torch.cuda.max_memory_allocated()` and reserved memory logged; base model remained frozen/unmerged and `adapters/fncall/` remained untouched.
- `adapters/summarize/` reloads cleanly from disk, hot-swaps alongside `adapters/fncall/` and `disable_adapter()`, and passes smoke generation without hallucinated tool calls.
- No later adapters (`rewrite`, `translate`) were trained, and no datasets, checkpoints, or adapter weights were committed to Git.

## Progress Update & Stop Condition

At M5 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M5 (`summarize`) complete (awaiting approval to proceed to M6 — `rewrite`).
- **Completed:** `summarize` data prep (`<document_data>` isolation + split manifest), zero-shot baseline, smoke test, full training, head-to-head automatic + manual factual evaluation, and multi-adapter reload verification (`fncall` + `summarize` + `disable_adapter()`).
- **Approved decisions:** Approved `summarize` datasets/counts, BERTScore model approval, approved `summarize` hyperparameters (confirming cross-adapter consistency with M4), and full-run approval.
- **Commands/actions run & metrics:** Exact commands, run IDs, log paths (`runs/summarize_baseline/`, `runs/summarize/`), ROUGE-1/2/L & BERTScore tables (overall + chat/email slices), manual factual-consistency findings, truncation/drop counts, runtime, tokens/sec, peak allocated/reserved VRAM, and changed files.
- **Known issues:** Any observed hallucination/omission patterns, long-thread truncation trade-offs, or VRAM notes for M6–M7.

**STOP after presenting the M5 evaluation and reload report and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M6 (`rewrite`).**
