# Milestone 2 Plan — Dataset Audit, Licensing & Research Protocol

## Goal

Verify dataset cards, licenses, access agreements, schemas, splits, and real sample quality for all four adapters (`fncall`, `summarize`, `rewrite`, `translate`), the CPU router, and evaluation/comparator models under **PRD v4.2** (`docs/PRD.md`). Produce an approval-ready dataset & hybrid-filtering specification (`docs/DATASETS.md`) alongside the initial research literature review (`docs/research/LITERATURE_REVIEW.md`) and experiment protocol (`docs/research/EXPERIMENT_PROTOCOL.md`), and propose evidence-backed sample sizes and sequence-length cutoffs measured with the pinned `Qwen/Qwen3.5-0.8B` tokenizer.

This milestone is strictly an **audit, sample-inspection, and protocol-design** milestone. It does **not** authorize downloading full datasets, downloading evaluation/router/scoring models, writing preprocessing/training scripts, implementing `src/tools.py` (M3), or running training. Creating this plan is preparation only.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Locks the updated dataset lineup (`glaive-function-calling-v2`, `knkarthick/dialogsum` + `argilla/FinePersonas-Conversations-Email-Summaries`, `grammarly/coedit`, `ai4bharat/samanantar` + gated `LTRC`, frozen benchmarks `IN22-Gen`/`IN22-Conv`/`FLORES-200`/`FLORES+`), defines the 3-stage hybrid sampling pipeline, enforces *Measure → Propose → Approve* (§2.2), and places `src/tools.py` in **M3**.
- **Pending prerequisites:**
  - **M0 (`plan0.md`)** and **M1 (`plan1.md`)** have not been executed or approved yet (the pinned `Qwen/Qwen3.5-0.8B` tokenizer from M1 is needed to compute tokenized length distributions for sequence-length cutoffs).
  - `docs/DATASETS.md` and `docs/research/` do not exist yet.
- **Note on legacy plan:** `docs/plans/M2_plan.md` (Oct 27) reflects the superseded spec (SAMSum, `Qwen3-4B`, M2b tool registry) and is superseded by this PRD v4.2 plan (`plan2.md`).

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0** and **M1** before starting M2.
2. **Sample-first filtering rule (mandatory):**
   > **Inspect a sample of each dataset first. Only propose model-based scoring for datasets where Python rules alone cannot catch the noise you actually observe.**
3. **No unauthorized downloads:**
   - Do **not** download full datasets, evaluation models (`Qwen/Qwen3.5-2B`, BERTScore), router embedding models (`intfloat/multilingual-e5-small`), or Stage 2 scoring models (`sentence-transformers/LaBSE`, `Qwen/Qwen3-4B-Instruct-2507`) during M2.
   - For sample inspection, prefer zero-download Hugging Face Dataset Viewer previews / official card samples / metadata. If inspecting a small sample of a gated or non-previewable dataset requires a lightweight streaming read or HF authentication, explicitly ask the user first (and confirm gated terms have been accepted on huggingface.co).
4. **License rigor:** Never assume the summary table in `docs/PRD.md` is sufficient. Verify the current live dataset/model card and underlying-data notices. If a license, access agreement, or redistribution/derivative term is ambiguous or restrictive, mark it **unresolved** and stop for user review rather than interpreting it as permission.
5. **M3 boundary:** Do **not** write `src/tools.py` or finalize custom `fncall` synthetic examples in M2; tool schemas are defined and approved in **M3 (Local Tool Registry)**.
6. **No fabricated evidence:** Keep all proposed counts, cutoffs, and hypotheses clearly labeled as *proposed*; do not create `docs/research/RESULTS.md` with placeholder or unmeasured numbers.

## Allowed Scope & Files

Once M2 is approved:

- **Allowed files to create/update:**
  - `docs/DATASETS.md` — Verified sources, URLs, access dates, licenses, gating terms, schemas/splits, observed sample noise findings, proposed Stage 1 / Stage 2 / Stage 3 filtering pipeline, tokenized length distributions, proposed sample sizes & sequence-length cutoffs, and `source=human` vs. `source=synthetic` plan.
  - `docs/research/LITERATURE_REVIEW.md` — Verified primary references (opened URL/DOI + `verified`/`unverified` tag), summaries, limitations, and relevance to `RQ1`–`RQ5`.
  - `docs/research/EXPERIMENT_PROTOCOL.md` — Formal protocol covering `RQ1`–`RQ5`, baselines (`Qwen3.5-0.8B` zero-shot, `Qwen3.5-2B` comparator), frozen splits, prompts/non-thinking decoding controls, per-task & per-direction metrics, human-evaluation rubrics, memory/latency methodology, and optional M12 ablations.
  - `docs/PROGRESS.md` — Updated at M2 completion.
- **Strictly excluded:** Full dataset payloads (`data/`), split manifests (`configs/splits/`), preprocessing/training/eval scripts (`scripts/prep.py`, `train.py`, `evaluate.py`), `src/tools.py`, package installs, or model downloads.

## Ordered Execution Steps

1. **Confirm M0/M1 gates and M2 approval.**
   - Read `docs/PROGRESS.md` to confirm M0 and M1 are approved, note the pinned `Qwen/Qwen3.5-0.8B` revision/tokenizer from M1, and confirm HF authentication / gated-dataset acceptance status (without printing any token).

2. **Audit official cards, licenses, access terms, and schemas for every candidate source.**
   - Inspect live cards/documentation and record canonical URL, revision/version, date checked, exact license & underlying-data notices, gating/access terms, attribution requirements, redistribution/derivative constraints, configs, columns, and split names for:
     - **`fncall`:** `glaiveai/glaive-function-calling-v2` + planned custom project-owned examples for the 4 local SQLite tools (schemas deferred to M3).
     - **`summarize`:** `knkarthick/dialogsum` (`CC BY-NC-SA 4.0`, avoiding SAMSum's ND clause), `argilla/FinePersonas-Conversations-Email-Summaries` (verify exact Qwen/dataset license terms), and planned custom action-item emails.
     - **`rewrite`:** `grammarly/coedit` (`Apache-2.0`), planned custom 5-tone pairs (`professional`, `friendly`, `polite`, `assertive`, `casual`), and optional `JFLEG` benchmark (verify license before including).
     - **`translate` (all 6 directions: `EN↔HI`, `EN↔TE`, `HI↔TE`):** `ai4bharat/samanantar` (`EN↔HI`, `EN↔TE`), gated `ltrciiith/The-LTRC-Hindi-Telugu-Parallel-Corpus` (`HI↔TE`), and frozen benchmarks `ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv`, and `FLORES-200` / `FLORES+`.
     - **Router (M8):** Planned 5-label prompt dataset (`fncall`, `summarize`, `rewrite`, `translate`, `general_chat`) covering single-task, multi-task, ambiguous, missing-info, Hinglish, and Telugu-script prompts.
     - **Extra models (list separately for later download approval):** `Qwen/Qwen3.5-2B` (and optional 4-bit `Qwen/Qwen3.5-4B`), `intfloat/multilingual-e5-small` (CPU router), BERTScore backbone, and any Stage 2 scoring/synthetic model only if justified in Step 3.

3. **Inspect a sample of each dataset first and diagnose concrete noise.**
   - **Inspect a sample of each dataset first. Only propose model-based scoring for datasets where Python rules alone cannot catch the noise you actually observe.**
   - Using lightweight sample inspection (card previews / HF Dataset Viewer / approved small sample reads — no full downloads), examine representative rows from each dataset and log specific observed defects (e.g., broken JSON/tool syntax in Glaive, boilerplate/HTML/persona artifacts in FinePersonas, instruction formatting quirks in CoEdIT, misaligned or wrong-script pairs in Samanantar/LTRC).
   - For **each** dataset, map observed noise to:
     - **Stage 1 (Python rules):** Exact deterministic checks that catch observed issues (empty/malformed rows, JSON validation, HTML/markup/placeholder stripping, script-ratio checks, length/length-ratio filters, exact & normalized deduplication, source balancing).
     - **Stage 2 (Model-based scoring — conditional only):** Propose model-based scoring (e.g., `sentence-transformers/LaBSE` or `intfloat/multilingual-e5-small` for semantic alignment in `translate`) **only** for datasets where the inspected sample revealed semantic/alignment noise that Stage 1 Python rules demonstrably cannot catch. Explicitly justify why Stage 1 is insufficient, and exclude Stage 2 where Python rules suffice. Confirm held-out test sets are **never** LLM-filtered.
     - **Stage 3 (Human spot-check):** Define the random sample review size and checklist per adapter before training approval.

4. **Measure tokenized length distributions and propose cutoffs & sample sizes (Measure → Propose → Approve).**
   - Tokenize inspected sample records (in non-thinking chat format) using the pinned `Qwen/Qwen3.5-0.8B` tokenizer from M1 (noting its 248K vocabulary and Indic token efficiency across English, Hindi, and Telugu).
   - Report observed token-length percentiles (e.g., p50, p90, p95, p99, max) per dataset/direction and propose justified `max_seq_len` cutoffs and provisional training/validation/test sample sizes — **never hardcoding assumptions without observed distribution data**.
   - Define strict data-hygiene and leakage rules in `docs/DATASETS.md`:
     - Split original translation pairs into Train / Validation / Test **before** reversing directions (`EN↔HI`, `EN↔TE`, `HI↔TE`).
     - Deduplicate across all splits, reversed directions, and external benchmarks (`IN22-Gen`, `IN22-Conv`, `FLORES`).
     - Track `source=human` vs. `source=synthetic` provenance separately; keep final test sets human-written or hand-reviewed; commit reproducible split manifests to `configs/splits/` in M4–M7.

5. **Write `docs/DATASETS.md`.**
   - Consolidate all verified source records, license tables, unresolved legal/access flags, sample-inspection noise logs, conditional Stage 1/2/3 filtering plans, tokenized length measurements, and proposed sample sizes/cutoffs into `docs/DATASETS.md`.

6. **Draft `docs/research/LITERATURE_REVIEW.md`.**
   - Survey primary papers covering LoRA/PEFT and multi-adapter serving, small-LM specialization vs. larger untuned models, multilingual Indic translation (`EN`/`HI`/`TE`, direct vs. pivot), multi-task routing/orchestration, and tool-calling safety/prompt-injection defense.
   - Record paper, year, method, models/datasets, findings, limitations, and project relevance. Every reference must include an actually opened URL or DOI and be marked `verified` or `unverified` (unverified items cannot be cited as established support). Make no unsupported novelty claims.

7. **Draft `docs/research/EXPERIMENT_PROTOCOL.md`.**
   - Specify `RQ1`–`RQ5`, baselines (`Qwen3.5-0.8B` zero-shot, `Qwen3.5-2B` same-family comparator), frozen splits, non-thinking chat prompts and deterministic decoding settings, per-adapter and per-direction metrics:
     - `fncall`: JSON validity, tool accuracy, argument exact-match, `clarify` rate, `no_tool` rate, safety-suite `Unauthorized executions = 0`
     - `summarize`: ROUGE-1/2/L, BERTScore, manual factual-consistency check
     - `rewrite`: SARI, optional GLEU (`JFLEG` if license allows), manual tone/meaning check
     - `translate`: per-direction `chrF++` (primary) and `spBLEU` (`flores200` tokenizer, with signatures) on `IN22-Gen`, `IN22-Conv`, `FLORES`, plus direct `HI↔TE` vs. `HI→EN→TE` pivot comparison and manual check
     - `router` & `system`: accuracy, macro-F1, confusion matrix (including Hinglish & Telugu script), multi-step plan exact-match, latency, throughput, GPU/CPU memory (`torch.cuda.max_memory_allocated()`)
   - Define human-evaluation rubrics (reviewer language fluency, sample count, agreement check), synthetic-data bias disclosure, and the optional approval-gated M12 ablation (1 mixed-task LoRA vs. 4 separate LoRAs + Router).

8. **Present approval package, update `docs/PROGRESS.md`, and stop.**
   - Present a concise approval summary listing: (a) verified vs. unresolved licenses/gated access items, (b) observed sample noise & which datasets (if any) justify Stage 2 model-based scoring, (c) proposed sample sizes & sequence-length cutoffs, and (d) all future dataset/model downloads requiring explicit approval.
   - Update `docs/PROGRESS.md` and propose **M3 (Local Tool Registry — `src/tools.py`)** as the next sequential milestone (alongside dataset-download approvals once ready).

## Validation & Acceptance Criteria

- `docs/DATASETS.md` documents canonical URL, date checked, verified license/access terms, schema/splits, unresolved items, and `source=human` vs. `source=synthetic` tracking for every candidate dataset and extra model.
- A sample of **every** candidate dataset was inspected first, concrete observed noise is recorded, and Stage 2 model-based scoring is proposed **only** where Python rules alone cannot catch the noise actually observed.
- Proposed sample sizes and `max_seq_len` cutoffs are backed by observed `Qwen/Qwen3.5-0.8B` tokenized length distributions (no unmeasured defaults), and held-out test sets are strictly excluded from LLM filtering and tuning.
- Translation plan covers all 6 directions (`EN↔HI`, `EN↔TE`, `HI↔TE`) with split-before-reverse hygiene, cross-split/benchmark deduplication, and Stage 3 manual review.
- `docs/research/LITERATURE_REVIEW.md` cites only actually opened URLs/DOIs with explicit `verified`/`unverified` tags and makes no unsupported novelty claims.
- `docs/research/EXPERIMENT_PROTOCOL.md` covers `RQ1`–`RQ5`, baselines (`0.8B` & `2B`), metrics, human-evaluation protocol, and memory/latency measurement without presenting planned experiments as completed results.
- Zero full datasets downloaded, zero extra models downloaded, zero packages installed, zero scripts or `src/tools.py` created.

## Progress Update & Stop Condition

At M2 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M2 complete (awaiting approval of dataset sources, licenses, sampling plan, and progression to M3).
- **Completed:** Sources audited with dates, sample-inspection noise findings, tokenized length measurements, and creation of `docs/DATASETS.md`, `docs/research/LITERATURE_REVIEW.md`, and `docs/research/EXPERIMENT_PROTOCOL.md`.
- **Approved decisions:** Distinguish clearly between already-approved items vs. newly proposed dataset/sampling/scoring decisions still pending approval.
- **Commands/actions run:** Exact commands/checks executed and files created.
- **Known issues:** Any unresolved license/gating conditions (e.g., `LTRC`, `IN22`, `FinePersonas`, `JFLEG`), sample-access limitations, and pending download approvals.

**STOP after presenting the M2 audit, sample-noise justification, and dataset/protocol approval request. Wait for explicit user approval before downloading any datasets or moving to M3 (Local Tool Registry).**
