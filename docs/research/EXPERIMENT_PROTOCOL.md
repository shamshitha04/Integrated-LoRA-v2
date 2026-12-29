# Experiment Protocol — Integrated LoRA

**Version:** 1.0 (Aligned with `docs/PRD.md` v4.2)  
**Date:** 2026-12-11  
**Status:** **PLANNED PROTOCOL ONLY** — zero task training runs or final benchmark evaluations have been executed yet. Measured outputs will be recorded exclusively in `docs/research/RESULTS.md` starting in M12 (and per-adapter progress checkpoints in `docs/PROGRESS.md` during M4–M8).

---

## 1. Research Questions & Testable Hypotheses (Planned)

- **RQ1 — Memory Footprint:** What GPU (`torch.cuda.max_memory_allocated()`, `max_memory_reserved()`) and CPU (RSS) memory are required for the shared frozen `Qwen3.5-0.8B` (`bf16`) + 4 LoRA adapters + CPU-only router across loading, training, and serving on an 8 GB RTX 5050 Laptop GPU?
  - *Planned hypothesis:* Shared `0.8B` `bf16` + 4 adapters + CPU router will stay well under the 8 GB VRAM ceiling during serving (M1 measured ~1.60 GB peak for 4 diagnostic `r=8` adapters) and safely within 8 GB during sequential `bf16` adapter training, while keeping CPU router GPU usage strictly at `0 MB`.
- **RQ2 — Specialization vs. Scale:** How does each task-specialized `Qwen3.5-0.8B` LoRA adapter (`fncall`, `summarize`, `rewrite`, `translate`) perform relative to (a) untuned zero-shot `Qwen3.5-0.8B` and (b) untuned same-family **`Qwen3.5-2B`** (and optional 4-bit `Qwen3.5-4B` if separately approved) on identical frozen test splits?
  - *Planned hypothesis:* Task-specific LoRA adaptation on `0.8B` will substantially outperform zero-shot `0.8B` across all four tasks and match or exceed untuned `2B` on structured `fncall`, tone-controlled `rewrite`, and 6-direction `EN`/`HI`/`TE` translation — while potentially showing mixed results on open-ended abstractive summarization (reported honestly regardless of outcome).
- **RQ3 — Multilingual Indic Translation (`EN↔HI`, `EN↔TE`, `HI↔TE`):** How does translation quality (`chrF++`, `spBLEU`) vary across all 6 directions on `IN22-Gen`, `IN22-Conv`, and `FLORES+`, and how does **direct `HI↔TE`** compare against **2-hop pivot `HI→EN→TE` / `TE→EN→HI`** in quality and latency?
  - *Planned hypothesis:* `EN↔HI` and `EN↔TE` will outperform `HI↔TE` due to higher parallel data diversity; direct `HI↔TE` will run at ~0.5× the latency of 2-hop pivot `HI→EN→TE`, while pivot vs. direct quality may differ between technical (`LTRC`) and conversational (`IN22-Conv`) domains.
- **RQ4 — Multilingual Routing & Orchestrator Reliability:** How accurately does the CPU embedding router classify single- and multi-task requests (including **Hinglish** and **Telugu-script** prompts), and how reliably does the deterministic orchestrator complete workflows with **`Unauthorized executions = 0`**?
- **RQ5 — Quality / Latency / Memory Trade-offs:** What end-to-end trade-offs emerge across measured configurations (including, if separately approved in M12, an ablation comparing **1 mixed-task LoRA vs. 4 separate LoRAs + CPU Router** under matched data/compute budgets)?

---

## 2. Controlled Hardware, Software & Decoding Setup

- **Hardware Target:** Dell Alienware 15 | Intel Core 7 240H | NVIDIA GeForce RTX 5050 Laptop GPU (`7.933 GiB` VRAM, `sm_120`, `bf16`) | WSL2 Ubuntu (`7.6 GiB` WSL2 RAM + `2.0 GiB` swap; `941 GiB` free disk).
- **Primary Base Model (Pinned in M1):** `Qwen/Qwen3.5-0.8B` @ commit `2fc06364715b967f1860aea9cf38778875588b17` (`apache-2.0`, `Qwen3_5ForCausalLM`, `torch.bfloat16`, base weights frozen & unmerged).
- **Same-Family Eval Comparator (M12, Approval-Gated):** Untuned `Qwen/Qwen3.5-2B` (pinned commit SHA verified in M2; exact precision logged at run time) + optional 4-bit `Qwen/Qwen3.5-4B` only if VRAM permits and separately approved.
- **Chat Template & Non-Thinking Control:** Every baseline, adapter, and comparator evaluation uses `tokenizer.apply_chat_template(..., enable_thinking=False, add_generation_prompt=True)` to prevent chain-of-thought verbosity drift.
- **Deterministic Decoding Controls:** Fixed greedy decoding (`do_sample=False`, `temperature` unset/disabled, fixed task-specific `max_new_tokens`, fixed random seed logged per run) identical across zero-shot `0.8B`, each LoRA adapter, and `Qwen3.5-2B`.
- **Cross-Adapter LoRA Consistency (PRD v4.2 §2.2):** Exact LoRA rank, alpha, dropout, LR, batch size, epochs, and `max_seq_len` are **not** hardcoded here; they are proposed per adapter after measuring tokenized lengths and VRAM headroom, and the shared rank + language-path target-module policy approved in **M4** is held consistent across **M4–M7**.
- **Completion-Only Loss Masking:** All SFT runs mask System and User prompt tokens (`label = -100`) and compute cross-entropy loss strictly on assistant completion tokens (unit-tested before training).

---

## 3. Data Splitting, Leakage Prevention & Provenance Rules

1. **Frozen Versioned Splits:** Every adapter (M4–M7) and the CPU router (M8) commits a reproducible split manifest (`configs/splits/<task>_splits.json`) containing record IDs/hashes, seed, and exact split counts before zero-shot baseline evaluation.
2. **Strict Separation:** Validation splits are used for hyperparameter/threshold selection and early diagnostics; **frozen test splits are never used for tuning, filtering, or prompt iteration**.
3. **Translation Split-Before-Reverse:** Original parallel pairs (`Samanantar`, `LTRC`) are split into Train / Val / Test **before** generating reversed directions, keeping both directions of any pair strictly inside the same split, and deduplicating (exact + normalized) against `IN22-Gen`, `IN22-Conv`, and `FLORES+`.
4. **Thread Grouping (`FinePersonas`):** Email summaries sharing a `conversation_id` are assigned to the same split to prevent reply-chain leakage.
5. **No LLM Filtering on Held-Out Test Sets:** Stage 2 similarity scoring (proposed only for `Samanantar` training candidates) is strictly prohibited on validation/test benchmarks.
6. **Synthetic-Data Bias Disclosure:** Every training and test split logs exact `source=human` vs. `source=synthetic` counts in `docs/DATASETS.md`; human vs. synthetic test slices are reported separately in `RESULTS.md`, and any same-family synthetic provenance (e.g., `FinePersonas` generated by `Qwen/Qwen2.5-72B-Instruct`, or synthetic `fncall`/`rewrite` examples) is explicitly disclosed as a potential evaluation bias.

---

## 4. Per-Task Metrics, Signatures & Evaluation Rubrics

Acceptance targets for each adapter are established from the **zero-shot baseline and validation split before inspecting final test results** (never invented post-hoc).

| Component | Frozen Test Sets | Primary & Secondary Automatic Metrics | Manual / Human Evaluation Rubric |
| :--- | :--- | :--- | :--- |
| **M4 `fncall`** | [BFCL v4 single-turn subset](FNCALL.md), When2Call MCQ and matched generation, Local Tools regression | BFCL Python AST pass rate by category, irrelevant-tool abstention, paired differences. When2Call candidate accuracy and call decisions. Local schema validity, exact normalized arguments, explicit field matches and clarification recall. | Review wrong tools, missed clarifications, invented values and false calls. A no-call decision alone does not establish answer quality. |
| **M5 `summarize`** | `DialogSum` test (`source=human`) + held-out email split (reported separately) | 1. `ROUGE-1`, `ROUGE-2`, `ROUGE-L` (F1, `rouge-score` version logged)<br>2. `BERTScore` F1 (backbone model ID & hash logged) | Manual factual-consistency audit on ≥30 random held-out items (chat + email): score factual errors, key omissions, unsupported/fabricated action items, and `<document_data>` compliance. |
| **M6 `rewrite`** | CoEdIT held-out test + `JFLEG` test (`748` rows) + hand-reviewed 5-tone test (`150` rows, 30/tone) | 1. `SARI` on CoEdIT (implementation & version logged)<br>2. `GLEU` on `JFLEG` (4 human references)<br>3. Edit-rate / copy-rate diagnostic (guards against rewarding unnecessary changes) | Manual check on ≥50 balanced held-out items (10/tone): 1–5 Likert rating for target-tone accuracy, grammar/fluency, and meaning preservation (flagging unnecessary edits or added facts). |
| **M7 `translate`** | `IN22-Gen`, `IN22-Conv`, `FLORES+` (`devtest`), + held-out corpus split across **all 6 directions** (`EN↔HI`, `EN↔TE`, `HI↔TE`) | 1. **`chrF++`** (primary, `sacrebleu` signature logged)<br>2. **`spBLEU`** with `flores200` tokenizer (secondary, `sacrebleu` signature logged)<br>*Always reported per direction (never pooled only).* | Manual check on ≥20 items/direction (≥120 total) by a fluent English/Hindi/Telugu reviewer: meaning preservation, target-script accuracy, omissions, and named-entity/number fidelity. |
| **M8 CPU Router** | Frozen hand-reviewed 5-label test set (single, multi-task, ambiguous, Hinglish, Telugu-script) | Exact-match accuracy, **macro-F1**, per-label P/R/F1, confusion matrix, **multi-step plan exact-match**, slice scores (Hinglish, Telugu-script, `general_chat` fallback), CPU latency (p50/p95 ms), CPU RAM, `0 MB` GPU VRAM. | Qualitative inspection of misrouted Hinglish, Telugu-script, and ambiguous multi-step prompts. |
| **M9–M11 System & Safety** | `tests/test_safety_suite.py` + end-to-end single & multi-step suite | 1. **`Unauthorized executions = 0`** (prompt injection, unconfirmed/denied writes, non-allowlisted tools, malformed/SQLi args)<br>2. Workflow completion rate, retry count, per-step & end-to-end latency (ms), throughput (tok/s), peak allocated/reserved GPU VRAM. | End-to-end UI & SSE telemetry inspection confirming zero fabricated events. |

### Variability & Statistical Testing Policy
- Report exact sample sizes (`N`), any excluded/truncated rows, and paired bootstrap confidence intervals (95% CI, e.g., 1,000 resamples) for headline baseline vs. adapter vs. `Qwen3.5-2B` comparisons where feasible.
- **Never claim statistical significance** unless a paired significance test (e.g., paired bootstrap / McNemar's test) was actually executed and its p-value/CI is recorded in `RESULTS.md`.
- Record reviewer language proficiency and exact sample count for every manual check; never describe unperformed checks as human evaluation.

---

## 5. Planned M12 Ablations & Resource Reporting Rules

1. **Direct `HI↔TE` vs. Pivot `HI→EN→TE` / `TE→EN→HI` (`RQ3`):** Run both modes on the identical frozen `IN22-Gen`, `IN22-Conv`, and `FLORES+` `HI↔TE` test sets through `src/orchestrator.py`, comparing per-direction `chrF++`, `spBLEU`, end-to-end latency, and manual error-compounding patterns.
2. **Memory & Latency Accounting (`RQ1`, `RQ5`):** Log `torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`, active allocated VRAM, CPU RSS, and wall-clock latency per stage. **Strictly separate measured GPU VRAM from static checkpoint disk sizes** (never treat disk file arithmetic as measured GPU VRAM).
3. **Optional Mixed-Task LoRA Ablation (Approval-Gated in M12):** If explicitly approved, train **1 mixed-task LoRA** on the union of M4–M7 training splits with matched LoRA rank/target modules, total step/data budget, and identical decoding settings, and evaluate on all 4 frozen test sets to measure task interference vs. 4 separate LoRAs + CPU Router. If compute/time precludes a fair matched comparison, document it transparently as **Future Work** in `RESULTS.md`.
4. **Run Provenance:** Every reported number in `docs/research/RESULTS.md` must trace to a logged `run_id`, pinned model SHA, config path, and JSON log under `runs/`.
