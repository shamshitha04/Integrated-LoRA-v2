# Milestone 12 Plan — Full Evaluation & Research Ablations

## Goal

Execute controlled, fully reproducible evaluations answering all five project research questions (**`RQ1`–`RQ5`**) on identical frozen test splits, and record all measured evidence — backed by exact run IDs, pinned model revisions, metric signatures, and log paths — in **`docs/research/RESULTS.md`** under **PRD v4.2** (`docs/PRD.md`).

Core controlled comparisons in M12:
1. **Specialization vs. Scale (`RQ2`):** Untuned zero-shot `Qwen/Qwen3.5-0.8B` vs. each trained LoRA adapter (`fncall`, `summarize`, `rewrite`, `translate`) vs. untuned **`Qwen/Qwen3.5-2B`** (and optional approval-gated 4-bit `Qwen3.5-4B` if VRAM permits) on the **exact same frozen test splits**.
2. **Direct vs. Pivot Indic Translation (`RQ3`):** Per-direction evaluation across all 6 directions (`EN↔HI`, `EN↔TE`, `HI↔TE`) plus **direct `HI↔TE` vs. 2-hop pivot `HI→EN→TE` / `TE→EN→HI`** through `src/orchestrator.py`.
3. **Memory, Latency, Throughput & End-to-End Reliability (`RQ1`, `RQ4`, `RQ5`):** Measured GPU allocated/reserved VRAM (`torch.cuda.max_memory_allocated()` / `max_memory_reserved()`), CPU router RAM & latency, single-task vs. multi-step workflow completion, and safety-suite **`Unauthorized executions = 0`**.
4. **(Optional, Approval-Gated Ablation for `RQ5`):** **1 mixed-task LoRA vs. 4 separate LoRA adapters + CPU Router** under matched data exposure, training budget, and identical frozen test splits (or explicitly documented as future work if compute does not permit a fair comparison).

Creating this plan is preparation only. It grants **no** approval to download `Qwen/Qwen3.5-2B` (or `4B`), run the optional mixed-LoRA training ablation, or execute Milestone 12.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Defines `RQ1`–`RQ5`, the eval-only `Qwen/Qwen3.5-2B` comparator (§3.1), direct vs. pivot translation, system memory/latency trade-offs, the optional mixed-task ablation, and strict scientific integrity rules (§6 M12, §7).
- **Pending prerequisites:**
  - **M0–M11 (`plan0.md`–`plan11.md`)** have not been executed or approved yet.
  - `docs/research/EXPERIMENT_PROTOCOL.md` (M2), frozen split manifests (`configs/splits/`, M4–M8), all four trained adapters (M4–M7), `src/router.py` (M8), `src/orchestrator.py` (M9), and `src/api.py` (M10) do not exist yet.
  - `docs/research/RESULTS.md` does not exist yet (intentionally deferred until real measured results exist).

## Preconditions & Approval Gates

1. **Sequential gates:** Complete and obtain explicit user approval for **M0–M11** in order before starting M12.
2. **Comparator model download gate:** Before downloading **`Qwen/Qwen3.5-2B`** (and optional **`Qwen/Qwen3.5-4B`** if proposed), inspect and present each model card's exact repo ID, license, pinned commit revision, download size, and expected VRAM footprint, then obtain **explicit user approval**. Never silently swap comparators or precision.
3. **Optional mixed-LoRA ablation gate:** Do **not** train the 1-mixed-task LoRA ablation without explicit separate user approval specifying the matched dataset budget, LoRA config, training steps/epochs, and estimated GPU runtime. If skipped or unfeasible on available compute, document it honestly as future work.
4. **Scientific integrity & fairness rules (§7):**
   - Compare every system on the **exact same frozen test examples**, prompt templates (`enable_thinking=False`), and deterministic decoding settings from `docs/research/EXPERIMENT_PROTOCOL.md`.
   - Never tune prompts, thresholds, or weights on final test sets.
   - Strictly separate **measured GPU memory** (`torch.cuda.max_memory_allocated()` / `max_memory_reserved()`) from estimated disk/parameter storage; never present file-size arithmetic as measured VRAM.
   - Report negative, mixed, and failed runs honestly; disclose synthetic-data bias where applicable; claim statistical significance or human evaluation **only** when actually performed and logged.

## Allowed Scope & Files

Once M12 (and any gated downloads/ablations) are approved:

- **Allowed files to create/update (per PRD v4.2 §8):**
  - `docs/research/RESULTS.md` — Authoritative measured findings for `RQ1`–`RQ5`, containing only verified tables, exact run IDs, pinned revisions, metric signatures, sample counts/exclusions, variability estimates/CIs where computed, and log paths under `runs/`.
  - `scripts/evaluate.py` — Extend cleanly (if needed) to run the eval-only `Qwen/Qwen3.5-2B` comparator, `HI→EN→TE` / `TE→EN→HI` pivot evaluation, and consolidated memory/latency/end-to-end benchmark runners without breaking M4–M8 evaluation functions.
  - Git-ignored local artifacts only: `runs/m12_comparator_2b/`, `runs/m12_pivot/`, `runs/m12_system/`, and (only if separately approved) `runs/m12_mixed_ablation/` + `adapters/mixed_ablation/`.
  - `docs/PROGRESS.md` — Updated at M12 completion.
- **Strictly excluded:** Retraining or modifying the four approved task adapters (`adapters/fncall/`–`translate/`), altering frozen test splits (`configs/splits/`), writing final paper/demo prose (`README.md`, `ARCHITECTURE.md`, `PAPER_OUTLINE.md` belong to M13), or committing raw runs/weights to Git.

## Ordered Execution Steps

1. **Confirm M0–M11 gates, frozen splits, and comparator download approvals.**
   - Read `docs/PROGRESS.md` and `docs/research/EXPERIMENT_PROTOCOL.md` to lock exact test split manifests (`configs/splits/`), prompt templates, decoding parameters, and metric signatures (`sacrebleu`/`flores200`, `rouge-score`, `bert-score`, `SARI`, optional `GLEU`, `src/tools.py` validator).
   - Verify no frozen test split has changed since M4–M8 baselines.
   - Present the `Qwen/Qwen3.5-2B` (and optional 4-bit `Qwen/Qwen3.5-4B`) model card details (license, pinned commit SHA, download size, expected VRAM) and wait for explicit approval before downloading.

2. **Run eval-only same-family comparator (`Qwen/Qwen3.5-2B`, `RQ2`).**
   - Load untuned `Qwen/Qwen3.5-2B` at its pinned revision (`enable_thinking=False`, deterministic decoding; exact precision recorded) and evaluate zero-shot on the **identical frozen test splits** for all four tasks:
     - `fncall` (JSON validity, tool accuracy, argument exact-match, `clarify`, `no_tool`)
     - `summarize` (ROUGE-1/2/L, BERTScore — overall + chat vs. email)
     - `rewrite` (SARI on CoEdIT, optional GLEU on `JFLEG`)
     - `translate` (per-direction `chrF++` and `spBLEU` on `IN22-Gen`, `IN22-Conv`, `FLORES`, and held-out corpus split across all 6 directions)
   - Log predictions, exact run IDs, runtime, throughput (tokens/sec), and peak `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` under `runs/m12_comparator_2b/`.
   - *(If separately approved and feasible within 8 GB VRAM, repeat cleanly for eval-only 4-bit `Qwen/Qwen3.5-4B`, clearly distinguishing its precision from `bf16` models.)*

3. **Run direct `HI↔TE` vs. pivot `HI→EN→TE` / `TE→EN→HI` evaluation (`RQ3`).**
   - Evaluate both `HI→EN→TE` and `TE→EN→HI` 2-hop pivot translation through `src/orchestrator.py` using `adapters/translate/` on the **exact same frozen `IN22-Gen`, `IN22-Conv`, `FLORES`, and held-out `HI↔TE` test items** used for direct `HI↔TE` in M7.
   - Record per-direction `chrF++` and `spBLEU` (`flores200` tokenizer, with signatures), end-to-end 2-hop latency vs. 1-hop direct latency, and a manual error check comparing meaning drift, omissions, and named-entity/number fidelity (`runs/m12_pivot/`).

4. **Measure system memory, latency, throughput & end-to-end reliability (`RQ1`, `RQ4`, `RQ5`).**
   - Run a reproducible benchmark suite (`runs/m12_system/`) measuring:
     - **Memory (`RQ1`):** Measured GPU allocated & reserved VRAM for (a) base `0.8B` only, (b) base `0.8B` + all 4 adapters loaded & actively switching, (c) training peaks from M4–M7 logs, and (d) untuned `2B` comparator — plus measured CPU RSS for `src/router.py` (`0 MB` GPU VRAM) and total process RAM. Keep checkpoint disk sizes clearly separated from measured VRAM.
     - **Latency & throughput (`RQ5`):** CPU routing latency (p50/p95 ms), adapter hot-swap latency (ms), per-step generation latency & tokens/sec, and single-task vs. multi-step (2–4 steps) end-to-end latency over the orchestrator / FastAPI SSE pipeline.
     - **Routing & workflow reliability (`RQ4`):** Consolidate M8 router metrics (accuracy, macro-F1, confusion matrix, multi-step plan exact-match, Hinglish & Telugu-script slices), end-to-end multi-step task completion rate, retry recovery counts, and confirm **`Unauthorized executions = 0`** on `tests/test_safety_suite.py`.

5. **(Optional, Strictly Approval-Gated) Run 1 Mixed-Task LoRA vs. 4 Separate LoRAs + Router ablation (`RQ5`).**
   - Only if the user explicitly approves compute/time for this ablation:
     - Train a single mixed-task LoRA adapter on `Qwen/Qwen3.5-0.8B` (`bf16`) combining the exact M4–M7 training splits with **comparable total data exposure, matching shared LoRA rank/target modules, and identical decoding settings** (smoke test → approval → full run under `runs/m12_mixed_ablation/`).
     - Evaluate on the exact same frozen test splits for all 4 tasks and compare task interference, quality, VRAM, and latency directly against the 4 separate adapters + CPU router.
   - If not run, explicitly mark this ablation as **Planned / Future Work (Not Run)** in `docs/research/RESULTS.md`.

6. **Compile `docs/research/RESULTS.md`, update `docs/PROGRESS.md`, and stop.**
   - Populate `docs/research/RESULTS.md` organized cleanly by **`RQ1`–`RQ5`**, ensuring every single table cites:
     - Exact run IDs and `runs/...` log paths
     - Pinned model revisions, adapter configs, and metric signatures
     - Exact sample counts, exclusions, human vs. synthetic split breakdowns, and variability estimates/CIs where computed
     - Honest discussion of negative/mixed findings, synthetic-data bias notes, and hardware/scope limitations (no exaggerated claims).
   - Update `docs/PROGRESS.md` and **STOP for explicit user approval before M13 (Final Demo & Documentation)**.

## Validation & Acceptance Criteria

- `docs/research/RESULTS.md` exists and answers all five research questions (`RQ1`–`RQ5`) using **100% real measured outputs** backed by verifiable run IDs, pinned revisions, metric signatures, and `runs/` paths (zero fabricated numbers).
- Head-to-head comparison tables cover untuned `Qwen3.5-0.8B` vs. each trained adapter (`fncall`, `summarize`, `rewrite`, `translate`) vs. untuned `Qwen3.5-2B` on **identical frozen test splits** and decoding settings.
- Per-direction `chrF++` and `spBLEU` (`flores200` tokenizer) are reported for all 6 translation directions plus direct `HI↔TE` vs. pivot `HI→EN→TE` / `TE→EN→HI` quality and latency.
- Measured GPU VRAM (`torch.cuda.max_memory_allocated()` / `max_memory_reserved()`), CPU router RAM/latency, end-to-end workflow completion, and safety-suite **`Unauthorized executions = 0`** are recorded cleanly with measured VRAM kept distinct from disk/checkpoint estimates.
- Optional 1-mixed-LoRA vs. 4-separate-LoRAs ablation is either completed fairly under explicit approval or explicitly labeled as future work (never implied as measured).
- No trained adapter (`adapters/fncall/`–`translate/`) or frozen test split (`configs/splits/`) was modified, and no raw weights/runs were committed to Git.

## Progress Update & Stop Condition

At M12 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M12 (Full Evaluation & Research Ablations) complete (awaiting approval to proceed to M13 — Final Demo & Documentation).
- **Completed:** `Qwen/Qwen3.5-2B` comparator runs, direct vs. pivot `HI↔TE` benchmark, system memory/latency/reliability measurements, optional mixed-LoRA ablation (if approved, else noted as future work), and `docs/research/RESULTS.md`.
- **Approved decisions:** Comparator download approvals (with pinned revisions), optional ablation decision (run vs. deferred), and statistical/human-evaluation scope actually completed.
- **Commands/actions run & metrics:** Exact evaluation commands, run IDs, `runs/m12_*` paths, headline `RQ1`–`RQ5` tables summary, and changed files (`docs/research/RESULTS.md`, `scripts/evaluate.py`).
- **Known issues:** Honest summary of weaknesses, regressions vs. `Qwen3.5-2B`, pivot latency/error trade-offs, and limitations to highlight in M13 documentation.

**STOP after presenting the verified `docs/research/RESULTS.md` summary and updating `docs/PROGRESS.md`. Wait for explicit user approval before starting M13 (Final Demo & Documentation).**
