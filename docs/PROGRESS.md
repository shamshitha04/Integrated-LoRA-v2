# Progress

- **Current Phase:** **M0–M13 Complete (Awaiting Final User Sign-Off)** on branch `feat/v2-overnight-prep`. All 4 v2 LoRA adapters (`fncall`, `rewrite` v2.2 GRPO, `translate` v2.2 GRPO, `summarize` v2.1 SFT), the zero-VRAM v2 CPU multilingual router (`adapters/router/classifier.joblib`), native Qwen3.5 `<tool_call>` orchestrator/API serving, RTX 5060 E2E + live SSE + `0.8B`/`2B` system benchmarks, paired bootstrap CIs, and M13 deliverables (`ARCHITECTURE.md`, `docs/research/PAPER_OUTLINE.md`, `README.md`, `requirements.txt`) are complete and verified.
- **Deferred / Future Work (Explicitly Unrun):** Optional 1-mixed-task LoRA vs. 4-separate-LoRAs ablation and optional `vLLM --enable-lora` Blackwell `sm_120` serving benchmark.
- **Locked Architecture & Environment Verified:**
  - **Base Model:** `Qwen/Qwen3.5-0.8B` @ `2fc06364715b967f1860aea9cf38778875588b17` (`AutoModelForCausalLM` → `Qwen3_5ForCausalLM`, `torch.bfloat16`, `1,530.0 MB` base VRAM, `1,712.7 MB` with 4 adapters loaded simultaneously, `enable_thinking=False`).
  - **Same-Family Eval Comparator:** `Qwen/Qwen3.5-2B` @ `15852e8c16360a2fea060d615a32b45270f8a8fc` (`AutoModelForCausalLM`, `torch.bfloat16`, `enable_thinking=False`).
  - **Shared LoRA Policy:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 12 language-path linear suffixes (`10,822,656` trainable params, `1.418%`), flat `bf16` export (`20.691 MB`, `372` tensors, all keys prefixed `base_model.model.model.layers.`).
  - **Lockfiles:** `environment/train.lock.txt` (Colab L4/A100: `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`, `liger-kernel`, `flash-linear-attention`) and `environment/serve.lock.txt` (local RTX 5060 8 GB `sm_120`, `torch==2.11.0+cu128`, `triton==3.6.0` pinned).
  - **Colab Runtime Cleanup:** All Colab training runtimes deleted after checkpoint download and local verification.

---

## Completed v2 Adapter Summary (4 / 4 Promoted)

| # | Adapter | Promoted Checkpoint / Version | Training Stack & Hardware | Export & Parity Verification | Serving / Orchestrator Updates |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **`adapters/fncall`** | `v2` SFT (best @ epoch `2.00`, `load_best_model_at_end`) | Colab **NVIDIA L4 (22 GB)**, `max_seq_len=2048`, packed `bf16` SFT (`TRL 1.20.0`, Liger + FLA, `mbs=4`, `ga=4`, `lr=2e-4`, peak `18.44 GB` alloc) | `20.691 MB`, `372` `bf16` tensors; native Qwen3.5 `<tool_call>` template verified | Native Qwen3.5 tool-call rendering + `ask_user` / local-tool schema enforcement |
| **2** | **`adapters/rewrite`** | **`v2.2` GRPO `checkpoint-120`** on top of `v2.1` SFT `checkpoint-600` (`adapters/rewrite_v21`) | Colab A100 40 GB: `v2.1` SFT (`max_seq_len=2048`, `45,921` rows) → `dr_grpo` RLVR (`scripts/train_grpo_rewrite.py`, `1,600` prompts, `beta=0.02`, `lr=5e-6`, `120` steps) | `20.691 MB`, `372` `bf16` tensors; `0/0` keys; active diff `8.625`, disabled `0.0` (`promotion_manifest.json`) | Archived `adapters/rewrite_v20` & `adapters/rewrite_v21` for provenance |
| **3** | **`adapters/translate`** | **`v2.2` GRPO `checkpoint-120`** on top of `v2.1` SFT `checkpoint-1400` (`adapters/translate_v21_sft`) | Colab A100 40 GB: `v2.1` SFT (`max_seq_len=1024`, `48,000` `BPCC-Human` rows, `2` ep) → `dr_grpo` RLVR (`scripts/train_grpo_translate.py`, `1,920` prompts, `beta=0.03`, `lr=3e-6`, `120` steps) | `20.691 MB`, `372` `bf16` tensors; `0/0` keys; active diff `16.34375`, disabled `0.0` | Astra P0/P1 serving fixes in `src/orchestrator.py` + unit tests (`tests/test_translate_v21_prep.py`, `tests/test_v2_training_eval.py`) |
| **4** | **`adapters/summarize`** | **`v2.1` SFT `checkpoint-500`** (`runs/v2_summarize/checkpoint-500`) | Colab **NVIDIA A100-SXM4 (40 GB)**, `max_seq_len=2048` (source-aware head+tail truncation), packed `bf16` SFT (`16,923` leak-free `v2.1` rows, `2` ep, `lr=1e-4`) | `20.691 MB`, `372` `bf16` tensors; `0/0` keys; active diff `9.4375`, disabled `0.0` (`scripts/export_verify_adapter.py`) | Conditional loop retry in `src/orchestrator.py` (`rp=1.08`, `prompt_ignore_length` via `RepetitionPenaltyLogitsProcessor`, retry once on 5-gram loop or token cap) |

---

## Verified v2 Frozen Test Benchmarks (vs. `0.8B` Base & `2B` Base)

See the [score audit](research/RESULTS.md#score-audit) for benchmark limitations. Generation used greedy decoding (`do_sample=False`, `enable_thinking=False`, `bf16`, `AutoModelForCausalLM`). Complete per-direction tables, checkpoint sweeps, metric signatures, and run JSON paths are recorded in [docs/research/RESULTS.md](research/RESULTS.md).

### 1. `fncall`

See [external generation results](research/FNCALL.md) for BFCL, matched When2Call variants and the local rerun. The following table preserves the earlier predictions for comparison.

| Benchmark | N | Metric | `0.8B` Base | `2B` Base | **`0.8B` `fncall` LoRA** |
| :--- | ---: | :--- | :---: | :---: | :---: |
| `when2call_mcq` | 3,652 | Log-likelihood Accuracy | `36.53%` (`1,334`) | `36.99%` (`1,351`) | **`60.46%`** (`2,208`) |
| `local_tools` | 87 | Action Accuracy | `73.56%` | `96.55%` | **`97.70%`** (`85/87`) |
| `local_tools` | 84 | Tool-Name Accuracy | `72.62%` | `96.43%` | **`97.62%`** (`82/84`) |
| `local_tools` | 81 | Correct tool + valid schema | `71.60%` | `91.36%` | **`100.00%`** (`81/81`) |
| `local_tools` | 81 | Correct tool + exact normalized arguments | `2.47%` | `4.94%` | **`79.01%`** (`64/81`) |

All three Local Tools columns use the current parser on saved predictions. The adapter asked for clarification on **1 of 3** required prompts and invented reminder dates on the other two. **73 of 81** call targets repeat training tool and argument combinations under different prompts.

### 2. `rewrite` (`runs/v22_eval_rewrite/`, `runs/v22_eval_rewrite_cochrane384/`)

| Benchmark | N | Primary Metric | `0.8B` Base | `2B` Base | `v2.0` SFT | `v2.1` SFT | **`v2.2` GRPO** |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `asset` (10 refs) | 359 | SARI *(exact copy %)* | `30.25` *(62.7%)* | `42.12` *(13.7%)* | `38.72` *(17.3%)* | `36.63` *(36.5%)* | **`45.25`** *(4.5%)* |
| `paradetox` | 800 | SARI / ROUGE-L | `37.11` / `73.86` | `45.78` / `67.35` | `65.02` / `79.92` | `65.50` / `79.36` | **`67.04` / `80.13`** |
| `jfleg` (4 refs)* | 747 | GLEU / SARI | `52.81` / `57.21` | `57.18` / `61.15` | `55.98` / `61.79` | `58.53` / `62.51` | **`58.92` / `62.82`** |
| `cochrane@384`† | 477 | ROUGE-L / SARI | `23.59` / `38.73` | `23.20` / **`40.86`** | `23.68` / `38.59` | `24.96` / `40.19` | **`25.68`** / `40.52` |

*\*JFLEG is dev-supervised (`jhu-clsp/jfleg` validation split used in `v2.1`/`v2.2`; frozen test split untouched). Official `gleu.py`: `55.93` (0.8B) / `59.21` (2B) / `60.44` (v2.1 SFT) / `60.73` (v2.2 GRPO).*  
*†Cochrane@384 known limitations: `43/477` above 25% repeated 5-grams and `61/477` with years absent from the source (`55` also absent from the reference); not cleared for clinical deployment.*

### 3. `translate` (`runs/v2_eval_translate/`, `runs/v2_eval_translate_pivot/`, `runs/v22_grpo_translate_val_sweep_full/`)

| Benchmark | N | Metric | `0.8B` Base | `2B` Base | **`v2.2` GRPO LoRA** | Script OK (LoRA) |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| `in22_gen` (100/dir) | 600 | Macro chrF++ / spBLEU | `16.51` / `4.85` | `29.44` / `11.91` | **`33.16` / `12.38`** | **`100.0%`** |
| `in22_conv` (100/dir) | 600 | Macro chrF++ / spBLEU | `17.48` / `6.00` | `28.99` / `12.60` | **`34.51` / `14.58`** | **`99.83%`** |
| `flores_plus` (100/dir) | 600 | Macro chrF++ / spBLEU | `19.14` / `7.31` | `31.54` / `15.32` | **`38.61` / `18.04`** | **`100.0%`** |
| `val_v21` full (300/dir) | 1,800 | Macro chrF++ / spBLEU | `19.24` / `7.57` | — | **`43.01` / `22.76`** *(SFT `42.26`)* | **`100.0%`** *(98.08% digits, 0% copy)* |

- **Direct `HI↔TE` vs. 2-Hop EN-Pivot (`n = 200` each):** Direct beats 2-hop EN-pivot across all 3 suites by **`+3.33` to `+4.19` macro chrF++** (`IN22-Gen`: `28.72` vs. `24.55`; `IN22-Conv`: `28.92` vs. `24.73`; `FLORES+`: `31.92` vs. `28.59`).

### 4. `summarize` (`runs/v2_eval_summarize*/`, `runs/v2_summarize_test_*/`, `runs/v2_summarize_val_sweep/`)

| Benchmark | N | Metric | `0.8B` Base | `2B` Base | LoRA Greedy | **LoRA Offline (`rp=1.08` Retry)** |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| `val_v21` (macro) | 320 | ROUGE-1 / ROUGE-2 / ROUGE-L | `32.81` / `10.84` / `21.10` | `32.88` / `10.53` / `21.04` | **`48.12` / `29.42` / `41.29`** *(22% macro dup5)* | — |
| `test_dialogsum` | 1,500 | ROUGE-1 / ROUGE-2 / ROUGE-L | `28.82` / `8.85` / `21.26` | `27.95` / `8.54` / `20.88` | **`46.36` / `19.60` / `37.86`** | `46.30` / `19.56` / `37.83` *(0.0% dup5)* |
| `test_meetingbank` | 200 | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | `28.83` / `13.45` / `20.60` *(4.5%)* | `29.55` / `13.38` / `20.90` *(1.5%)* | `66.97` / `57.41` / `64.40` *(5.0%)* | **`68.34` / `58.48` / `65.67`** *(1.0%)* |
| `test_ami_v21` | 20 | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | `37.93` / `8.39` / `19.88` *(5.0%)* | `37.87` / `8.80` / `19.38` *(0.0%)* | `31.82` / `8.53` / `21.65` *(65.0% dup5, 40% cap)* | **`39.63` / `11.35` / `23.32`** *(15.0%)* |

- **Known `summarize` limitations:** Leak-free AMI train has only 196 rows (98 meetings × 2 variants) with residual looping on long meetings; source-aware head+tail truncation (`max_input_tokens=1728`) can drop middle content on very long transcripts.

---

## Final v2 Datasets & Split Manifests (`configs/splits/`)

| Task | Active Split Manifest(s) | Train | Val | Frozen Test / Benchmarks | Key Verification |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `fncall` | `fncall_v2_splits.json` | 21,942 | 1,499 | `test_when2call_mcq` (3,652), `test_local_tools` (87) | Native Qwen3.5 `<tool_call>`, Glaive <=15% (`9.66%`), `0` overlap |
| `rewrite` | `rewrite_v21_splits.json`, `rewrite_grpo_v22_manifest.json` | 45,921 SFT + 1,600 GRPO | 4,898 | `asset` (359), `paradetox` (800), `jfleg` (747), `cochrane` (477) | 8-gram decontaminated (`0` overlap); JFLEG dev-supervised disclosed |
| `translate` | `translate_v21_splits.json`, `translate_grpo_v22_manifest.json` | 48,000 SFT + 1,920 GRPO | 1,800 | `in22_gen` (6,144), `in22_conv` (9,018), `flores_plus` (6,072) | 100% `BPCC-Human` (`75% bpcc-seed-latest / 25% ilci`); symmetric `query:` E5 + recip top-1 + both-leg `HI↔TE`; `0` exact/8-gram benchmark overlap |
| `summarize` | `summarize_v21_splits.json` | 16,923 | 1,355 | `test_dialogsum` (1,500), `test_meetingbank` (859), `test_ami_v21` (20) | Leak-free AMI 5-gram clustering (`0.0` train/test overlap); 8-gram & exact-ref decontamination |

---

## M8 CPU Router & M12/M13 Final Verification (2026-12-25)

- **v2 CPU Router (`adapters/router/classifier.joblib`, `configs/router.yaml`, `runs/router/metrics.json` `run_id: router_eval_20261225T094231Z`):**
  - Selected `ovr_logreg_a005` strictly on template-group-disjoint validation (`val_n=721`, `val_macro_f1=0.9476`, `val_plan_exact_match=89.46%`); thresholds `fncall: 0.50`, `summarize: 0.35`, `rewrite: 0.55`, `translate: 0.55`, `general_chat: 0.50`.
  - Frozen held-out test (`n = 490`, human-reviewed): **`0` bytes GPU VRAM**, `+374.57 MB` CPU RSS, **`20.70 ms` p50** (`90.74 ms` mean), **Macro-F1 `0.8389`**, **Plan Exact-Match `71.02%`** (`english` `0.8337` F1, `hinglish` `0.8146`, `telugu_script` `0.8640`, `devanagari_hindi` `0.8752`, `general_chat` fallback recall `97.09%`).
- **Native Qwen3.5 `<tool_call>` Serving Update (`src/model.py`, `src/tools.py`, `src/orchestrator.py`):** Added `tools=` chat-template forwarding and strict `parse_native_qwen_tool_call()` validation (`ask_user` → `clarify`, plain text → `no_tool` base fallback, allowlisted calls → Pydantic v2) while retaining backward-compatible JSON-envelope validation.
- **RTX 5060 E2E, Live SSE & Controlled M12 Benchmarks (`runs/m9_e2e/e2e_report.json`, `runs/m10_sse/live_sse_smoke.json`, `runs/m12_system/system_benchmark.json`, `runs/m12_system/paired_bootstrap_cis.json`):**
  - `RUN_GPU_E2E=1 pytest -v tests/test_orchestrator.py -k gpu_e2e` → **12/12 scenarios passed** (`1,766.29 MB` max allocated / `1,894.00 MB` max reserved VRAM, `0` retries, **`Unauthorized executions = 0`**).
  - `RUN_LIVE_SSE_SMOKE=1 pytest -v tests/test_api.py` → **6/6 passed** (`7.31 s` server startup, `1,765.88 MB` peak allocated VRAM, genuine incremental SSE verified).
  - Controlled `bs=1` benchmark (`run_id: m12_system_20261225T094509Z`): `0.8B` base `1,459.10 MB` alloc → `0.8B + 4 LoRAs` `1,633.24 MB` alloc (`+174.14 MB`, `8.19 ms` p50 swap, `35.1–41.7 tok/s` LoRA / `60.4 tok/s` base) vs. untuned `Qwen3.5-2B` `3,597.44 MB` alloc / `3,620.84 MB` peak (`2.19×` VRAM).
  - Paired bootstrap 95% CIs (`1,000` resamples, seed `42`, source/pair clustered) exclude zero across all tested `RQ2` (`0.8B` LoRA vs. `0.8B` & `2B`) and `RQ3` (direct vs. pivot `HI↔TE`) benchmarks.
- **M13 Deliverables Created/Updated:** `ARCHITECTURE.md`, `docs/research/PAPER_OUTLINE.md`, `docs/research/RESULTS.md`, `README.md` (with Live Demo Script & Known Limitations), `requirements.txt`, `docs/DATASETS.md`, `AGENTS.md`, and `docs/PROGRESS.md`.
- **Full Verified Test Suite:** Backend + router + safety (`29/29`, `Unauthorized executions = 0`) + v2 prep/eval suites + frontend (`tsc --noEmit`, `vite build`, `vitest` `5/5`). Legacy v1 `test_rewrite_prep.py` / `test_translate_prep.py` remain archived against removed v1 `data/train/` paths.
