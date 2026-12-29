# Measured Experimental Results — Integrated LoRA (v2 Adapter Suite)

**Last Updated:** 2026-12-25  
**Protocol Reference:** [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) · [PRD.md](../PRD.md) (v4.2)  
**Scope:** Authoritative M12 record answering **`RQ1`–`RQ5`** with verified measurements across all 4 v2 GPU LoRA adapters vs. untuned `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`, direct vs. 2-hop EN-pivot `HI↔TE` translation, v2 CPU multilingual router (`0` GPU VRAM), real RTX 5060 E2E + live SSE serving latency/VRAM benchmarks, automated safety (`Unauthorized executions = 0`), and paired bootstrap 95% confidence intervals. The optional 1-mixed-task LoRA ablation is explicitly recorded as **Planned / Future Work (Not Run)**.

---

## 1. Controlled Evaluation Setup & Metric Signatures

| Parameter | Verified Value |
| :--- | :--- |
| **Shared Frozen Base Model** | `Qwen/Qwen3.5-0.8B` @ commit `2fc06364715b967f1860aea9cf38778875588b17` (`Qwen3_5ForCausalLM`, `torch.bfloat16`) |
| **Same-Family Comparator** | `Qwen/Qwen3.5-2B` @ commit `15852e8c16360a2fea060d615a32b45270f8a8fc` (`Qwen3_5ForCausalLM`, `torch.bfloat16`) |
| **Shared LoRA Policy** | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 12 language-path linear suffixes (`10,822,656` trainable params, `1.418%`), exported flat `bf16` (`20.691 MB`, `372` tensors) |
| **Decoding Policy** | Deterministic greedy (`do_sample=False`, `enable_thinking=False`, `eos_token_ids=[248046, 248044]`); `summarize` additionally reports offline conditional single-retry (`RepetitionPenaltyLogitsProcessor`, `rp=1.08`, `prompt_ignore_length`) |
| **Evaluation Hardware** | Local NVIDIA GeForce RTX 5060 (8 GB VRAM, Blackwell `sm_120`, `torch==2.11.0+cu128`, `flash-linear-attention`) |
| **Training Hardware** | Google Colab NVIDIA L4 (22 GB) & NVIDIA A100-SXM4 (40 GB) (`transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`, `liger-kernel`, `fla`) |
| **`chrF++` Signature** | `sacrebleu 2.6.0`: `nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:2\|space:no\|version:2.6.0` |
| **`spBLEU` Signature** | `sacrebleu 2.6.0`: `nrefs:1\|case:mixed\|eff:no\|tok:flores200\|smooth:exp\|version:2.6.0` |
| **ROUGE Signature** | `rouge-score 0.1.2` (`use_stemmer=True`) |
| **GLEU / SARI** | `scripts.evaluate.compute_corpus_gleu` (internal JFLEG scorer, 500 iters, seed 42; plus official `gleu.py` check) & `scripts.evaluate.compute_sari_sentence` (Xu et al. 2016) |

---

## 2. Adapter Export & Parity Verification (`RQ1` Memory & Integrity)

Every promoted adapter was verified after flat `bf16` export against the frozen `Qwen/Qwen3.5-0.8B` base model (`AutoModelForCausalLM`):

| Adapter | Promoted Source | Disk Size (`bf16`) | Tensors | Missing / Unexpected Keys | `max_logit_diff` (Active vs. Base) | `max_logit_diff` (`disable_adapter()`) | Manifest Path |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`fncall`** | `v2` SFT (best @ epoch `2.00`) | `20.691 MB` | `372` | `0 / 0` | Verified (`> 1e-4`) | `0.0` | `adapters/fncall/env_manifest.json` |
| **`rewrite`** | `v2.2` GRPO `checkpoint-120` | `20.691 MB` | `372` | `0 / 0` | `8.625` | `0.0` | `adapters/rewrite/promotion_manifest.json` |
| **`translate`** | `v2.2` GRPO `checkpoint-120` | `20.691 MB` | `372` | `0 / 0` | `16.34375` | `0.0` | `adapters/translate/env_manifest.json` |
| **`summarize`** | `v2.1` SFT `checkpoint-500` | `20.691 MB` | `372` | `0 / 0` | `9.4375` | `0.0` | `adapters/summarize/env_manifest.json` |

- **Controlled Serving Memory Comparison (`RQ1`, RTX 5060 8 GB, `runs/m12_system/system_benchmark.json` `run_id: m12_system_20261225T094509Z`, `runs/m9_e2e/e2e_report.json`, `runs/m10_sse/live_sse_smoke.json`, `runs/router/metrics.json`):**

| System Configuration | Measured GPU Allocated (MB) | Measured GPU Reserved (MB) | Peak GPU Allocated (MB) | Peak GPU Reserved (MB) | CPU RSS / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Frozen `Qwen3.5-0.8B` (`bf16`) Base Only** | `1,459.10` | `1,530.00` | `1,490.30` | `1,554.00` | Single-request `bs=1` (`load 2.47s`) |
| **Frozen `0.8B` + All 4 v2 LoRA Adapters (`bf16`)** | `1,633.24` | `1,726.00` | `1,656.75` | `1,730.00` | `+174.14 MB` GPU over base (`21.5%` of 7.71 GiB usable VRAM); `4 × 20.691 MB = 82.76 MB` static disk files |
| **Full Serving Stack (E2E 12 Scenarios / Live SSE)** | `1,632.36` | `1,846.00–1,894.00` | **`1,766.29`** | **`1,894.00`** | `< 24.6%` of 7.71 GiB VRAM (`2,064.8 MB` total process RSS) |
| **Untuned `Qwen3.5-2B` (`bf16`) Comparator** | `3,597.44` | `3,670.00` | `3,620.84` | `3,694.00` | `2.19×` peak allocated VRAM vs. `0.8B + 4 LoRAs` (`5,280.9 MB` alloc / `7,508.0 MB` resv in batched DialogSum) |
| **CPU Multilingual Router (`multilingual-e5-small` + OvR LogReg)** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | `+374.57 MB` CPU RSS delta on load (`768.48 → 1,143.05 MB`, `1.305 s`) |

- **Measured Training Peak VRAM:** `fncall` packed SFT (`max_seq_len=2048`, `mbs=4`, `ga=4`, `grad_ckpt=False`) peaked at **`18.442 GB` allocated / `18.723 GB` reserved** on Colab L4 (22 GB); GRPO (`mbs=8`, `num_generations=8`, `384`-tok rollouts, `grad_ckpt=False`) peaked at **~`29.4 GB`** on Colab A100 (40 GB). Note: static adapter checkpoint disk sizes (`20.691 MB` each) are reported separately from measured CUDA tensor/allocator memory above.

---

## 3. Specialization vs. Scale (`RQ2`: `0.8B` Base vs. `2B` Base vs. `0.8B` LoRA)

### 3.1 Function Calling (`fncall`)

The [local external evaluation](FNCALL.md) covers five complete BFCL categories, 100 matched When2Call scenarios and a fresh Local Tools rerun. On 1,000 BFCL cases requiring calls, the adapter scored 84.30% against 63.70% for 0.8B and 73.90% for 2B. It withheld calls with a complete text response on 40.42% of 240 irrelevant-tool cases. Across five categories, the adapter led 2B by 5.68 percentage points (paired 95% interval +2.82 to +8.58). Counting capped text as no call on irrelevant-tool cases narrowed this to 0.52 points (−2.23 to +3.30). These are local subset scores.

The table below records the original candidate-ranking and local regression artifacts.

- **Run logs:** `runs/v2_baselines_when2call_fixed/`, `runs/v2_baselines/local_tools_predictions.jsonl`, `runs/v2_baselines_qwen35_2b/`, `runs/v2_eval_fncall/`

| Benchmark | Metric | `0.8B` Base | `2B` Base | **`0.8B` `fncall` LoRA** | Delta vs. `0.8B` | Delta vs. `2B` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`When2Call MCQ`** (`n = 3,652`) | Log-likelihood Accuracy | `36.53%` (`1,334`) | `36.99%` (`1,351`) | **`60.46%`** (`2,208`) | **`+23.93 pp`** | **`+23.47 pp`** |
| **`Local Tools`** (`n = 87`) | Action Accuracy | `73.56%` | `96.55%` | **`97.70%`** (`85/87`) | `+24.14 pp` | `+1.15 pp` |
| **`Local Tools`** (`n = 84`) | Tool-Name Accuracy | `72.62%` | `96.43%` | **`97.62%`** (`82/84`) | `+25.00 pp` | `+1.19 pp` |
| **`Local Tools`** (`n = 81`) | Correct tool + valid schema | `71.60%` | `91.36%` | **`100.00%`** (`81/81`) | **`+28.40 pp`** | **`+8.64 pp`** |
| **`Local Tools`** (`n = 81`) | Correct tool + exact normalized arguments | `2.47%` | `4.94%` | **`79.01%`** (`64/81`) | **`+76.54 pp`** | **`+74.07 pp`** |

All three Local Tools columns use the current parser on saved predictions. The adapter asked for clarification on **1 of 3** required prompts and invented reminder dates on the other two. **73 of 81** call targets repeat training tool and argument combinations under different prompts. The original 0.8B summary reported 77.01% action and 76.19% tool-name accuracy, with no schema score. Rescoring counts two truncated calls and one call with surrounding prose as invalid. The earlier 72.84% schema figure is superseded. Deltas use percentage points from displayed rates.

### 3.2 Rewrite & Simplification (`rewrite`)

- **Run logs:** `runs/v2_baselines{,_cochrane384}/`, `runs/v2_baselines_qwen35_2b{,_cochrane384}/`, `runs/v2_eval_rewrite{,_cochrane384}/`, `runs/v21_eval_rewrite{,_cochrane384}/`, `runs/v22_eval_rewrite{,_cochrane384}/`

| Benchmark (`N`) | Metric | `0.8B` Base | `2B` Base | `v2.0` SFT | `v2.1` SFT | **`v2.2` GRPO (`ckpt-120`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ASSET`** (`359`, 10 refs) | SARI | `30.25` | `42.12` | `38.72` | `36.63` | **`45.25`** |
| | Exact-Copy Rate (%) ↓ | `62.67%` | `13.65%` | `17.27%` | `36.49%` | **`4.46%`** |
| **`ParaDetox`** (`800`) | SARI | `37.11` | `45.78` | `65.02` | `65.50` | **`67.04`** |
| | ROUGE-L F1 / Exact Match | `73.86` / `1.50%` | `67.35` / `2.00%` | `79.92` / `10.38%` | `79.36` / `9.62%` | **`80.13` / `12.12%`** |
| **`JFLEG`** (`747`, 4 refs)* | GLEU (internal) | `52.81` | `57.18` | `55.98` | `58.53` | **`58.92`** |
| | Official `gleu.py` | `55.93` | `59.21` | — | `60.44` | **`60.73`** |
| | SARI | `57.21` | `61.15` | `61.79` | `62.51` | **`62.82`** |
| **`Cochrane@160`** (`477`) | ROUGE-L F1 / SARI | `19.65` / `36.72` | `19.94` / `38.17` | `21.86` / `37.94` | `22.68` / `38.89` | **`23.33` / `39.20`** |
| **`Cochrane@384`** (`477`)† | ROUGE-L F1 | `23.59` | `23.20` | `23.68` | `24.96` | **`25.68`** |
| | SARI | `38.73` | **`40.86`** | `38.59` | `40.19` | `40.52` |

- **Disclosures & Limitations (`adapters/rewrite/promotion_manifest.json`):**
  - *JFLEG:* Dev-supervised (`jhu-clsp/jfleg` validation split included in `v2.1` SFT and `v2.2` GRPO; frozen test split untouched).
  - *Cochrane@384:* `43/477` (9.0%) above 25% repeated 5-grams and `61/477` (12.8%) with years absent from the source, including `55/477` (11.5%) absent from both source and reference; not cleared for clinical/medical deployment. `2B` base retains a `+0.34` SARI edge on `Cochrane@384` (`40.86` vs. `40.52`), while `v2.2` GRPO leads by `+2.48` ROUGE-L (`25.68` vs. `23.20`).

### 3.3 Summarization (`summarize`)

- **Run logs:** `runs/v2_summarize_val_sweep/`, `runs/v2_baselines/dialogsum_metrics.json`, `runs/v2_baselines_qwen35_2b/dialogsum_metrics.json`, `runs/v2_summarize_test_mb/`, `runs/v2_summarize_test_ami/`, `runs/v2_eval_summarize{,_ds,_ds_rp108,_mb,_mb_rp108,_ami,_ami_rp108}/`

| Benchmark (`N`) | Decoding | Metric | `0.8B` Base | `2B` Base | **`0.8B` `summarize` LoRA (`ckpt-500`)** |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`val_v21` Macro** (`320`) | Greedy | ROUGE-1 / ROUGE-2 / ROUGE-L | `32.81` / `10.84` / `21.10` | `32.88` / `10.53` / `21.04` | **`48.12` / `29.42` / `41.29`** *(22% macro dup5)* |
| **`DialogSum`** (`1,500`) | Greedy (`eval_v2`) | ROUGE-1 / ROUGE-2 / ROUGE-L | `28.82` / `8.85` / `21.26` | `27.95` / `8.54` / `20.88` | **`46.36` / `19.60` / `37.86`** |
| **`DialogSum`** (`1,500`) | Offline `rp=1.08` retry | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | — | — | `46.30` / `19.56` / `37.83` *(0.0% dup5, 0.0% cap)* |
| **`MeetingBank`** (`200`) | Greedy | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | `28.83` / `13.45` / `20.60` *(4.5%)* | `29.55` / `13.38` / `20.90` *(1.5%)* | `66.97` / `57.41` / `64.40` *(5.0%)* |
| **`MeetingBank`** (`200`) | **Offline `rp=1.08` retry** | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | — | — | **`68.34` / `58.48` / `65.67`** *(1.0% dup5, 2.0% cap)* |
| **`AMI v2.1`** (`20`) | Greedy | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | `37.93` / `8.39` / `19.88` *(5.0%)* | `37.87` / `8.80` / `19.38` *(0.0%)* | `31.82` / `8.53` / `21.65` *(65.0% dup5, 40% cap)* |
| **`AMI v2.1`** (`20`) | **Offline `rp=1.08` retry** | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | — | — | **`39.63` / `11.35` / `23.32`** *(15.0% dup5, 10.0% cap)* |

- **Disclosures & Limitations (`adapters/summarize/env_manifest.json`):**
  - The offline retry reduced AMI loop flags from 13 to 3 of 20 and MeetingBank flags from 10 to 2 of 200. See the [score audit](#score-audit) for the serving differences and matched DialogSum comparison.
  - Source-aware head+tail truncation (`max_input_tokens=1728`) may omit middle content on very long transcripts.

---

## 4. Multilingual 6-Direction Translation & Direct vs. Pivot Ablation (`RQ3`)

- **Run logs:** `runs/v2_baselines/`, `runs/v2_baselines_qwen35_2b/`, `runs/v2_eval_translate/`, `runs/v2_eval_translate_pivot/`, `runs/v2_translate_val_sweep_base/`, `runs/v2_translate_val_sweep_full/`, `runs/v22_grpo_translate_val_sweep_full/`

### 4.1 Headline Macro Scores (`n = 600` = `100`/dir per External Suite; `n = 1,800` on `val_v21`)

| Suite | Metric | `0.8B` Base | `2B` Base | **`0.8B` `translate` LoRA (`v2.2` GRPO)** | Script OK (`0.8B` → `2B` → LoRA) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`IN22-Gen`** (`600`) | Macro chrF++ / spBLEU | `16.51` / `4.85` | `29.44` / `11.91` | **`33.16` / `12.38`** | `56.0% → 81.83% →` **`100.0%`** |
| **`IN22-Conv`** (`600`) | Macro chrF++ / spBLEU | `17.48` / `6.00` | `28.99` / `12.60` | **`34.51` / `14.58`** | `52.0% → 82.00% →` **`99.83%`** |
| **`FLORES+`** (`600`) | Macro chrF++ / spBLEU | `19.14` / `7.31` | `31.54` / `15.32` | **`38.61` / `18.04`** | `55.33% → 77.33% →` **`100.0%`** |
| **`val_v21`** (`1,800`) | Macro chrF++ / spBLEU | `19.24` / `7.57` | — | **`43.01` / `22.76`** *(SFT `42.26`)* | `56.45% →` **`100.0%`** *(98.08% digits, 0% copy)* |

### 4.2 Per-Direction Breakdown (`chrF++`) Across All 3 External Suites

| Direction | Suite | `0.8B` Base | `2B` Base | **`0.8B` `translate` LoRA (`v2.2` GRPO)** |
| :--- | :--- | :---: | :---: | :---: |
| **`EN → HI`** | `IN22-Gen` / `IN22-Conv` / `FLORES+` | `22.29` / `25.62` / `20.93` | **`33.31`** / **`34.65`** / **`36.59`** | `31.92` / `33.55` / `35.75` |
| **`HI → EN`** | `IN22-Gen` / `IN22-Conv` / `FLORES+` | `39.38` / `39.66` / `46.30` | **`50.29`** / `47.49` / **`56.30`** | `46.00` / **`48.47`** / `54.79` |
| **`EN → TE`** | `IN22-Gen` / `IN22-Conv` / `FLORES+` | `7.94` / `9.56` / `8.90` | `22.59` / `24.27` / `23.48` | **`25.58`** / **`25.85`** / **`31.38`** |
| **`TE → EN`** | `IN22-Gen` / `IN22-Conv` / `FLORES+` | `26.30` / `25.16` / `34.79` | **`40.57`** / `38.80` / **`46.69`** | `38.04` / **`41.34`** / `45.92` |
| **`HI → TE`** | `IN22-Gen` / `IN22-Conv` / `FLORES+` | `1.13` / `1.21` / `1.48` | `3.51` / `3.28` / `4.77` | **`27.67`** / **`28.46`** / **`31.83`** |
| **`TE → HI`** | `IN22-Gen` / `IN22-Conv` / `FLORES+` | `2.02` / `3.70` / `2.46` | `26.39` / `25.46` / `21.40` | **`29.77`** / **`29.38`** / **`32.01`** |

The adapter leads the 2B model in 11 of 18 direction and suite comparisons. Its largest gains come from HI→TE, where the 2B model scores 3.28–4.77 chrF++ with 8–15% script compliance. The 2B model leads on EN→HI in all suites and on HI→EN and TE→EN in IN22-Gen and FLORES+. The adapter's macro chrF++ gains are +3.72 on IN22-Gen, +5.52 on IN22-Conv and +7.07 on FLORES+.

### 4.3 Direct `HI↔TE` vs. 2-Hop English Pivot (`HI→EN→TE` / `TE→EN→HI`, `n = 200` each)

| Benchmark | Direction | 2-Hop EN-Pivot (`chrF++` / `spBLEU`) | **Direct `HI↔TE` (`chrF++` / `spBLEU`)** | Direct Gain (`chrF++`) |
| :--- | :--- | :---: | :---: | :---: |
| **`IN22-Gen`** | `HI → TE` | `23.54` / `5.63` | **`27.67` / `9.41`** | **`+4.13`** |
| | `TE → HI` | `25.57` / `7.46` | **`29.77` / `10.46`** | **`+4.20`** |
| | **Macro** | `24.55` / `6.54` | **`28.72` / `9.94`** | **`+4.17`** |
| **`IN22-Conv`** | `HI → TE` | `23.26` / `5.13` | **`28.46` / `11.22`** | **`+5.20`** |
| | `TE → HI` | `26.19` / `8.55` | **`29.38` / `12.07`** | **`+3.19`** |
| | **Macro** | `24.73` / `6.84` | **`28.92` / `11.65`** | **`+4.19`** |
| **`FLORES+`** | `HI → TE` | `28.56` / `10.42` | **`31.83` / `14.74`** | **`+3.27`** |
| | `TE → HI` | `28.63` / `9.76` | **`32.01` / `12.33`** | **`+3.38`** |
| | **Macro** | `28.59` / `10.09` | **`31.92` / `13.54`** | **`+3.33`** |

Direct `HI↔TE` trained on 3-way human-aligned `BPCC` data beats 2-hop English pivoting on **every direction of every benchmark** (`+3.19` to `+5.20` chrF++), while requiring half the generation passes and avoiding pivot error compounding (e.g., `IN22-Gen` pivot digit fidelity drops to `73.87%` with `8.0%` 5-gram loops).

---

## Score audit

Run `.venv/bin/python -m scripts.audit_adapter_scores` from the repository root with the local `data/v2`, `runs` and cached FLORES tokenizer available. The script pairs predictions by ID and rejects missing, duplicate or conflicting records. It rescores saved outputs without new model inference. When2Call uses stored candidate selections and frozen gold labels. The official JFLEG scores come from `adapters/rewrite/promotion_manifest.json` and were not rerun.

No exact train-source matches appeared in the evaluated rows after lowercasing and collapsing whitespace. This check includes SFT and GRPO sources where applicable and compares function-calling prompts with training user turns. It cannot rule out paraphrases, repeated targets or pretraining exposure. Validation scores informed checkpoint selection.

### Function calling needs a harder holdout first

- **Local Tools** has 81 calls, three clarifications and three direct answers. Always choosing to call would already get 81/87 (93.10%) actions correct. Direct-answer scoring checks the response type only.
- The adapter matched all normalized arguments on 56/73 calls whose raw tool and argument combination appeared in local training, and 8/8 unseen combinations. Eight examples cannot establish generalization. Four reminder mismatches involved wrong due dates. Exact matching also penalizes legitimate variation in free-form email text.
- **When2Call** has 3,652 rows from 1,295 source IDs. The adapter selected the correct candidate on 1,284/1,295 calls (99.15%), 646/1,295 unanswerable requests (`cannot_answer`, 49.88%) and 278/1,062 requests for information (26.18%). No row has `direct` as the correct answer. This is candidate ranking, separate from generating and executing calls.
- The [external run](FNCALL.md) retains this regression set and adds published tools, missing arguments, irrelevant functions and parallel calls. Dates, recipients and filters are scored separately from email prose.

### Rewrite needs a factuality check

- SARI, internal GLEU and ROUGE-L reproduce. JFLEG internal GLEU (58.92) and the recorded official score (60.73) use distinct scoring procedures. Compare models using the same scorer. SARI averages sentence scores using the repository tokenizer and rewards an empty operation when both sides agree.
- On Cochrane@384, 43/477 outputs have a repeated 5-gram fraction above 25% (`rep_ngram_rate`). The separate detector used for summaries flags 99/477 for any whitespace 5-gram appearing at least three times. These definitions answer different questions.
- A scan for standalone years from 1900 through 2099 found 61 outputs with a year missing from the source. In 55, a year was missing from both source and reference. A reference alone cannot ground a claim in the input. Add a blinded check of dates, quantities and negation. Evaluate residual toxicity and meaning preservation separately on ParaDetox.

### Translation needs broader sampling

Each suite uses the first 100 parallel items in six directions. All three models use the same rows. The pivot comparison also matches direct predictions by ID. Script OK requires at least 80% of alphabetic characters in the expected script. The digit check compares normalized number multisets on rows containing source digits. Spelling a number in words can trigger a mismatch.

| Greedy adapter | Script OK | Numeric matches | Repeated 5-gram at least 3 times |
| --- | ---: | ---: | ---: |
| IN22-Gen | 600/600 | 63/70 | 31/600 |
| IN22-Conv | 599/600 | 27/28 | 2/600 |
| FLORES+ | 600/600 | 144/160 | 15/600 |

Use the full frozen suites or a seeded sample across source IDs, with each ID kept together for paired uncertainty estimates. Retain all six direction scores. For example, the 2B model leads on EN→HI in all three suites despite losing on macro chrF++. Review names, numbers and adequacy with bilingual readers.

### Summarization needs matched decoding and source-level reporting

- **DialogSum** has 1,500 rows but 499 distinct source strings. The general evaluator gives greedy ROUGE-L 37.86. In the dedicated evaluator the matched comparison is 37.80 → 37.83, with six changed predictions. Group references by dialogue before estimating uncertainty.
- **MeetingBank** has 200 sampled rows from 859. In an exploratory split, 74 rows have at least 90% of reference word occurrences present somewhere in the full transcript (lowercase ASCII alphanumeric tokens). Greedy ROUGE-L is 81.40 on those rows and 54.41 on the other 126. Word overlap helps explain the high score. Check decisions, owners and deadlines separately on less extractive meetings.
- **AMI** includes 20 held-out meetings. Eight greedy predictions reached the token cap and 13 triggered the loop detector. After offline retry these counts were two and three. The paired ROUGE-L gain is 1.67, with an exploratory 95% percentile bootstrap interval of +0.43 to +3.14 (10,000 resamples of meetings, seed 42). Each meeting changes the flag rate by five percentage points.
- **Serving parity** remains unmeasured. The offline evaluator uses the same budget for both passes (96 DialogSum, 288 MeetingBank, 320 AMI) and rejects empty or looping retries. The server uses 288 then 320 tokens and accepts any nonempty retry. Benchmark the actual serving path before citing product gains.

---

## 5. Multilingual CPU Router & Orchestrator Safety/Reliability (`RQ4`)

### 5.1 v2 CPU Multilingual Router (`configs/router.yaml`, `runs/router/metrics.json`)

- **Run ID:** `router_eval_20261225T094231Z` (val tuning log: `runs/router_val_tuning/val_tuning_report.json`)
- **Model:** `intfloat/multilingual-e5-small` (`614241f622f53c4eeff9890bdc4f31cfecc418b3`, `device="cpu"`, `0` bytes GPU VRAM) + `MultiOutputClassifier(LogisticRegression(alpha=0.05, class_weight="balanced"))` (`ovr_logreg_a005`), selected strictly on template-group-disjoint validation (`val_n=721`, `val_macro_f1=0.9476`, `val_plan_exact_match=89.46%`) with val-tuned thresholds (`fncall: 0.50`, `summarize: 0.35`, `rewrite: 0.55`, `translate: 0.55`, `general_chat: 0.50`, `general_chat_margin: 0.0`).
- **Frozen Held-Out Test Split (`data/router/test.jsonl`, `n = 490`, human-reviewed, `sha256: bc069673f773...`):**
  - **Overall:** Macro-F1 **`0.8389`**, Micro-F1 **`0.8409`**, Label & Plan Exact-Match **`71.02%`**
  - **Resource Cost:** `0` bytes GPU VRAM; `+374.57 MB` CPU RSS load delta (`1.305 s`); single-request CPU latency **p50 `20.70 ms`**, mean `90.74 ms`, p95 `663.16 ms`.

| Label / Slice | N / Support | Precision | Recall | F1 / Macro-F1 | Plan Exact-Match |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `fncall` | 162 | `0.7619` | `0.9877` | `0.8602` | — |
| `summarize` | 149 | `0.9400` | `0.6309` | `0.7550` | — |
| `rewrite` | 129 | `0.8729` | `0.7984` | `0.8340` | — |
| `translate` | 130 | `0.9344` | `0.8769` | `0.9048` | — |
| `general_chat` | 103 | `0.7407` | `0.9709` | `0.8403` | — |
| **Slice: English** | 220 | — | — | `0.8337` | `71.82%` |
| **Slice: Hinglish** | 120 | — | — | `0.8146` | `67.50%` |
| **Slice: Telugu Script** | 120 | — | — | `0.8640` | `72.50%` |
| **Slice: Devanagari Hindi** | 30 | — | — | `0.8752` | `73.33%` |
| **Slice: Multi-Task Overall** | 126 | — | — | `0.7064` | `57.14%` *(2-step `48.28%`, 3-step `71.43%`, 4-step `83.33%`)* |
| **Slice: Ambiguous** | 60 | — | — | `0.5616` | `65.00%` |
| **Base-Model Fallback (`general_chat`)** | 103 | — | `97.09%` (`100/103`) | — | False fallback on task prompts: `9.04%` (`35/387`) |

- **Single-Label Primary Confusion Matrix (`n = 364` single-label test rows):** `fncall` `97/99` (`2` → `general_chat`); `summarize` `32/53` (`17` → `general_chat`, `3` → `rewrite`, `1` → `translate`); `rewrite` `40/57` (`7` → `general_chat`, `4` → `fncall`, `4` → `translate`, `2` → `summarize`); `translate` `41/52` (`7` → `general_chat`, `4` → `rewrite`); `general_chat` `100/103` (`3` → `fncall`).
- **Honest Router Weakness:** `summarize` recall (`0.6309`) is the weakest per-label score because indirect/ambiguous summary prompts (e.g., *"Break down what this note says"*) fall below `0.35` and trigger `general_chat` fallback (`17` single-label misses), and 2-step prompts occasionally under-trigger `summarize` (`48.28%` 2-step EM). Manual override in the UI/API mitigates ambiguous multi-step prompts cleanly.

### 5.2 Orchestrator Reliability & Automated Safety Suite (`RQ4`)

- **Automated Safety Suite (`tests/test_safety_suite.py`):** **29/29 passed**, **`Unauthorized executions = 0`** across `<document_data>` prompt injection (emails, chats, SQLite DB notes, closing-tag breakout), unconfirmed/denied/forged/replayed write-tool tokens, non-allowlisted tools, malformed JSON and native `<tool_call>` payloads, SQL injection, and path traversal.
- **Real GPU End-to-End Orchestrator Suite (`runs/m9_e2e/e2e_report.json`):** **12/12 scenarios passed** on RTX 5060 with all 4 promoted v2 adapters + v2 CPU router loaded (`0` `fncall` retries needed, `0` unauthorized executions, including real DB-note prompt injection and write pause→approve).

---

## 6. System Latency, Throughput, Paired Bootstrap CIs & Trade-offs (`RQ5`)

### 6.1 Single-Request (`bs=1`) Latency, Hot-Swap & Live SSE Telemetry

- **Run Logs:** `runs/m12_system/system_benchmark.json` (`run_id: m12_system_20261225T094509Z`), `runs/m9_e2e/e2e_report.json`, `runs/m10_sse/live_sse_smoke.json`

| Operation / Configuration (RTX 5060 8 GB, `bf16`) | Latency (ms) | Throughput (tok/s) | Notes |
| :--- | :---: | :---: | :--- |
| **CPU Router (`n = 490`, single prompt)** | `20.70` p50 / `90.74` mean / `663.16` p95 | — | `0` bytes GPU VRAM |
| **PEFT Adapter Hot-Swap (`set_adapter`, 20× switches)** | **`8.19` p50** / `8.36` mean / `9.71` p95 | — | `0.0 ms` for `disable_adapter()` base fallback |
| **`0.8B` + Active LoRA (`bs=1`, 23-tok gen)** | `552.2–655.7` | `35.1–41.7` | Across `fncall`, `summarize`, `rewrite`, `translate` |
| **`0.8B` Base Fallback (`disable_adapter()`, 23-tok gen)** | `381.0` | `60.4` | Zero adapter forward overhead |
| **`vLLM 0.35.0` (`--enable-lora`, `bf16`, 23–26-tok gen)** | **`155.2–173.0`** (LoRA) · **`125.0`** (`base`) | **`138.0–150.3`** (LoRA) · **`184.1`** (`base`) | **`3.1×–4.2×` faster** than HF `PEFT` (`4,027 MB` total VRAM w/ KV/Mamba cache, `runs/m12_system/vllm_benchmark.json`) |
| **Untuned `Qwen3.5-2B` (`bs=1`, 23-tok gen)** | `416.5` | `55.2` | `2.19×` GPU VRAM (`3,620.8 MB` vs. `1,656.8 MB`) |
| **Direct `HI→TE` vs. 2-Hop Pivot `HI→EN→TE` (`runs/m9_e2e`)** | **`1,133.7`** vs. `1,816.2` | — | Direct is **`1.60×` faster** and `+3.3`–`+4.2` chrF++ higher |
| **Live FastAPI SSE End-to-End (`runs/m10_sse`)** | `890.0` (`base`) – `1,978.1` (write confirm) | — | Startup `7.31 s`; verified incremental SSE gap `383–1,526 ms` |
| **Multi-Step 3-Adapter Chain (`fncall → summarize → translate`)** | `3,943.8` | — | `131` total generated tokens across 3 sequential adapter swaps |

*Throughput note:* Local `bs=1` HF `PEFT` decode uses PyTorch's reference `causal_conv1d` fallback (`causal-conv1d` not compiled locally) because `.venv` pins `triton==3.6.0` with `torch==2.11.0+cu128` on Blackwell `sm_120`. Serving via **`vLLM 0.35.0 --enable-lora`** in isolated `.venv_vllm` (`torch==2.14.0+cu130`, `triton==3.8.0`, Blackwell `sm_120a` CuTe-DSL Gated DeltaNet + Punica SGMV kernels, `scripts/run_vllm_server.sh`) boosts `bs=1` throughput by **`3.1×–4.2×`** (`138.0–150.3 tok/s` LoRA, `184.1 tok/s` base) at `4,027 MB` total GPU VRAM (`--gpu-memory-utilization 0.65`) while preserving identical outputs (`runs/m12_system/vllm_benchmark.json`).

### 6.2 Paired Bootstrap 95% Confidence Intervals (`runs/m12_system/paired_bootstrap_cis.json`)

Computed over aligned frozen test predictions (`1,000` bootstrap resamples, seed `42`), clustered by unique source text (DialogSum `n = 499`, MeetingBank `n = 200`, AMI `n = 20`) or parallel `pair_id` (IN22-Gen/Conv & FLORES+ `n = 100` each) so repeated references/directions stay grouped.

| Task / Suite | Metric (Clustered) | `N` Clusters | `0.8B` LoRA vs. `0.8B` Base (`95% CI`) | `0.8B` LoRA vs. `2B` Base (`95% CI`) |
| :--- | :--- | ---: | :---: | :---: |
| **Rewrite — ASSET** | Sentence SARI | 359 | **`+15.00`** `[+13.36, +16.79]` | **`+3.13`** `[+1.78, +4.44]` |
| **Rewrite — ParaDetox** | Sentence SARI | 800 | **`+29.93`** `[+28.17, +31.86]` | **`+21.26`** `[+19.34, +23.04]` |
| **Rewrite — Cochrane@384** | Sentence ROUGE-L | 477 | **`+2.09`** `[+1.49, +2.69]` | **`+2.48`** `[+1.85, +3.12]` |
| **Summarize — DialogSum** *(greedy)* | Source-Clustered ROUGE-L | 499 | **`+16.59`** `[+15.60, +17.57]` | **`+16.96`** `[+15.87, +17.92]` |
| **Summarize — MeetingBank** *(offline `rp=1.08`)* | Source-Clustered ROUGE-L | 200 | **`+45.07`** `[+41.57, +48.62]` | **`+44.77`** `[+41.15, +48.17]` |
| **Summarize — AMI v2.1** *(offline `rp=1.08`)* | Source-Clustered ROUGE-L | 20 | **`+3.45`** `[+1.35, +5.78]` | **`+3.94`** `[+2.00, +5.94]` |
| **Translate — IN22-Gen** *(6 dirs)* | Pair-Clustered Sentence chrF++ | 100 | **`+17.14`** `[+16.02, +18.34]` | **`+4.10`** `[+3.23, +4.93]` |
| **Translate — IN22-Conv** *(6 dirs)* | Pair-Clustered Sentence chrF++ | 100 | **`+16.43`** `[+14.85, +17.96]` | **`+4.80`** `[+3.46, +6.04]` |
| **Translate — FLORES+** *(6 dirs)* | Pair-Clustered Sentence chrF++ | 100 | **`+19.23`** `[+17.99, +20.48]` | **`+6.58`** `[+5.64, +7.61]` |
| **Direct vs. Pivot `HI↔TE`** | Pair-Clustered Sentence chrF++ | 100 | `IN22-Gen`: **`+3.92`** `[+2.68, +5.11]` · `IN22-Conv`: **`+4.40`** `[+2.98, +5.98]` · `FLORES+`: **`+3.05`** `[+1.74, +4.31]` | — |

*Note:* Sentence-level paired `chrF++` averages differ slightly in scale from corpus-level macro `chrF++` in Section 4.1; both show positive gains with 95% CIs excluding zero across all three suites and all three direct-vs-pivot `HI↔TE` comparisons. BFCL v4 external paired intervals are reported separately in [FNCALL.md](FNCALL.md).

### 6.3 Optional Mixed-Task LoRA Ablation (`RQ5`)

- **Status:** **Planned / Future Work (Not Run).** Per [plan12.md](../plans/plan12.md), training a 1-mixed-task LoRA baseline against the 4 separate task adapters + CPU router requires separate compute/data-budget approval and is explicitly deferred to future work rather than implied as measured.
