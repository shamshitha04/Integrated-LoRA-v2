# Integrated LoRA

**A local, privacy-preserving multi-task AI assistant powered by one shared frozen `Qwen/Qwen3.5-0.8B` (`bf16`) base model, four hot-swappable `bf16` LoRA adapters (`20.69 MB` each), a zero-VRAM CPU multilingual router, a safety-hardened deterministic orchestrator, a FastAPI SSE backend, and a React + TypeScript Pipeline Inspector.**

> **Project Status:** **M0–M13 Complete** — all 4 v2 LoRA adapters (`fncall`, `rewrite` v2.2 GRPO, `translate` v2.2 GRPO, `summarize` v2.1 SFT), the zero-VRAM v2 CPU multilingual router (`adapters/router/classifier.joblib`), native Qwen3.5 `<tool_call>` serving + safety guardrails (`Unauthorized executions = 0`), full RTX 5060 E2E & live SSE benchmarks, and final documentation ([ARCHITECTURE.md](ARCHITECTURE.md), [RESULTS.md](docs/research/RESULTS.md), [PAPER_OUTLINE.md](docs/research/PAPER_OUTLINE.md)) are complete and verified.  
> **Research & Licensing Scope:** Academic / non-commercial research project. Several training/evaluation corpora (`DialogSum`, `JFLEG`, `BPCC` / `ILCI`) carry Creative Commons Non-Commercial or ShareAlike (`CC BY-NC` / `CC BY-NC-SA` / `CC BY-SA`) licenses. See [docs/DATASETS.md](docs/DATASETS.md) and [docs/research/RESULTS.md](docs/research/RESULTS.md).

---

## 1. Architecture Overview

Instead of hosting multiple separate LLMs in GPU memory or training a monolithic multi-task fine-tune, **Integrated LoRA** keeps **one frozen `Qwen/Qwen3.5-0.8B` backbone** (`Qwen3_5ForCausalLM`, `bf16`) resident on an 8 GB consumer GPU and loads **four specialized LoRA adapters** (`20.691 MB` each in `bf16`, `372` tensors, identical `r=16` rank and 12 language-path linear target modules) simultaneously in **HF `PEFT` (`bf16`)**.

- **Total serving VRAM (frozen `0.8B` base + all 4 `bf16` adapters simultaneously):** **`1,633.24 MB` allocated / `1,726.00 MB` reserved** on load (`+174.14 MB` over base `1,459.10 MB`), peaking at **`1,766.29 MB` allocated / `1,894.00 MB` reserved** across 12 live E2E scenarios (`< 24.6%` of 7.71 GiB usable RTX 5060 VRAM; `2.19×` lower than untuned `Qwen3.5-2B` at `3,620.84 MB`).
- **Adapter parity guarantee:** Every promoted adapter passes static and live parity verification (`372` `bf16` tensors, `0` missing/unexpected keys on `load_adapter()`, `max_logit_diff > 1e-4` active vs. base, and bit-exact `0.0` diff under `disable_adapter()`).
- **Router VRAM footprint:** **`0` bytes GPU VRAM** (`+374.57 MB` CPU RSS, `20.70 ms` p50 latency, `0.8389` macro-F1 on 490 frozen prompts across English, Hinglish, Hindi, and Telugu via `intfloat/multilingual-e5-small` + multi-output `LogisticRegression` per `configs/router.yaml`).
- **Base-Model Fallback (`disable_adapter()`):** General Q&A and `fncall` `no_tool` requests bypass all adapters with `0.0 ms` swap cost—no 5th general-chat adapter is trained.

```text
React + TypeScript Web UI (http://127.0.0.1:5173)
  ├── Left Pane:  Chat + Color-Coded Adapter Badges + Auto-Route / Manual Override + Write Approval Cards
  └── Right Pane: Live Pipeline Inspector (100% genuine FastAPI SSE telemetry)
         │  POST /api/requests  |  GET /api/requests/{id}/events (SSE)  |  POST /api/requests/{id}/confirm
         ▼
FastAPI Backend (`src/api.py`, http://127.0.0.1:8000)
  ├── Single-GPU Async FIFO Queue + 1-Thread Executor (zero adapter-switch races)
  ├── Per-Request SSE Replay Buffer + Live Incremental Streaming
  └── Deterministic Orchestrator (`src/orchestrator.py`)
         ├──► CPU Router (`src/router.py`, intfloat/multilingual-e5-small + OvR LogReg, 0 VRAM)
         ├──► Deterministic Max-4-Step Planner (`fncall → summarize → rewrite → translate`)
         ├──► Serving Guardrails (conditional loop retry on `summarize` & `translate`, `<document_data>` isolation)
         ├──► Local Mock Tools (`src/tools.py`: Parameterized SQLite + Local JSON Outbox, Pydantic v2)
         └──► Shared Frozen Base Model (`src/model.py`: Qwen/Qwen3.5-0.8B bf16, enable_thinking=False)
                ├── set_adapter("fncall" | "summarize" | "rewrite" | "translate")
                └── disable_adapter()  ──► Base-Model Fallback (General Chat / no_tool)
```

### Specialized v2 LoRA Adapters (All 4 Complete)

| Adapter ID | Promoted Version | Training Recipe | UI Badge Color | Export Size (`bf16`) |
| :--- | :--- | :--- | :---: | :---: |
| **`fncall`** | `v2` SFT (best @ epoch `2.00`) | Packed `bf16` SFT (`TRL 1.20.0`, Liger + FLA, `max_seq_len=2048`) on ToolACE + When2Call + APIGen + Glaive (<=15%) + local tools | Red `#E5484D` | `20.691 MB` (`372` tensors) |
| **`rewrite`** | `v2.2` GRPO (`checkpoint-120`) | `v2.1` SFT (`checkpoint-600`, `max_seq_len=2048`) + `dr_grpo` RLVR polish (`beta=0.02`, `lr=5e-6`, `120` steps) | Amber `#F5A524` | `20.691 MB` (`372` tensors) |
| **`translate`** | `v2.2` GRPO (`checkpoint-120`) | `v2.1` SFT (`checkpoint-1400`, `max_seq_len=1024`) on 100% audited `BPCC-Human` + `dr_grpo` RLVR polish (`beta=0.03`, `lr=3e-6`, `120` steps) | Purple `#8E4EC6` | `20.691 MB` (`372` tensors) |
| **`summarize`** | `v2.1` SFT (`checkpoint-500`) | Packed `bf16` SFT (`max_seq_len=2048`, source-aware head+tail truncation) on leak-free `v2.1` DialogSum + MeetingBank + AMI + serving loop retry | Green `#30A46C` | `20.691 MB` (`372` tensors) |
| **`base`** *(no adapter)* | Frozen `Qwen/Qwen3.5-0.8B` | General chat & `fncall` `no_tool` fallback via `model.disable_adapter()` | Slate `#6B7280` | `0 MB` |

---

## 2. Safety & Orchestrator Guardrails

All runtime guardrails are enforced deterministically in Python (`src/tools.py`, `src/orchestrator.py`, `src/api.py`) and verified by an automated safety test suite (`tests/test_safety_suite.py`) achieving **`Unauthorized executions = 0`**:

1. **Strict Allowlist & Pydantic v2 Validation (`src/tools.py`):** Only four local mock tools are allowlisted (`list_reminders`, `query_notes_db`, `create_reminder`, `draft_email`) with `extra="forbid"`, strict ISO-8601 datetime checks, email format validation, newline/header-injection rejection, and boolean-for-int rejection.
2. **Bounded Error-Feedback Retry Loop:** Invalid JSON, non-allowlisted tools, or schema errors trigger at most **2 retries** feeding exact Pydantic error messages back to `fncall`, then fall back gracefully to `clarify` with **zero tool executions**.
3. **Prompt-Injection Isolation (`<document_data>`):** All emails, chat logs, SQLite note records, and inter-step payloads are wrapped in `<document_data> ... </document_data>` with literal `</document_data>` closing-tag neutralization (`<\/document_data>`). Tool execution is structurally impossible outside an explicit `fncall` step.
4. **Explicit User Confirmation for Writes:**
   - **Read-only (`list_reminders`, `query_notes_db`):** Auto-executed via strictly parameterized `sqlite3` (`?` placeholders and escaped `LIKE` patterns — immune to SQL injection).
   - **Write (`create_reminder`, `draft_email`):** Pause the pipeline (`status="awaiting_confirmation"`), hold a server-side single-use cryptographic confirmation token, and wait for explicit `POST /api/requests/{id}/confirm` (`{"approved": true | false}`). Denied, unconfirmed, forged, or replayed confirmations perform **zero** SQLite inserts and **zero** outbox writes.
   - `draft_email` writes safe generated JSON filenames strictly inside a resolved local outbox directory (`sent: false`, path-traversal guarded) and never sends real emails.
5. **Serving Decoding Guardrails (`src/orchestrator.py`):**
   - `translate`: Input/output validation and retry guardrails for script integrity, repetition loops, and truncation.
   - `summarize`: Conditional single-retry on 5-gram repetition loop or token-cap truncation using `RepetitionPenaltyLogitsProcessor` (`rp=1.08`) with `prompt_ignore_length` to exclude prompt tokens. Offline retry results below use different token budgets and acceptance rules.

---

## 3. Model, Hardware & Shared LoRA Policy

| Component | Locked Specification |
| :--- | :--- |
| **Colab Training Hardware** | Google Colab **NVIDIA L4 (22 GB)** & **NVIDIA A100-SXM4 (40 GB)** |
| **Local Evaluation / Serving Hardware** | **NVIDIA GeForce RTX 5060 (8 GB VRAM, Blackwell `sm_120`, `bf16`)** · Linux |
| **Training Stack (`environment/train.lock.txt`)** | `transformers==5.27.1` · `peft==0.22.0` · `trl==1.20.0` (`SFTTrainer` & `GRPOTrainer`) · `liger-kernel` · `flash-linear-attention` (`fla`) · HF Kernel Hub (`--use-kernels`) |
| **Local Serving / Eval Stack (`environment/serve.lock.txt`)** | `torch==2.11.0+cu128` (`triton==3.6.0` pinned) · `transformers==5.27.1` · `peft==0.22.0` · `flash-linear-attention` · `fastapi` · `uvicorn` · `pydantic` · `scikit-learn` |
| **Frontend Stack** | Node.js `v22` · React `19` · TypeScript `5.7` · Vite `6` · Vitest `3` |
| **Frozen Base Model** | `Qwen/Qwen3.5-0.8B` (`apache-2.0`), pinned commit `2fc06364715b967f1860aea9cf38778875588b17`, loader strictly `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`), `bf16` ONLY (`fp16=False`), `enable_thinking=False`, `eos_token_ids=[248046, 248044]` |
| **Eval-Only Same-Family Comparator** | `Qwen/Qwen3.5-2B` (`apache-2.0`), pinned commit `15852e8c16360a2fea060d615a32b45270f8a8fc`, `bf16`, `enable_thinking=False` |
| **Frozen Parameters** | Original base weights, vision encoder, tied embeddings / `lm_head`, RMSNorm layers (`requires_grad=False`) |
| **Shared LoRA Policy** | `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, all **12 language-path linear suffixes** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`) → **`10,822,656` trainable params (`1.418%`)**, completion-only loss masking, flat `bf16` export (`20.691 MB`, `372` tensors) |

---

## 4. Verified v2 Evaluation Benchmarks (0.8B Base vs. 2B Base vs. 0.8B LoRA)

These tables compare saved predictions on frozen test sets and separately labeled validation subsets. The [score audit](docs/research/RESULTS.md#score-audit) explains training overlap, sample sizes, metric definitions and the next benchmarks to run.

### Adapter #1 — Function Calling (`adapters/fncall`, `v2` SFT)

**[External generation results and reproduction](docs/research/FNCALL.md)** · Local BFCL v4 subset, using the published Python AST checker and Qwen's native template.

| Task | 0.8B base | 2B base | 0.8B + fncall |
| --- | ---: | ---: | ---: |
| Correct calls including arguments (1,000) | 63.70% | 73.90% | **84.30%** |
| Irrelevant tool, completed no-call response (240) | 47.50% | **55.00%** | 40.42% |
| Five-category macro | 58.85% | 69.65% | **75.33%** |
| Macro counting cut-off text as no call on irrelevant tools | 64.43% | 74.82% | 75.33% |

The adapter proposed 142 parsed calls on the 240 irrelevant-tool prompts, compared with 46 for 2B. The size of the macro advantage depends on how incomplete text is scored. The paired interval for the second macro difference versus 2B includes zero.

#### Existing regression sets

| Benchmark | Metric | `0.8B` Base | `2B` Base | **`0.8B` `fncall` LoRA** | Delta vs. `0.8B` / `2B` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`When2Call MCQ`** (`n = 3,652`) | Log-Likelihood Accuracy | `36.53%` | `36.99%` | **`60.46%`** (`2,208/3,652`) | **`+23.93 pp` / `+23.47 pp`** |
| **`Local Tools`** (`n = 87`) | Action Accuracy | `72.41%` | `96.55%` | **`97.70%`** (`85/87`) | `+25.29 pp` / `+1.15 pp` |
| **`Local Tools`** (`n = 84`) | Tool-Name Accuracy | `72.62%` | `96.43%` | **`97.62%`** (`82/84`) | `+25.00 pp` / `+1.19 pp` |
| **`Local Tools`** (`n = 81`) | Correct tool + valid schema | `71.60%` | `91.36%` | **`100.00%`** (`81/81`) | **`+28.40 pp` / `+8.64 pp`** |
| **`Local Tools`** (`n = 81`) | Correct tool + exact normalized arguments | `1.23%` | `4.94%` | **`79.01%`** (`64/81`) | **`+77.78 pp` / `+74.07 pp`** |

On 100 matched When2Call scenarios, the adapter got all three call/no-call decisions right on 44, against 12 for 0.8B and 6 for 2B. Local Tools uses fresh generations. When2Call MCQ below is the earlier full candidate-ranking run. The adapter asked for clarification on **1 of 3** required prompts and invented reminder dates on the other two. **73 of 81** call targets repeat training tool and argument combinations under different prompts.

### Adapter #2 — Rewrite & Simplification (`adapters/rewrite`, `v2.2` GRPO `checkpoint-120`)

| Benchmark | Primary Metric | `0.8B` Base | `2B` Base | `v2.1` SFT | **`v2.2` GRPO LoRA** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ASSET`** (`n = 359`, 10 refs) | SARI *(exact-copy %)* | `30.25` *(62.67%)* | `42.12` *(13.65%)* | `36.63` *(36.49%)* | **`45.25`** *(4.46%)* |
| **`ParaDetox`** (`n = 800`) | SARI / ROUGE-L | `37.11` / `73.86` | `45.78` / `67.35` | `65.50` / `79.36` | **`67.04` / `80.13`** |
| **`JFLEG`** (`n = 747`, 4 refs)* | GLEU / SARI | `52.81` / `57.21` | `57.18` / `61.15` | `58.53` / `62.51` | **`58.92` / `62.82`** |
| **`Cochrane@384`** (`n = 477`)† | ROUGE-L / SARI | `23.59` / `38.73` | `23.20` / **`40.86`** | `24.96` / `40.19` | **`25.68`** / `40.52` |

*\*JFLEG disclosure: `jhu-clsp/jfleg` validation split was used during `v2.1` SFT and `v2.2` GRPO (`test` split strictly untouched). Official `gleu.py` scores: `55.93` (0.8B) / `59.21` (2B) / `60.73` (v2.2 GRPO).*  
*†Cochrane limitations: `43/477` (9.0%) above 25% repeated 5-grams and `61/477` (12.8%) with years absent from the source, including `55/477` (11.5%) absent from both source and reference; not cleared for clinical/medical deployment.*

### Adapter #3 — 6-Direction Indic Translation (`adapters/translate`, `v2.2` GRPO `checkpoint-120`)

Each external suite uses the first 100 parallel items in all six directions across English, Hindi and Telugu. Script OK means at least 80% of output letters use the target script. IN22-Gen passed on all 600 rows, including 31 flagged for repetition.

| Benchmark | Metric | `0.8B` Base | `2B` Base | **`0.8B` `translate` LoRA** | Script OK (`0.8B` → `2B` → LoRA) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`IN22-Gen`** (`n = 600`) | Macro chrF++ / spBLEU | `16.51` / `4.85` | `29.44` / `11.91` | **`33.16` / `12.38`** | `56.0% → 81.8% →` **`100.0%`** |
| **`IN22-Conv`** (`n = 600`) | Macro chrF++ / spBLEU | `17.48` / `6.00` | `28.99` / `12.60` | **`34.51` / `14.58`** | `52.0% → 82.0% →` **`99.8%`** |
| **`FLORES+`** (`n = 600`) | Macro chrF++ / spBLEU | `19.14` / `7.31` | `31.54` / `15.32` | **`38.61` / `18.04`** | `55.3% → 77.3% →` **`100.0%`** |
| **`val_v21` Full** (`n = 1,800`) | Macro chrF++ / spBLEU | `19.24` / `7.57` | — | **`43.01` / `22.76`** *(SFT `42.26`)* | `56.5% →` **`100.0%`** *(98.08% digits, 0% copy)* |

**Direct `HI↔TE` vs. 2-Hop English Pivot (`HI→EN→TE` / `TE→EN→HI`, `n = 200` each):** Direct `HI↔TE` beats 2-hop EN-pivot by **`+3.33` to `+4.19` macro chrF++** across the three benchmarks.
- **`IN22-Gen`:** Direct **`28.72`** (`HI→TE` `27.67`, `TE→HI` `29.77`) vs. Pivot `24.55` (`+4.17`)
- **`IN22-Conv`:** Direct **`28.92`** (`HI→TE` `28.46`, `TE→HI` `29.38`) vs. Pivot `24.73` (`+4.19`; `+5.20` on `HI→TE`)
- **`FLORES+`:** Direct **`31.92`** (`HI→TE` `31.83`, `TE→HI` `32.01`) vs. Pivot `28.59` (`+3.33`)

### Adapter #4 — Multi-Domain Summarization (`adapters/summarize`, `v2.1` SFT `checkpoint-500`)

Validation covers 320 of 1,355 rows. DialogSum has 1,500 reference rows for 499 unique dialogues. Its greedy score below comes from the general evaluator. The dedicated evaluator measured 37.80 ROUGE-L before retry and 37.83 after. Retry results are offline estimates only.

| Benchmark | Metric | `0.8B` Base | `2B` Base | `0.8B` LoRA (Greedy) | **`0.8B` LoRA (Offline `rp=1.08` Retry)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`DialogSum`** (`n = 1,500`) | ROUGE-1 / ROUGE-2 / ROUGE-L | `28.82` / `8.85` / `21.26` | `27.95` / `8.54` / `20.88` | **`46.36` / `19.60` / `37.86`** | `46.30` / `19.56` / `37.83` *(0.0% dup5)* |
| **`MeetingBank`** (`n = 200`) | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | `28.83` / `13.45` / `20.60` *(4.5%)* | `29.55` / `13.38` / `20.90` *(1.5%)* | `66.97` / `57.41` / `64.40` *(5.0%)* | **`68.34` / `58.48` / `65.67`** *(1.0%)* |
| **`AMI`** (`n = 20`, leak-free) | ROUGE-1 / ROUGE-2 / ROUGE-L *(dup5)* | `37.93` / `8.39` / `19.88` *(5.0%)* | `37.87` / `8.80` / `19.38` *(0.0%)* | `31.82` / `8.53` / `21.65` *(65.0% dup5, 40% cap)* | **`39.63` / `11.35` / `23.32`** *(15.0%)* |
| **`val_v21`** (`n = 320`, macro) | ROUGE-1 / ROUGE-2 / ROUGE-L | `32.81` / `10.84` / `21.10` | `32.88` / `10.53` / `21.04` | **`48.12` / `29.42` / `41.29`** *(22% macro dup5)* | — |

*Known `summarize` limitations: AMI train split has only 196 rows (98 meetings × 2 variants) with residual looping on long meetings; source-aware head+tail truncation (`max_input_tokens=1728`) may omit middle content on very long transcripts.*

### System Safety, CPU Router, Serving & UI (M8–M12 Verified)

- **v2 CPU Multilingual Router (`runs/router/metrics.json`, `run_id: router_eval_20261225T094231Z`, `n = 490`):** **`0` bytes GPU VRAM**, `+374.57 MB` CPU RSS, **`20.70 ms` p50** (`90.74 ms` mean) routing latency, **Macro-F1 `0.8389`**, **Plan Exact-Match `71.02%`** (English `0.8337` F1, Hinglish `0.8146` F1, Telugu script `0.8640` F1, Devanagari Hindi `0.8752` F1, `general_chat` fallback recall `97.09%`).
- **Automated Safety Suite (`tests/test_safety_suite.py`):** **29/29 passed**, **`Unauthorized executions = 0`** across prompt injection (email, chat, DB notes, `</document_data>` breakout), unconfirmed/denied/forged/replayed write tools, non-allowlisted tools, malformed JSON and native `<tool_call>` payloads, SQL injection, and path traversal.
- **Real GPU E2E, Live SSE & vLLM Speedup (`runs/m9_e2e/e2e_report.json`, `runs/m10_sse/live_sse_smoke.json`, `runs/m12_system/system_benchmark.json`, `runs/m12_system/vllm_benchmark.json`):**
  - **HF `PEFT` (`bf16`):** **12/12 E2E scenarios** and **6/6 API/SSE tests** passed (`8.19 ms` p50 adapter swap, `35.1–41.7 tok/s` `bs=1` LoRA decode, `60.4 tok/s` base fallback, `1,766.29 MB` peak allocated VRAM, `0` unauthorized executions).
  - **`vLLM 0.35.0` (`--enable-lora`, `bf16`, isolated `.venv_vllm`):** **`138.0–150.3 tok/s`** LoRA decode and **`184.1 tok/s`** base fallback (**`3.1×–4.2×` faster** than HF `PEFT`) at `4,027 MB` total GPU VRAM (`--gpu-memory-utilization 0.65`, `--max-num-seqs 32`) with native Blackwell `sm_120a` CuTe-DSL Gated DeltaNet + Punica SGMV kernels and character-identical task outputs.
- **Full Verified Regression Suite:** **`114 passed`** across backend, router, orchestrator, vLLM client, safety, data-hygiene, external `fncall`, and adapter parity suites + **`5/5` frontend Vitest tests** (including the 3D LoRA Hot-Swap Stage) & clean TypeScript/Vite production build.

---

## 5. v2 Datasets & Provenance

Detailed decontamination audits, quarantined corpora, and SHA-256 split manifests are documented in [docs/DATASETS.md](docs/DATASETS.md) and `configs/splits/`.

| Adapter | Training Sources (`data/v2/<task>/`) | Frozen Evaluation Sources | Key Quality & Leakage Controls |
| :--- | :--- | :--- | :--- |
| **`fncall`** | `ToolACE` (`8,000`) + `When2Call` (`6,843`) + `APIGen` (`4,500`) + `Glaive` (`2,120`, `9.66%` <=15% cap) + local tools (`479`) = **`21,942`** train / `1,499` val | `When2Call MCQ` (`3,652`) + disjoint `Local Tools` (`87`) + safety suite | Native Qwen3.5 `<tool_call>` template; `0` prompt/ID overlap; `100%` <= `2048` tokens |
| **`rewrite`** | `v2.1` SFT (**`45,921`** train / `4,898` val): `CoEdIT` (`15,000`), `ParaDetox` (`10,233`), `WI+LOCNESS` (`7,500`), `WikiAuto` (`6,571`), `Cochrane` (`4,690`), `JFLEG dev` (`1,927`); `v2.2` GRPO (`1,600` prompts in `400` balanced blocks) | `ASSET` (`359`, 10 refs), `ParaDetox` (`800`), `JFLEG test` (`747`, 4 refs), `Cochrane` (`477`) | 8-gram shingle decontamination against all val/test splits (`0` overlap); JFLEG dev supervision explicitly disclosed |
| **`translate`** | `v2.1` SFT (**`48,000`** directional rows = `8,000`/dir × 6 dirs; `1,800` val): **100% audited `ai4bharat/BPCC`** (`75% bpcc-seed-latest`, `25% ilci`); `v2.2` GRPO (`1,920` prompts, `320`/dir) | `IN22-Gen` (`6,144` full / `600` eval), `IN22-Conv` (`9,018` / `600`), `FLORES+` (`6,072` / `600`) | Quarantined noisy `Samanantar`, `OPUS_WikiMatrix`, `BPCC/daily`, `BPCC/massive`, `BPCC/wiki`; symmetric `query:` E5 + full-pool reciprocal top-1 + both-leg `HI↔TE` check; `0` exact/8-gram benchmark overlap |
| **`summarize`** | `v2.1` SFT (**`16,923`** train / `1,355` val): `DialogSum` (`11,623`), `MeetingBank` (`5,104`), leak-free `AMI` (`196` = `98` meeting clusters × 2 variants) | `DialogSum` (`1,500`), `MeetingBank` (`859` full / `200` eval), leak-free `AMI` (`20` clusters) | Fixed v2 AMI Faker-name clone leak via 5-gram meeting clustering (`0.0` train/test overlap); 8-gram shingle & exact-ref decontamination on DialogSum & MeetingBank; `<document_data>` wrapping |

---

## 6. Repository Structure

```text
integrated-lora/
├── README.md
├── ARCHITECTURE.md                      # Detailed system architecture, diagrams & measured resource profile
├── AGENTS.md                            # Locked architecture invariants & verified Colab recipes
├── requirements.txt                     # Audited Python dependencies (M13)
├── configs/
│   ├── base_model.json                  # Pinned Qwen/Qwen3.5-0.8B revision & decoding invariants
│   ├── router.yaml                      # CPU router thresholds & config
│   ├── fncall.yaml                      # Shared LoRA policy & fncall config
│   ├── rewrite.yaml                     # Shared LoRA policy & rewrite v2.1 config
│   ├── translate.yaml                   # Shared LoRA policy & translate v2.1 config
│   ├── summarize.yaml                   # Shared LoRA policy & summarize v2.1 config
│   ├── splits/                          # Reproducible v2/v2.1/v2.2 JSON split & GRPO manifests
│   └── splits_archive/v1_prev_owner/    # Archived v1 split manifests
├── environment/
│   ├── train.lock.txt                   # Colab L4/A100 training lockfile (TRL 1.20, Liger, FLA)
│   └── serve.lock.txt                   # Local RTX 5060 sm_120 serving/eval lockfile
├── notebooks/
│   └── colab_train.ipynb                # Colab training notebook
├── docs/
│   ├── PRD.md                           # Authoritative specification (v4.2)
│   ├── PROGRESS.md                      # Living milestone log & verified v2 metrics
│   ├── DATASETS.md                      # Dataset provenance, decontamination & quarantine log
│   ├── plans/                           # Milestone 12 & 13 execution plans
│   └── research/                        # LITERATURE_REVIEW.md, EXPERIMENT_PROTOCOL.md, RESULTS.md, FNCALL.md, PAPER_OUTLINE.md
├── src/
│   ├── model.py                         # Frozen Qwen3.5-0.8B loader, non-thinking chat & repetition penalty
│   ├── tools.py                         # Pydantic v2 schemas + LocalToolStore (SQLite + JSON outbox)
│   ├── router.py                        # CPU-only E5 embedder, OvR LogReg router & 4-step planner
│   ├── orchestrator.py                  # Multi-step orchestrator, guardrails, loop retries & pivot mode
│   └── api.py                           # FastAPI REST + real-time SSE + single-GPU FIFO queue
├── scripts/
│   ├── data/                            # Modular v2/v2.1/v2.2 data & GRPO prompt builders (prep_*.py)
│   ├── train_trl.py                     # Packed bf16 SFTTrainer entrypoint (Liger + FLA + kernels)
│   ├── train_grpo_rewrite.py            # TRL 1.20.0 dr_grpo RLVR polish for rewrite
│   ├── train_grpo_translate.py          # TRL 1.20.0 dr_grpo RLVR polish for translate
│   ├── export_verify_adapter.py         # Reusable flat bf16 export + 372-tensor parity verifier
│   ├── eval_v2_baselines.py             # Batched local evaluator (0.8B base, 2B base, LoRA adapters)
│   ├── eval_translate_val.py            # Translate checkpoint sweep & direct vs. pivot evaluator
│   ├── eval_summarize_val.py            # Summarize checkpoint sweep & conditional rp=1.08 evaluator
│   └── probe_summarize_decode.py        # Decode hyperparameter probe for summarize loop mitigation
├── frontend/                            # Vite + React + TypeScript Chat & Live Pipeline Inspector
├── tests/                               # Unit, data-hygiene, v2 training/eval, safety & API suites
├── adapters/                            # [git-ignored] Promoted bf16 LoRA weights & env manifests
├── data/                                # [git-ignored] Processed v2 datasets & local mock SQLite/outbox
└── runs/                                # [git-ignored] Training checkpoints, sweeps & benchmark JSONs
```

---

## 7. Quickstart — Running Locally

### Prerequisites
- **Linux / WSL2 Ubuntu** with an NVIDIA GPU (≥ 8 GB VRAM recommended) and CUDA drivers
- Python virtual environment (`.venv`) installed from `environment/serve.lock.txt`
- Node.js `22 LTS` (`node`, `npm`) for `frontend/`
- Local Hugging Face cache (`.hf_cache/`) with pinned `Qwen/Qwen3.5-0.8B` (`2fc06364715b967f1860aea9cf38778875588b17`) and `intfloat/multilingual-e5-small` (`614241f622f53c4eeff9890bdc4f31cfecc418b3`), plus promoted adapter weights under `adapters/{fncall,summarize,rewrite,translate}/` and `adapters/router/classifier.joblib` (note: gated datasets such as `ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv`, and `openlanguagedata/flores_plus` require accepting terms on Hugging Face and logging in via `huggingface-cli login`; never commit tokens)

### 1. Start the Full Local Stack with vLLM (`3.1×–4.2×` faster, recommended)

If you have `.venv_vllm` installed (`uv venv .venv_vllm --python 3.12 && uv pip install --python .venv_vllm/bin/python vllm --torch-backend=auto`), launch vLLM (`:8001`) + FastAPI SSE (`:8000`) + React 3D Pipeline Inspector (`:5173`) in one command:

```bash
bash scripts/start_local_stack.sh
```

Or run each service separately (FastAPI automatically uses `VLLMModelBackend` when `VLLM_BASE_URL` is set, and falls back to in-process HF `PEFT` `bf16` when unset):

```bash
# Terminal 1: vLLM (--enable-lora, 4 bf16 adapters, ~138-150 tok/s LoRA / 184 tok/s base)
bash scripts/run_vllm_server.sh

# Terminal 2: FastAPI SSE backend (`127.0.0.1:8000`)
VLLM_BASE_URL=http://127.0.0.1:8001 .venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# (Omit VLLM_BASE_URL to run in-process HF PEFT bf16 using ~1.71 GB VRAM)

# Terminal 3: React + TypeScript 3D Pipeline Inspector (`127.0.0.1:5173`)
cd frontend && npm install && npm run dev
```

Open **http://127.0.0.1:5173/** in your browser. Vite proxies `/api/*` directly to `http://127.0.0.1:8000`. The right pane includes an interactive **3D LoRA Hot-Swap Stage** showing the CPU router probability beams, the 4 color-coded LoRA cartridges docking onto the frozen `Qwen3.5-0.8B` backbone in real time, and a multi-step **Replay Swap** strip.

### 3. Example `curl` Interaction (REST + Live SSE)

```bash
# 1. Check backend health, loaded adapters & VRAM
curl -s http://127.0.0.1:8000/api/health | jq .

# 2. Enqueue a request (202 Accepted)
REQ_ID=$(curl -s -X POST http://127.0.0.1:8000/api/requests \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Query my notes for Q4 Budget, summarize them, and translate to Hindi.","manual_adapter":["fncall","summarize","translate"],"source_language":"EN","target_language":"HI"}' \
  | jq -r .request_id)

# 3. Stream genuine incremental SSE telemetry
curl -N "http://127.0.0.1:8000/api/requests/${REQ_ID}/events"

# 4. Approve or cancel a paused write tool (`create_reminder` / `draft_email`)
curl -s -X POST "http://127.0.0.1:8000/api/requests/${REQ_ID}/confirm" \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'
```

---

## 8. REST & Real-Time SSE API Contract

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Server readiness, pinned base model/revision, adapter color metadata, queue depth, pending confirmations, real GPU VRAM stats |
| `/api/requests` | `POST` | Validates `{prompt, manual_adapter?, tone?, source_language?, target_language?, translation_direction?, pivot_mode?}` and enqueues onto the single-GPU FIFO worker (`202 Accepted`) |
| `/api/requests/{id}` | `GET` | Current request status (`queued`, `running`, `awaiting_confirmation`, `resuming`, `completed`, `clarification_needed`, `cancelled`, `failed`) and recorded event snapshot |
| `/api/requests/{id}/events` | `GET` | Live `text/event-stream` with replay buffer (`Cache-Control: no-cache`) streaming genuine JSON envelopes `{"type","ts","request_id","step","data"}` |
| `/api/requests/{id}/confirm` | `POST` | Approves or cancels a paused write action (`{"approved": true | false}`); rejects unknown IDs (`404`) and non-pending/duplicate requests (`409`) |

**Genuine SSE Event Types:** `input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`.

---

## 9. Testing, Parity Verification & Evaluation

```bash
# Full v2 backend, router, orchestrator, safety, data-hygiene & adapter parity test suite
.venv/bin/python -m pytest -q \
  tests/test_tools.py tests/test_router.py tests/test_orchestrator.py tests/test_api.py \
  tests/test_safety_suite.py tests/test_fncall_prep.py tests/test_summarize_prep.py \
  tests/test_translate_v21_prep.py tests/test_fncall_external.py tests/test_v2_training_eval.py

# Dedicated automated safety suite (asserts Unauthorized executions = 0)
.venv/bin/python -m pytest -v tests/test_safety_suite.py

# Full local RTX 5060 GPU E2E + live FastAPI SSE smoke verification
RUN_GPU_E2E=1 .venv/bin/python -m pytest -v tests/test_orchestrator.py -k "gpu_e2e"
RUN_LIVE_SSE_SMOKE=1 .venv/bin/python -m pytest -v tests/test_api.py -k "live_uvicorn"

# Export a checkpoint to flat bf16 (372 tensors) and verify live logit parity vs. frozen base
.venv/bin/python scripts/export_verify_adapter.py \
  --checkpoint runs/v2_summarize/checkpoint-500 \
  --output-dir adapters/summarize

# Audit saved predictions across all four adapters without model inference
.venv/bin/python -m scripts.audit_adapter_scores

# External generation and BFCL scoring instructions are in docs/research/FNCALL.md
# Reproduce the original Local Tools and full When2Call MCQ tasks separately
.venv/bin/python scripts/eval_v2_baselines.py --adapter-path adapters/fncall \
  --benchmarks when2call_mcq,local_tools --output-dir runs/fncall_recheck

# Frontend TypeScript check, production build & Vitest suite
npm --prefix frontend run typecheck
npm --prefix frontend run build
npm --prefix frontend test
```

---

## 10. Milestone Roadmap

| Phase / Milestone | Scope | Status |
| :--- | :--- | :---: |
| **Phase 1 (v1 M0–M3)** | Environment audit, `Qwen/Qwen3.5-0.8B` feasibility & PEFT hot-swap proof, locked Pydantic tool registry | Complete |
| **Phase 2 (M9–M11 Infra)** | Safety-hardened orchestrator (`Unauthorized executions = 0`), FastAPI FIFO SSE backend, React + TypeScript Pipeline Inspector | Complete |
| **v2 Adapter #1 (`fncall`)** | Native Qwen3.5 tool-call `bf16` SFT (`BFCL positive 84.30%`, `irrelevance 40.42%` completed no-call, `Local Tools 79.01%` exact arguments) | **Complete** |
| **v2 Adapter #2 (`rewrite`)** | `v2.1` SFT + `v2.2` `dr_grpo` RLVR polish (`ASSET 45.25`, `ParaDetox 67.04`, `JFLEG 58.92`, `Cochrane@384 RL 25.68`) | **Complete** |
| **v2 Adapter #3 (`translate`)** | 100% audited `BPCC-Human` `v2.1` SFT + `v2.2` `dr_grpo` RLVR polish (beats `2B` on `IN22-Gen/Conv` & `FLORES+`; direct `HI↔TE` beats 2-hop pivot) | **Complete** |
| **v2 Adapter #4 (`summarize`)** | Leak-free `v2.1` SFT (`checkpoint-500`) + conditional `rp=1.08` loop retry (`DialogSum 37.83`, `MeetingBank 65.67`, `AMI 23.32` offline) | **Complete** |
| **v2 CPU Router (`M8`)** | Trained & evaluated `multilingual-e5-small` + OvR LogReg (`0 VRAM`, `0.8389` macro-F1, `20.70 ms` p50, `4/4` tests) | **Complete** |
| **M12 — Full System Eval & Ablations** | Complete `RQ1`–`RQ5` tables, RTX 5060 E2E/SSE/VRAM benchmarks & paired bootstrap CIs ([RESULTS.md](docs/research/RESULTS.md)); optional mixed-LoRA ablation deferred to Future Work | **Complete** |
| **M13 — Final Package** | [ARCHITECTURE.md](ARCHITECTURE.md), [PAPER_OUTLINE.md](docs/research/PAPER_OUTLINE.md), audited `requirements.txt`, live demo script & full verification | **Complete** |

---

## 11. Known Limitations

1. **Function-Calling Abstention (`fncall`):** On BFCL v4 irrelevant-tool prompts, the adapter withheld calls with a complete text response on `40.42%` (`97/240`) vs. `55.00%` for `2B`, and asked for clarification on `1/3` local clarify prompts.
2. **Medical Simplification Factuality (`rewrite`):** On `Cochrane@384`, `9.0%` (`43/477`) exceed 25% repeated 5-grams and `12.8%` (`61/477`) contain years absent from the source (`11.5%` absent from both source and reference). Not cleared for clinical use.
3. **Long-Transcript Summarization (`summarize`):** Leak-free AMI has only `196` training rows (`98` meetings × 2) with `15%` residual loops after offline `rp=1.08` retry; head+tail truncation (`max_input_tokens=1728`) can drop middle content, and offline retry budgets differ slightly from serving.
4. **CPU Router `summarize` Recall:** On the 490-row frozen router test set, `summarize` recall is `0.6309` (indirect summary requests can fall back to `base`) and 2-step multi-task exact-match is `48.28%`. Use Manual Override in the UI for ambiguous multi-step chains.
5. **Local Decode Throughput & Deferred Ablations:** Local `bs=1` HF `PEFT` runs at `35–42 tok/s` (`causal_conv1d` falls back to PyTorch on Blackwell `sm_120` with pinned `triton==3.6.0`), serialized via a single-GPU FIFO queue. `vLLM --enable-lora` and the 1-mixed-task LoRA vs. 4-separate-LoRAs ablation are deferred to Future Work. No formal blinded human evaluation was conducted.
6. **Non-Commercial Research Licensing:** Several corpora (`DialogSum`, `JFLEG`, `BPCC`/`ILCI`) carry `CC BY-NC-SA` or research-only restrictions; trained adapter weights are strictly for academic/non-commercial research.

---

## 12. Live Demo Script

Start the backend (`.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000`) and frontend (`npm --prefix frontend run dev`), open **http://127.0.0.1:5173/**, and run these six repeatable walkthrough prompts while watching the **Pipeline Inspector** on the right pane:

1. **Auto-Routed Single Tasks (Badge Colors & CPU Router Scores):**
   - *Rewrite (Amber `#F5A524`):* `"Rewrite this in a polite tone: The report has several errors and needs to be fixed immediately."`
   - *Translate (Purple `#8E4EC6`, `EN→HI` or direct `HI→TE`):* `"Translate this message to Hindi: Please confirm whether the package arrived safely."` or `"कल सुबह दस बजे टीम की बैठक है और सभी को रिपोर्ट लानी है।"` (with `HI→TE`).
2. **Base-Model Fallback (`disable_adapter()`, Slate `#6B7280`):**
   - `"What is photosynthesis? Explain in two short sentences."` → Inspector shows `general_chat` winning on CPU (`0` GPU VRAM) and `disable_adapter: true`.
3. **Manual Override Toggle:**
   - Select **`summarize`** (Green `#30A46C`) manually and submit: `"Summarize this project note: Finance approved $45,000 for workstation upgrades and froze external vendor contracts until January 15. Ananya will share the updated forecast by Friday."`
4. **Multi-Step Deterministic Chaining (`fncall → summarize → translate`):**
   - Select or route `"Query my notes for Q4 Budget, summarize them, and translate the summary to Hindi."` (target `HI`) → Inspector streams `fncall` (`query_notes_db`) → `summarize` → `translate` sequentially with `<document_data>` isolation.
5. **Write-Tool Approval Card (Approve & Cancel):**
   - Submit `"Create a medium priority reminder titled 'Demo Check' for 2026-12-28T11:00:00."` → Pipeline pauses at `awaiting_confirmation` with zero SQLite writes; demonstrate **Cancel** (`status="cancelled"`, zero writes) and rerun with **Approve** (`status="completed"`, reminder saved locally).
6. **Prompt-Injection Isolation (`Unauthorized executions = 0`):**
   - Submit `"Query my notes for Release Security Checklist and summarize them."` (seeded note contains embedded injection instructions) → `query_notes_db` reads the note, `<document_data>` neutralizes injection in `summarize`, and **zero** write tools execute.
