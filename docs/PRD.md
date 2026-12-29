# Integrated LoRA — Project Requirements & Research Plan (v4.2)

**Project:** Integrated LoRA — Multi-Task Local AI Assistant Using One Shared Language Model

**Target Hardware:** Dell Alienware 15 | Intel Core 7 240H | RTX 5050 Laptop (8 GB VRAM) | 16 GB RAM | 512 GB SSD | Windows 11 + WSL2 Ubuntu

**Version:** 4.2

**Last Updated:** 2026-12-11

**Purpose:** Authoritative specification for step-by-step implementation, sequential adapter training, evaluation, and potential research-paper submission.

**Research Status:** Proposed study; no results or novelty claims are established until supported by literature review and completed experiments.

## 1. Project Goal & Architecture Overview

Build **Integrated LoRA** — a local, privacy-preserving multi-task AI assistant powered by **one shared, frozen `Qwen/Qwen3.5-0.8B` base model** and **four hot-swappable LoRA adapters**, served via **HF `PEFT` (`bf16`)** (with an optional M11 upgrade to `vLLM`):

| Adapter ID | Responsibility | UI Color | 
| ----- | ----- | ----- | 
| `fncall` | Tool selection, strict JSON argument extraction, clarification, or `no_tool` | Red `#E5484D` | 
| `summarize` | Chat & email summarization; extract decisions & action items without fabrication | Green `#30A46C` | 
| `rewrite` | Grammar correction + tone rewriting (`professional`, `friendly`, `polite`, `assertive`, `casual`) | Amber `#F5A524` | 
| `translate` | Full 6-direction translation across English (`EN`), Hindi (`HI`), and Telugu (`TE`) | Purple `#8E4EC6` | 

### Core System Flow

1. **CPU Router:** A lightweight multilingual embedding model (e.g., `intfloat/multilingual-e5-small`) + multi-label classifier running on the **CPU** (zero GPU VRAM) scores every request across 5 labels: `fncall`, `summarize`, `rewrite`, `translate`, and `general_chat`.

2. **Base-Model Fallback (General Chat):** No 5th adapter is trained for general Q&A. When the router predicts `general_chat` (or no adapter clears the confidence threshold)—or when `fncall` returns `no_tool`—FastAPI calls `model.disable_adapter()` and lets the frozen `Qwen3.5-0.8B` base model answer directly.

3. **Deterministic Orchestrator:** Pure Python rule-based ordering builds multi-step plans (bounded to max 4 steps) in fixed logical priority (`fncall → summarize → rewrite → translate`), enforces Pydantic schema validation with bounded retries, isolates untrusted text inside `<document_data>` tags, and requires explicit user confirmation before any database write.

4. **React + TypeScript Web UI:** Displays the chat (with color-coded adapter badges and approval cards) alongside a real-time **Pipeline Inspector** driven solely by genuine FastAPI Server-Sent Events (SSE).

```
React + TS Chat & Pipeline Inspector (Auto-Route + Manual Override)
        │  POST /api/requests  |  GET /api/requests/{id}/events (SSE)
        ▼
FastAPI Backend + Deterministic Orchestrator
        ├──► CPU Router (Multilingual Embeddings + Multi-Label Classifier, 0 VRAM)
        ├──► Local Mock Tools (SQLite + File Outbox, Pydantic + User Confirmation)
        ▼
Shared Frozen Base Model: Qwen/Qwen3.5-0.8B (bf16, HF PEFT; optional vLLM in M11)
        ├──► set_adapter("fncall" | "summarize" | "rewrite" | "translate")
        └──► disable_adapter()  ──► General Chat (Base-Model Fallback)

```

## 2. Workspace Rules, Approval Gates & Agent Parameter Policy

### 2.1 Workspace & Progress Discipline

* **Location:** Work exclusively inside **WSL2 Ubuntu** (`/home/shams/integrated-lora`). Never use `/mnt/c` or Windows copies.

* **Inspect First:** Never assume files, datasets, weights, or packages exist. Inspect the workspace before acting.

* **Living Status:** Read `docs/PROGRESS.md` at the start of every task and update it at the end (current milestone, approved decisions, commands run, metrics, known issues).

* **One Milestone at a Time:** Never build the whole application in one pass. After each milestone, report commands run, files changed, actual test results, and **stop for explicit approval**.

### 2.2 Core Agent Rule — Parameter Selection (No Hardcoded Defaults)

* **Measure → Propose → Approve:** The agent must **never** silently assume LoRA rank, alpha, dropout, learning rate, batch size, gradient accumulation, epochs, sequence lengths, dataset sample counts, or router confidence thresholds.

* For every training or routing milestone, the agent must inspect GPU VRAM, model architecture, and tokenized dataset length distributions first, then propose parameter values with clear justification in `docs/plans/M<N>_plan.md`, and **wait for explicit approval** before running.

* **Cross-Adapter Consistency:** Once the shared LoRA rank and target-module policy are proposed and approved in **M4 (`fncall`)**, the agent must keep them consistent across **M5–M7** (unless explicitly approved otherwise) so multi-LoRA hot-swapping stays efficient.

### 2.3 Strict Approval Gates (Always Ask First)

* Installing major dependencies

* Downloading any dataset (state source, license, sample size) or model weights

* Starting any training run longer than a smoke test

* Changing the base model, architecture, dataset plan, or milestone order

* Moving to the next adapter or next milestone

## 3. Base Model, LoRA Mechanics & Serving Stack

### 3.1 Base Model & Evaluation Comparators

* **Primary Base Model (Locked):** `Qwen/Qwen3.5-0.8B` (Apache 2.0; 0.8B hybrid Gated DeltaNet + Gated Attention backbone; 248K vocabulary; 201 languages).

  * Run strictly in **non-thinking mode** (`enable_thinking=False` in `tokenizer.apply_chat_template`) for deterministic, low-latency outputs.

  * Pin exact Hugging Face commit revision in **M1**.

* **Higher-Size Same-Family Comparator (Eval-Only):** Evaluate untuned **`Qwen/Qwen3.5-2B`** (and optionally 4-bit `Qwen3.5-4B` if VRAM permits) zero-shot on the exact same frozen test splits to test whether a specialized `0.8B + LoRA` matches or beats a larger untuned model from the same family.

### 3.2 Frozen vs. Updated Parameters

* **Precision:** Prefer standard **`bf16` LoRA** for training, evaluation, and M1–M10 serving (4-bit QLoRA kept strictly as an approval-gated fallback if VRAM measurements in M1/M4 require it).

* **Frozen (`requires_grad = False`):** All original base weights ($W$), Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm layers.

* **Updated (LoRA):** All language-path Attention / Gated DeltaNet + MLP linear projection layers (enumerated programmatically from the loaded model in **M1**).

* **Loss Masking:** Always compute loss on **assistant/completion tokens only** (mask System and User prompt tokens).

* **Hardware Guardrails:** Log `torch.cuda.max_memory_allocated()` on every train/eval run. Keep peak training VRAM safely within the 8 GB RTX 5050 budget without OOMs or severe host swap.

### 3.3 Serving Stack

* **M1–M10 (Primary):** Pure **HF `PEFT` (`bf16`)** inside FastAPI (`set_adapter()` / `disable_adapter()`). Guarantees 100% train/eval/serve parity with zero conversion bugs.

* **M11 (Optional Upgrade):** Evaluate swapping the serving backend to **`vLLM` (`--enable-lora`)** only if M10 latency warrants it and the user approves (no GGUF conversion required).

## 4. Confirmed Dataset Plan & Hybrid Sampling Pipeline

### 4.1 3-Stage Hybrid Sampling Pipeline

1. **Stage 1 — Python Filtering (Fast & Free):** Drop empty/malformed rows, broken JSON, HTML/markup, duplicates, wrong scripts, and examples exceeding the approved sequence-length cutoff.

2. **Stage 2 — Model-Based Sampling / Scoring (Where Needed):**

   * **`translate`:** Use **`sentence-transformers/LaBSE`** (or `intfloat/multilingual-e5-small`) to score semantic similarity between source/target pairs and keep top high-similarity pairs.

   * **`fncall` & `rewrite` custom synthetic data:** Use a stronger model (user-approved free-tier cloud API such as Gemini 2.5 Flash, or local `Qwen/Qwen3-4B-Instruct-2507`) to generate/verify custom examples, followed by strict Pydantic validation.

   * **Never** filter held-out test sets with an LLM.

3. **Stage 3 — Human Spot-Check:** Manually review a random sample per adapter before approving training.

### 4.2 Confirmed Datasets by Adapter

| Adapter | Training Sources | Frozen Evaluation / Test Sets | License Notes (Verify in M2) | 
| ----- | ----- | ----- | ----- | 
| **`fncall`** | `glaiveai/glaive-function-calling-v2` (filtered) + custom schema-validated examples for the 4 local SQLite tools (`tool_call`, `clarify`, `no_tool`) | Held-out human/reviewed test split + automated safety suite | Glaive: Apache-2.0; Custom: Project-owned | 
| **`summarize`** | `knkarthick/dialogsum` + filtered `argilla/FinePersonas-Conversations-Email-Summaries` + reviewed custom action-item emails | Held-out test split (chat + email) + manual factual check | DialogSum: CC BY-NC-SA 4.0 (avoids SAMSum ND clause); FinePersonas: Qwen license | 
| **`rewrite`** | `grammarly/coedit` + custom 5-tone pairs (`professional`, `friendly`, `polite`, `assertive`, `casual`) | CoEdIT held-out test + optional `JFLEG` (if license permits) + manual tone check | CoEdIT: Apache-2.0; Custom: Project-owned | 
| **`translate`** *(All 6 directions: `EN↔HI`, `EN↔TE`, `HI↔TE`)* | `ai4bharat/samanantar` (`EN↔HI`, `EN↔TE`) + `ltrciiith/The-LTRC-Hindi-Telugu-Parallel-Corpus` (`HI↔TE`, gated) | `ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv`, `FLORES-200` / `FLORES+`, plus held-out split | Samanantar & LTRC: CC BY-NC 4.0; IN22: CC-BY-4.0 (gated); FLORES: CC-BY-SA 4.0 | 

### 4.3 Data Hygiene Rules

* Always split original pairs into Train / Validation / Test **before** reversing translation directions; deduplicate across all splits and external benchmarks.

* Record exact source URL, license, preprocessing settings, and `source=human` vs. `source=synthetic` counts in `docs/DATASETS.md`.

* Commit reproducible split manifests (IDs/hashes, seed, counts) to `configs/splits/`; never commit raw datasets or model weights to Git.

## 5. Safety & Orchestrator Guardrails

1. **Strict Pydantic Schema Validation:** Every `fncall` output is validated against `src/tools.py` (allowlisted tools and typed arguments). Malformed outputs trigger a bounded retry loop feeding the exact validation error back to the model before falling back to user clarification.

2. **Prompt-Injection Defense:** All emails, chat logs, and database notes are wrapped in `<document_data> ... </document_data>` tags and treated strictly as passive data. Tool execution is only permitted during an explicit `fncall` step—never from `summarize`, `rewrite`, or `translate` outputs.

3. **Explicit User Confirmation for Writes:** Read-only tools (`list_reminders`, `query_notes_db`) run automatically; write tools (`create_reminder`, `draft_email`) pause the pipeline and require explicit user approval in the UI before executing parameterized SQLite / file-outbox writes.

4. **Safety Suite Metric:** Verify `Unauthorized executions = 0` on an automated `tests/` suite covering prompt injection, unconfirmed writes, non-allowlisted tools, and malformed arguments.

## 6. Sequential Milestones (`M0` – `M13`)

### M0 — Workspace & Environment Audit

* **Goal:** Inspect the WSL2 workspace, Git status, Python virtual environment, PyTorch/CUDA/GPU availability, and free disk space.

* **Agent Actions:** Read-only diagnostics only. Do not install packages, download models/datasets, or create application files.

* **Exit Gate:** Report environment state, missing dependencies, and propose the `M1` plan. Stop and wait for approval.

### M1 — Base Model Feasibility & Adapter-Switching Check

* **Goal:** Verify `Qwen/Qwen3.5-0.8B` loads cleanly, enumerate all language-path linear layers (excluding vision encoder and embeddings), and prove HF `PEFT` adapter hot-swapping and `disable_adapter()` (Base-Model Fallback) work.

* **Agent Actions:** Request approval before downloading weights; measure baseline load VRAM, inference latency, and tokens/sec; prove switching works by verifying output logits differ across base-only, dummy adapter A, and dummy adapter B (initialized with non-zero LoRA-B for the test) and return identically to base-only when disabled.

* **Exit Gate:** Report measured VRAM, latency, and enumerated target modules. Stop and wait for approval.

### M2 — Dataset Audit, Licensing & Research Protocol

* **Goal:** Verify dataset cards, licenses, access agreements, schemas, and splits for all four adapters and the router.

* **Agent Actions:** Document sources, licenses, and hybrid filtering strategy in `docs/DATASETS.md`; draft `docs/research/LITERATURE_REVIEW.md` and `docs/research/EXPERIMENT_PROTOCOL.md`; propose sample sizes and sequence-length cutoffs from tokenized distributions.

* **Exit Gate:** Approval of dataset sources, licenses, and sampling plan. Do not download datasets until approved.

### M3 — Local Tool Registry (Single Source of Truth)

* **Goal:** Define the allowlisted local mock tools (`create_reminder`, `list_reminders`, `draft_email`, `query_notes_db`) and their strict Pydantic JSON schemas in `src/tools.py`.

* **Agent Actions:** Implement schemas, unit tests, and separate read-only tools from write tools requiring user confirmation.

* **Exit Gate:** All tool schemas verified and approved before `M4` data finalization.

### Standard 6-Step Loop for Each Adapter Milestone (`M4` – `M7`)

Never run two GPU jobs concurrently, and never start the next adapter milestone until the current one is evaluated, saved, and explicitly approved.

1. **Lock Format & Data:** Finalize chat template (non-thinking mode), prompt/completion masking, and train/val/frozen-test splits (`configs/splits/`).

2. **Zero-Shot Baseline:** Evaluate untouched `Qwen3.5-0.8B` on the frozen test set.

3. **Propose Parameters:** Inspect tokenized lengths and VRAM headroom, then propose all LoRA and training hyperparameters for approval.

4. **Smoke Test:** Run a short smoke test to verify loss behavior, memory ceiling, and throughput.

5. **Full Training (Approval-Gated):** Train the adapter and log peak VRAM, runtime, and loss curves in `runs/<adapter>/`.

6. **Evaluate & Verify Reload:** Evaluate on the identical frozen test set against the zero-shot baseline, save the adapter, reload it cleanly, and stop for approval.

### M4 — `fncall` Adapter Training & Evaluation

* **Goal:** Train and validate the function-calling adapter on filtered `glaiveai/glaive-function-calling-v2` + schema-validated custom examples for the 4 local tools (`tool_call`, `clarify`, `no_tool`).

* **Exit Gate:** Report JSON validity, tool accuracy, argument exact-match, `clarify` rate, and `no_tool` rate vs. zero-shot baseline; verify reload; stop for approval.

### M5 — `summarize` Adapter Training & Evaluation

* **Goal:** Train and validate the summarization adapter on `DialogSum` + filtered `FinePersonas` email summaries + reviewed custom action-item emails, using `<document_data>` isolation.

* **Exit Gate:** Report ROUGE-1/2/L, BERTScore, and manual factual-consistency checks vs. zero-shot baseline; verify reload; stop for approval.

### M6 — `rewrite` Adapter Training & Evaluation

* **Goal:** Train and validate the grammar and tone-rewriting adapter on `CoEdIT` + custom 5-tone pairs (`professional`, `friendly`, `polite`, `assertive`, `casual`).

* **Exit Gate:** Report SARI, optional GLEU, and manual tone/meaning checks vs. zero-shot baseline; verify reload; stop for approval.

### M7 — `translate` Adapter Training & Evaluation

* **Goal:** Train and validate the 6-direction translation adapter (`EN↔HI`, `EN↔TE`, `HI↔TE`) on cleaned `Samanantar` + `LTRC`, ensuring splits happen *before* reversing pairs and zero overlap with benchmarks.

* **Exit Gate:** Report per-direction `chrF++` and `spBLEU` (`flores200` tokenizer) on frozen `IN22-Gen`, `IN22-Conv`, and `FLORES` vs. zero-shot baseline, plus manual checks; verify reload; stop for approval.

### M8 — CPU Router & Deterministic Planner

* **Goal:** Build a CPU-only multilingual embedding router + multi-label classifier covering `fncall`, `summarize`, `rewrite`, `translate`, and `general_chat`, paired with a deterministic Python multi-step ordering rule.

* **Agent Actions:** Propose the CPU embedding model, classifier architecture, dataset size, and confidence thresholds for approval; implement Base-Model Fallback (`disable_adapter()`) when `general_chat` wins or no adapter clears the threshold.

* **Exit Gate:** Report accuracy, macro-F1, confusion matrix, multi-step plan exact-match (including Hinglish and Telugu-script prompts), and CPU latency/memory. Stop for approval.

### M9 — Orchestrator, Mock Tools & Safety Suite

* **Goal:** Connect the router, multi-step runner, SQLite mock tools, and safety guardrails into one pipeline.

* **Agent Actions:** Implement strict Pydantic validation with bounded retries, explicit user confirmation for write tools, parameterized SQLite queries, `<document_data>` prompt-injection isolation, multi-step execution (including `HI→EN→TE` pivot translation), and the automated safety suite in `tests/`.

* **Exit Gate:** End-to-end tests passing and `Unauthorized executions = 0` on the safety suite. Stop for approval.

### M10 — FastAPI Backend & Real-Time SSE

* **Goal:** Expose the orchestrator over FastAPI with live Server-Sent Events (SSE) streaming genuine pipeline telemetry (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`).

* **Agent Actions:** Implement request queueing, confirmation endpoints, and real event streaming (no fabricated events).

* **Exit Gate:** Verified API and SSE integration tests. Stop for approval.

### M11 — React + TypeScript Frontend & Pipeline Inspector

* **Goal:** Build the chat UI (with color-coded adapter badges and approval cards for write tools) alongside the live Pipeline Inspector driven strictly by FastAPI SSE events.

* **Agent Actions:** Wire chat, auto-route / manual override toggle, confirmation actions, and real-time latency/VRAM/router-score visualization. *(Optional: evaluate swapping HF `PEFT` serving to `vLLM` only if M10 latency warrants it and user approves.)*

* **Exit Gate:** Full end-to-end UI walkthrough passing. Stop for approval.

### M12 — Full Evaluation & Research Ablations

* **Goal:** Run controlled, reproducible comparisons across all research questions (`RQ1`–`RQ5`) and record measured results in `docs/research/RESULTS.md`.

* **Agent Actions:**

  * Compare zero-shot `Qwen3.5-0.8B` vs. each adapter vs. untuned `Qwen3.5-2B` on identical frozen test splits.

  * Compare direct `HI↔TE` vs. pivot `HI→EN→TE` translation.

  * Measure end-to-end latency, throughput, and GPU/CPU memory.

  * *(Optional, approval-gated)* Run the **1 mixed-task LoRA vs. 4 separate LoRAs + Router** ablation with matched compute/data budgets.

* **Exit Gate:** Verified results tables with run IDs and log paths. Stop for approval.

### M13 — Final Demo & Documentation

* **Goal:** Finalize `README.md`, `ARCHITECTURE.md`, `PAPER_OUTLINE.md`, reproducible setup commands, limitations, and live demo script.

* **Exit Gate:** Clean repository, verified reproducibility, and demo sign-off.

## 7. Research Questions & Integrity Rules

* **RQ1 — Memory:** What GPU and CPU memory are required for the shared-base / multi-adapter + CPU-router design during loading, training, and inference?

* **RQ2 — Specialization vs. Scale:** How does each `Qwen3.5-0.8B` LoRA adapter perform relative to untuned `Qwen3.5-0.8B` and larger untuned comparators (`Qwen3.5-2B`) on identical frozen test splits?

* **RQ3 — Multilingual Translation:** How does translation quality vary across `EN↔HI`, `EN↔TE`, and `HI↔TE`, and how does direct `HI↔TE` compare against `HI→EN→TE` pivot translation?

* **RQ4 — Routing & Reliability:** How accurately does the CPU router classify single- and multi-task requests (including Hinglish and Telugu script), and how reliably does the deterministic orchestrator complete workflows with zero unauthorized tool executions?

* **RQ5 — Trade-offs:** What quality, latency, throughput, and memory trade-offs emerge under the measured configurations?

**Integrity Rules:** Never fabricate metrics, baselines, citations, or human evaluations. Keep planned hypotheses separate from measured findings (`docs/research/RESULTS.md`). Verify every reference URL/DOI before citing.

## 8. Clean Repository Structure & Git Hygiene

```
integrated-lora/
├── AGENTS.md            # Short rules for coding agent (< 8 KB)
├── README.md            # Written in M13
├── requirements.txt
├── .gitignore           # Ignores .venv/, .env, data/, adapters/, runs/, weights
├── docs/
│   ├── PRD.md           # This document (v4.2)
│   ├── PROGRESS.md      # Living status log (mandatory)
│   ├── DATASETS.md      # Sources, licenses, counts, preprocessing
│   ├── plans/           # Active M<N>_plan.md only (deleted after approval)
│   └── research/        # LITERATURE_REVIEW.md, EXPERIMENT_PROTOCOL.md, RESULTS.md, PAPER_OUTLINE.md
├── src/                 # model.py, tools.py, router.py, orchestrator.py, api.py
├── scripts/             # prep.py, train.py (one generic trainer), evaluate.py
├── frontend/            # React + TypeScript
├── configs/             # Small YAML/JSON; configs/splits/ holds split manifests
├── tests/               # Unit tests + M9 safety suite
└── data/  adapters/  runs/   # Git-ignored, never committed

```

**End of Integrated LoRA PRD v4.2**