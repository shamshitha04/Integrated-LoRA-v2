# Integrated LoRA — System Architecture

**Authoritative Specification:** [docs/PRD.md](docs/PRD.md) (v4.2)  
**Verified Measurements:** [docs/research/RESULTS.md](docs/research/RESULTS.md)

---

## 1. Design Philosophy

**Integrated LoRA** runs a multi-task, multilingual local AI assistant inside a consumer **8 GB VRAM** laptop GPU (**NVIDIA GeForce RTX 5060**, Blackwell `sm_120`) without loading multiple LLMs or quantizing away small-model accuracy.

Three architectural invariants govern the stack:
1. **Single Frozen Backbone + Resident `bf16` Adapters:** One frozen `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForCausalLM`, `torch.bfloat16`, `enable_thinking=False`) resides on GPU alongside four identically configured LoRA adapters (`r=16`, `lora_alpha=32`, 12 language-path linear suffixes, `20.691 MB` each on disk, `372` `bf16` tensors). Measured peak serving VRAM across all 4 adapters + live SSE execution is **`1,766.29 MB` allocated / `1,894.00 MB` reserved** (`< 24.6%` of 7.71 GiB usable VRAM).
2. **Zero-VRAM CPU Multilingual Routing & Deterministic Planning:** Routing runs strictly on CPU (`intfloat/multilingual-e5-small` + multi-output `LogisticRegression`, **`0` bytes GPU VRAM**, `+374.57 MB` CPU RSS, `20.70 ms` p50 latency), feeding a deterministic Python step planner (`fncall → summarize → rewrite → translate`, max 4 steps) with `disable_adapter()` base-model fallback for `general_chat` and `no_tool`.
3. **Architectural Privilege Separation (`Unauthorized executions = 0`):** Prompt-injection defense pairs `<document_data>` spotlighting with hard runtime barriers—tool parsing and execution are structurally impossible outside `fncall`, every call is allowlist + Pydantic v2 validated with bounded retries (`<= 2`), and write tools (`create_reminder`, `draft_email`) pause behind server-side single-use cryptographic confirmation tokens.

---

## 2. End-to-End Architecture Diagram

```mermaid
flowchart TD
    UI["React 19 + TypeScript Web UI (127.0.0.1:5173)\nChat Pane + Adapter Badges + Write Approval Cards + Live Pipeline Inspector"]
    API["FastAPI Backend (src/api.py, 127.0.0.1:8000)\nREST + Live SSE Replay Buffer + Localhost-Only CORS"]
    QUEUE["Single-GPU Async FIFO Queue\n+ 1-Thread ThreadPoolExecutor (zero adapter-switch races)"]
    ORCH["Deterministic Orchestrator (src/orchestrator.py)\n<document_data> Isolation · Bounded Retries · Write Confirmation FSM"]
    ROUTER["CPU Multilingual Router (src/router.py, 0 GPU VRAM)\nintfloat/multilingual-e5-small + OvR LogReg (5 labels)\nDeterministic Planner: fncall -> summarize -> rewrite -> translate"]
    TOOLS["Allowlisted Local Tool Store (src/tools.py)\nPydantic v2 + Parameterized SQLite + Local JSON Outbox\nRead: list_reminders, query_notes_db | Write: create_reminder, draft_email"]
    MODEL["Shared Frozen Base Model (src/model.py)\nQwen/Qwen3.5-0.8B (bf16, Qwen3_5ForCausalLM, enable_thinking=False)"]
    A1["fncall LoRA (#E5484D)\nNative <tool_call> SFT"]
    A2["summarize LoRA (#30A46C)\nv2.1 SFT + rp=1.08 retry"]
    A3["rewrite LoRA (#F5A524)\nv2.2 GRPO"]
    A4["translate LoRA (#8E4EC6)\nv2.2 GRPO (EN/HI/TE + Pivot)"]
    BASE["disable_adapter() (#6B7280)\nBase-Model Fallback (0.0 ms swap)"]

    UI <-->|"POST /api/requests\nGET /api/requests/{id}/events (SSE)\nPOST /api/requests/{id}/confirm"| API
    API --> QUEUE --> ORCH
    ORCH <--> ROUTER
    ORCH <-->|"Strict Allowlist +\nWrite Confirm Gate"| TOOLS
    ORCH <-->|"set_adapter() (~8.2 ms p50)\nor disable_adapter()"| MODEL
    MODEL --- A1
    MODEL --- A2
    MODEL --- A3
    MODEL --- A4
    MODEL --- BASE
```

```text
User Prompt (EN / HI / TE / Hinglish)
   │
   ▼
[1. CPU Router (src/router.py, 0 GPU VRAM, ~20.7 ms p50)]
   ├── general_chat wins OR no task >= threshold ──► [disable_adapter() -> Base Fallback]
   └── 1..4 task labels triggered ──► Fixed Deterministic Order:
         Step 1: fncall    (native Qwen3.5 <tool_call> -> Pydantic v2 -> read auto / write pause)
         Step 2: summarize (<document_data> wrapped -> greedy + conditional rp=1.08 loop retry)
         Step 3: rewrite   (<document_data> wrapped -> 5-tone / simplification / GEC)
         Step 4: translate (<document_data> wrapped -> direct EN<->HI/TE, HI<->TE or 2-hop pivot)
   │
   ▼
Live FastAPI SSE Stream: input -> route -> plan -> step_start -> generate -> [validate/tool_call/clarify] -> final
```

---

## 3. Core Subsystems

### 3.1 Shared Frozen Backbone & LoRA Policy (`src/model.py`)
- **Model:** `Qwen/Qwen3.5-0.8B` @ pinned revision `2fc06364715b967f1860aea9cf38778875588b17` (`apache-2.0`), hybrid architecture comprising **18 Gated DeltaNet (`linear_attention`) layers + 6 full attention layers**.
- **Loader Invariant:** Strictly `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`) in `torch.bfloat16` (`fp16=False`), with base weights, vision encoder, tied embeddings/`lm_head`, RMSNorms, and `conv1d` frozen (`requires_grad=False`).
- **Unified Cross-Adapter LoRA Policy:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, targeting all **12 language-path linear suffixes** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`) → `10,822,656` trainable parameters (`1.418%`).
- **Export Parity Guarantee (`scripts/export_verify_adapter.py`):** Every promoted adapter is exported flat in `bf16` (`372` tensors, `20.691 MB` disk) and verified against the frozen base (`0` missing/unexpected keys, `max_logit_diff > 1e-4` when active, bit-exact `0.0` diff under `disable_adapter()`).
- **Serving Runtimes (Pluggable `ModelBackend`):**
  - **High-Throughput Default (`VLLMModelBackend`, `VLLM_BASE_URL`):** Connects FastAPI to `vLLM 0.35.0 --enable-lora` running in isolated `.venv_vllm` (`scripts/run_vllm_server.sh`, CUDA 13.0, Blackwell `sm_120a` CuTe-DSL Gated DeltaNet + Punica SGMV kernels) at **`138.0–150.3 tok/s`** LoRA / **`184.1 tok/s`** base (`3.1×–4.2×` faster than HF `PEFT`, `4,027 MB` total VRAM including KV/Mamba cache).
  - **Ultra-Low-VRAM Fallback (`MultiLoRAModelBackend`, HF `PEFT` `0.22.0`):** Loads all 4 adapters in-process (`1,633–1,766 MB` GPU VRAM); `set_adapter()` takes **`8.19 ms` p50** (`0.0 ms` for `disable_adapter()`), `35.1–41.7 tok/s` LoRA / `60.4 tok/s` base.

### 3.2 CPU Multilingual Router & Deterministic Planner (`src/router.py`, `configs/router.yaml`)
- **Embedder:** `intfloat/multilingual-e5-small` (`614241f622f53c4eeff9890bdc4f31cfecc418b3`, MIT) strictly on `torch.device("cpu")` with `"query: "` prefix, mean pooling, and L2 normalization (`384`-dim vectors).
- **Classifier:** `MultiOutputClassifier(LogisticRegression(alpha=0.05, class_weight="balanced"))` (`adapters/router/classifier.joblib`) selected strictly on template-group-disjoint validation (`val_n=721`, `val_macro_f1=0.9476`).
- **Thresholds & Margin (val-tuned):** `fncall: 0.50`, `summarize: 0.35`, `rewrite: 0.55`, `translate: 0.55`, `general_chat: 0.50`, `general_chat_margin: 0.0`.
- **Deterministic Ordering:** Triggered task labels are always ordered `fncall → summarize → rewrite → translate` (capped at 4 steps). Manual override (`manual_adapter`) bypasses scoring while emitting identical `RouteDecision` and `ExecutionPlan` telemetry structures.

### 3.3 Safety-Hardened Orchestrator & Local Mock Tools (`src/orchestrator.py`, `src/tools.py`)
- **Native Qwen3.5 Tool Calling + Backward-Compatible JSON Validation:** Real GPU serving passes OpenAI/Qwen3.5 `tools=` schemas (`list_reminders`, `query_notes_db`, `create_reminder`, `draft_email`, `ask_user`) via `apply_chat_template(..., enable_thinking=False)` and strictly parses `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` via `parse_native_qwen_tool_call()`, mapping `ask_user` to `clarify`, plain text to `no_tool` (triggering `disable_adapter()` base fallback), and allowlisted calls through Pydantic v2 validation (`extra="forbid"`, strict ISO-8601 dates, email regex + header-newline rejection, bool-for-int rejection). Legacy JSON envelopes remain supported for deterministic unit/safety fixtures.
- **Bounded Retries:** Invalid syntax, non-allowlisted tools, or Pydantic errors feed exact error messages back to `fncall` up to **2 retries**, then fall back gracefully to `clarify` with zero executions.
- **Write Confirmation FSM:** Read tools (`list_reminders`, `query_notes_db`) run immediately over parameterized SQLite (`?` placeholders, escaped `LIKE`). Write tools (`create_reminder`, `draft_email`) pause (`status="awaiting_confirmation"`), mint a server-side single-use cryptographic token (`secrets.token_urlsafe(18)`), and never mutate SQLite or the local JSON outbox (`sent: false`, path-traversal guarded) until explicit `confirm_action(..., approved=True)`.
- **Prompt-Injection Isolation:** All user documents, SQLite note records, and inter-step text payloads are wrapped in `<document_data>...</document_data>` with closing-tag breakout neutralization (`<\/document_data>`). Text adapters (`summarize`, `rewrite`, `translate`) cannot invoke `LocalToolStore`.
- **Decoding Guardrails:** `summarize` and `translate` run greedy decoding first (`do_sample=False`), retrying once with `repetition_penalty=1.08` (`prompt_ignore_length` on `summarize`) only if a 5-gram loop or token-cap truncation is detected. `translate` also supports explicit 2-hop English pivoting (`HI→EN→TE` / `TE→EN→HI`) for `RQ3` comparison.

### 3.4 FastAPI Single-GPU FIFO Queue, Live SSE & React UI (`src/api.py`, `frontend/`)
- **Concurrency Safety:** `RuntimeManager` owns one `asyncio.Queue` (FIFO, `maxsize=64`) drained by a single `ThreadPoolExecutor(max_workers=1)` worker thread, preventing concurrent `set_adapter()` races while keeping FastAPI's event loop non-blocking for `/api/health`, `/api/requests`, `/api/requests/{id}/events`, and `/api/requests/{id}/confirm`.
- **Genuine SSE Telemetry:** Each request retains an ordered event replay buffer (`input`, `route`, `plan`, `step_start`, `generate`, `validate`, `tool_call`, `clarify`, `final`) stripped of server-side confirmation tokens before streaming over `text/event-stream` (`Cache-Control: no-cache`).
- **CORS & Binding:** Localhost-only origins (`http://localhost:5173`, `http://127.0.0.1:5173`).
- **React 19 + TypeScript Pipeline Inspector (`frontend/`):** Two-pane UI featuring an interactive **3D LoRA Hot-Swap Stage** ([AdapterStage3D.tsx](frontend/src/components/AdapterStage3D.tsx)) with mouse-tilt 3D perspective, CPU router probability beams, 4 color-coded 3D LoRA cartridges docking onto the frozen `Qwen3.5-0.8B` backbone in real time, a multi-step **Replay Swap** strip, auto-route / manual-override controls, interactive write-approval cards (`Approve` / `Cancel`), and live SSE telemetry cards.

---

## 4. Measured Resource & Latency Profile (RTX 5060 8 GB)

| Metric | Measured Value | Provenance |
| :--- | :--- | :--- |
| Frozen `Qwen3.5-0.8B` (`bf16`) base VRAM | `1,459.10 MB` alloc / `1,530.00 MB` resv | `runs/m12_system/system_benchmark.json` |
| Base `0.8B` + all 4 `bf16` LoRAs loaded VRAM | `1,633.24 MB` alloc / `1,726.00 MB` resv (`+174.14 MB`) | `runs/m12_system/system_benchmark.json` |
| Peak serving VRAM (12-scenario E2E / Live SSE) | `1,766.29 MB` max alloc / `1,894.00 MB` max resv | `runs/m9_e2e/e2e_report.json` |
| Untuned `Qwen3.5-2B` (`bf16`) comparator VRAM | `3,597.44 MB` alloc / `3,670.00 MB` resv (`2.19×` peak) | `runs/m12_system/system_benchmark.json` |
| CPU router GPU VRAM / CPU RSS delta | **`0` bytes GPU** / `+374.57 MB` CPU RSS | `runs/router/metrics.json` |
| CPU router latency (`n = 490`) | `20.70 ms` p50 · `90.74 ms` mean · `663.16 ms` p95 | `runs/router/metrics.json` |
| Adapter hot-swap latency (`set_adapter`, 20×) | `8.19 ms` p50 · `8.36 ms` mean (`0.0 ms` base fallback) | `runs/m12_system/system_benchmark.json` |
| Single-request decode throughput (`bs=1`, `bf16`) | `35.1–41.7 tok/s` (LoRA) · `60.4 tok/s` (`base`) | `runs/m12_system/system_benchmark.json` |
| Server cold startup (router + base + 4 LoRAs) | `7.31 s` | `runs/m10_sse/live_sse_smoke.json` |
| Safety suite (`tests/test_safety_suite.py`) | `29/29` passed · **`Unauthorized executions = 0`** | `pytest -v tests/test_safety_suite.py` |
