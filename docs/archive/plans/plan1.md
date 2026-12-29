# Milestone 1 Plan — Base Model Feasibility & Adapter-Switching Check

## Goal

Verify that the locked primary base model, **`Qwen/Qwen3.5-0.8B`**, loads cleanly in **`bf16`** via Hugging Face `transformers` + `PEFT` on the WSL2 RTX 5050 (8 GB VRAM) environment, runs deterministically in **non-thinking mode** (`enable_thinking=False`), programmatically enumerates all language-path linear layers (excluding the Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm), and proves that **hot-swappable LoRA adapters (`set_adapter()`)** and **Base-Model Fallback (`disable_adapter()`)** work reliably within the VRAM budget.

This milestone is strictly diagnostic/feasibility work under **PRD v4.2** (`docs/PRD.md`). It does **not** download datasets, train any task adapter, or evaluate `Qwen/Qwen3.5-2B`. Creating this plan is preparation only and grants **no** approval to install packages or download model weights.

## Current State (Pre-Execution Snapshot)

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Locks base model to `Qwen/Qwen3.5-0.8B` (Apache 2.0, hybrid Gated DeltaNet + Gated Attention, 248K vocab, 201 languages), primary precision `bf16` via HF `PEFT` (4-bit QLoRA kept strictly as an approval-gated fallback), and non-thinking mode (`enable_thinking=False`).
- **Pending prerequisites:**
  - **M0 (`docs/plans/plan0.md`)** has not been executed or approved yet.
  - GPU/CUDA/`sm_120`/`bf16` parity between the agent session and normal WSL2 terminal has not yet been verified.
  - Installed package versions in `.venv` (e.g., `transformers`, `peft`, `accelerate`, `safetensors`, `huggingface-hub`) have not yet been audited in M0.
  - `.gitignore`, `requirements.txt`, `src/`, `scripts/`, and `configs/` do not exist yet.
- **Note on legacy plan:** `docs/plans/M1_plan.md` (Oct 27) was written for the superseded `Qwen/Qwen3-4B-Instruct-2507` + 4-bit NF4 spec and is superseded by this PRD v4.2 plan (`plan1.md`).

## Preconditions & Approval Gates

1. **M0 completed and approved:** M0 audit results (Python, `.venv`, PyTorch/CUDA, RTX 5050 GPU, `sm_120`, `bf16` tensor test, disk space, and agent vs. normal WSL2 CUDA parity) must be recorded in `docs/PROGRESS.md` and explicitly approved before starting M1.
2. **Package installation gate:** If M0 identifies missing or incompatible packages needed to load `Qwen/Qwen3.5-0.8B` in `bf16` with HF `PEFT` (for example, a `transformers` version supporting Qwen3.5's hybrid Gated DeltaNet + Gated Attention architecture, `peft`, `accelerate`, `safetensors`), list the exact packages, versions, and reasons and wait for explicit user approval before running `pip install`.
3. **Model download gate:** Before downloading `Qwen/Qwen3.5-0.8B`, inspect and present the model card's exact repository ID, license (`Apache 2.0`, verified live), exact Hugging Face commit revision to pin, and expected download/disk size, then wait for explicit user approval.
4. **No silent fallbacks or parameter assumptions:**
   - Do **not** silently switch to 4-bit QLoRA, a different model, or `vLLM` if `bf16` loading fails or exceeds VRAM — report the exact error and measured memory, then propose options for approval.
   - Any LoRA rank/alpha used on the **dummy adapters** in M1 is strictly a lightweight diagnostic configuration for proving adapter switching, **not** an approved training hyperparameter for M4–M7 (per PRD v4.2 §2.2 *Measure → Propose → Approve*).
5. **No datasets or training:** Do not download any datasets, evaluate `Qwen/Qwen3.5-2B`, or run any fine-tuning loop during M1.

## Allowed Scope & Files

Once M1 (and any required installs/downloads) are approved:

- **Allowed additions (minimal, flat layout per PRD v4.2 §8):**
  - `.gitignore` (created/updated before any cache, weight, or log artifact is generated; must ignore `.venv/`, `.env`, caches, `data/`, `adapters/`, `runs/`, and model weights).
  - Minimal reusable base-model/adapter loader module (`src/model.py`) or minimal M1 feasibility script (`scripts/check_m1_feasibility.py` — keep flat and clean; do not duplicate scripts).
  - Small non-secret metadata/config file in `configs/` (e.g., `configs/base_model.json` recording the pinned HF commit revision, verified license, and enumerated target modules) and small JSON/text diagnostic output summary under `runs/m1_feasibility/` (git-ignored).
  - `docs/PROGRESS.md` update at completion.
- **Strictly excluded:** Dataset scripts, tool schemas (`src/tools.py` belongs to M3), training scripts, router/orchestrator/API/frontend code, and committing any model weights, caches, or `HF_TOKEN`.

## Ordered Execution Steps

1. **Verify M0 gate, environment, and `.gitignore` hygiene.**
   - Read `docs/PROGRESS.md` to confirm M0 is approved and record the exact active Python, PyTorch, CUDA, `transformers`, `peft`, and `accelerate` versions.
   - If required M1 packages are missing/outdated, stop and request explicit installation approval first.
   - Ensure `.gitignore` exists and covers `.venv/`, `.env`, caches, `data/`, `adapters/`, `runs/`, and weights before running any download or diagnostic artifact generation.

2. **Verify model card, pin commit revision, and request download approval.**
   - Check the official Hugging Face model card for `Qwen/Qwen3.5-0.8B` (confirm Apache 2.0 license, non-thinking chat template support, and exact commit SHA to pin).
   - Present repo ID, verified license, pinned commit SHA, and approximate download size to the user and obtain explicit download approval before fetching weights.

3. **Load `Qwen/Qwen3.5-0.8B` in `bf16` and verify non-thinking chat template.**
   - Load tokenizer and model at the **pinned commit revision** in `torch.bfloat16` onto the GPU with all base parameters frozen (`requires_grad = False`).
   - Record load duration, `torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`, and active memory after load.
   - Verify `tokenizer.apply_chat_template(..., enable_thinking=False, add_generation_prompt=True)` formats prompts cleanly without thinking tags/blocks.
   - If `bf16` loading fails or hits OOM/severe swap, stop immediately, capture the full traceback and memory stats, and report options (such as approval-gated 4-bit QLoRA fallback).

4. **Programmatically enumerate model layers (LoRA targets vs. frozen exclusions).**
   - Traverse `model.named_modules()` on the loaded `Qwen/Qwen3.5-0.8B` instance to inspect every linear and normalization module.
   - Produce and save an exact programmatic inventory separating:
     - **Candidate LoRA target layers (language path only):** all Attention, Gated DeltaNet, and MLP `nn.Linear` projection layers in the text/language decoder.
     - **Explicitly excluded frozen layers:** Vision Encoder modules (if present in the loaded checkpoint), tied input Embeddings / `lm_head`, and all RMSNorm / LayerNorm layers.
   - Record exact module name patterns, layer counts, and parameter counts (total vs. language-path linear vs. excluded) for use when proposing LoRA configurations in M4.

5. **Run baseline generation smoke test (diagnostic throughput & latency).**
   - Generate a short deterministic response (e.g., `do_sample=False`, small `max_new_tokens`) using `enable_thinking=False` on 1–2 short diagnostic prompts (including an English prompt and a short Hindi/Telugu script prompt to verify tokenizer/decoding sanity).
   - Record exact generation settings, prompt/output token counts, end-to-end latency (ms), throughput (tokens/sec), and peak allocated/reserved GPU VRAM. Clearly label this as a feasibility diagnostic, not a quality evaluation.

6. **Prove HF `PEFT` adapter hot-swapping & `disable_adapter()` Base-Model Fallback.**
   - Using the enumerated language-path target modules from Step 4, attach **two lightweight dummy LoRA adapters** (`dummy_a`, `dummy_b`) with **`init_lora_weights=False`** (critical: PEFT's default zero-initialized LoRA-B makes fresh adapters a no-op and would invalidate the test).
   - Verify programmatically that all base weights, Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm layers keep `requires_grad == False`.
   - Run a forward pass on the **exact same tokenized prompt** in four modes and capture full output logits:
     1. `base_only` (before attaching adapters, or verified baseline)
     2. `adapter_a` via `model.set_adapter("dummy_a")`
     3. `adapter_b` via `model.set_adapter("dummy_b")`
     4. `fallback_disabled` via `model.disable_adapter()`
   - Compute and log exact numeric differences (e.g., `max_abs_diff` and L2 norm):
     - Confirm `adapter_a != base_only`, `adapter_b != base_only`, and `adapter_a != adapter_b`.
     - Confirm `fallback_disabled == base_only` within floating-point tolerance (`max_abs_diff == 0.0` or documented exact tolerance).

7. **Check 4-adapter simultaneous load & hot-swap VRAM overhead.**
   - Load **four dummy adapters** simultaneously onto the single shared frozen `bf16` base (mirroring `fncall`, `summarize`, `rewrite`, `translate`), switch across all four (`set_adapter(...)`) plus `disable_adapter()`, and run a short forward/generation pass on each.
   - Record peak allocated and reserved VRAM, incremental memory overhead per adapter, and adapter-switch latency (ms) to quantify 8 GB RTX 5050 headroom for serving and upcoming M4 training.

8. **Clean up temporary dummy weights, report results, and update `docs/PROGRESS.md`.**
   - Do not commit dummy adapters or raw weights; keep only clean code/config and small summary metrics.
   - Present the M1 completion report (commands run, files changed, pinned revision, enumerated target/excluded layers, VRAM/latency/tokens-per-sec table, logit-diff proof, and any failures/limitations).
   - Update `docs/PROGRESS.md` and propose **M2 (Dataset Audit, Licensing & Research Protocol)** as the single next step.

## Validation & Acceptance Criteria

- `Qwen/Qwen3.5-0.8B` (exact pinned commit revision, verified Apache 2.0 license) loads cleanly in `bf16` on the RTX 5050 GPU with `enable_thinking=False` chat templating verified (or any failure is reported verbatim with zero silent fallback).
- Programmatic layer enumeration clearly lists all language-path Attention / Gated DeltaNet + MLP linear projection modules and confirms Vision Encoder, tied Embeddings / `lm_head`, and RMSNorm are excluded and frozen (`requires_grad == False`).
- Diagnostic generation completes with measured latency (ms), tokens/sec, and `torch.cuda.max_memory_allocated()` / `max_memory_reserved()`.
- Logit-comparison proof passes with recorded numeric deltas: `adapter_a` and `adapter_b` (with `init_lora_weights=False`) both differ from `base_only` and from each other, and `disable_adapter()` restores `base_only` logits within documented tolerance.
- Four simultaneous dummy adapters load and hot-swap on the single shared base with peak allocated/reserved VRAM and switch latency measured and safely within the 8 GB RTX 5050 budget (no OOM or severe host swap).
- `.gitignore` is in place; zero weights/caches are tracked by Git; zero datasets were downloaded; zero training runs occurred.

## Progress Update & Stop Condition

At M1 completion, update `docs/PROGRESS.md` with:

- **Current milestone:** M1 complete (awaiting approval to proceed to M2).
- **Completed:** M1 feasibility verification (`Qwen/Qwen3.5-0.8B` pinned revision, verified license, `bf16` load, non-thinking template check, programmatic target-module list, generation throughput, logit-diff switching & `disable_adapter()` proof, 4-adapter VRAM overhead).
- **Approved decisions:** Any approved M1 package installs, model download approval, and pinned `Qwen/Qwen3.5-0.8B` revision.
- **Commands/actions run & metrics:** Exact commands, files created/changed, measured VRAM (allocated & reserved), latency, tokens/sec, and logit-diff numbers.
- **Known issues:** Any compatibility notes (e.g., Qwen3.5 hybrid DeltaNet kernel/fallback behavior, VRAM headroom notes for M4 training).

**STOP after presenting the M1 feasibility report and updating `docs/PROGRESS.md`. Propose M2 (Dataset Audit, Licensing & Research Protocol) as the single next step and wait for explicit user approval before proceeding.**
