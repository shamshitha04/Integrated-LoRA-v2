# Milestone 0 Plan — Workspace & Environment Audit

## Goal

Perform a strictly read-only audit of the WSL2 workspace (`/home/shams/integrated-lora`), Git status, Python virtual environment, installed packages, PyTorch/CUDA/GPU capabilities (including `sm_120` and `bf16` support for `Qwen/Qwen3.5-0.8B`), host RAM, and free disk space, aligned with **PRD v4.2** (`docs/PRD.md`).

This plan is for **preparation and later execution only**. Creating this file does **not** authorize executing M0 yet, installing packages, downloading models or datasets, initializing Git, or creating application code.

## Current State (Pre-Execution Snapshot)

Observed during read-only analysis of the workspace (no files modified):

- **Authoritative spec (`docs/PRD.md`, v4.2, updated 2026-12-11):** Present. Locks base model to `Qwen/Qwen3.5-0.8B` (non-thinking mode `enable_thinking=False`, `bf16` via HF `PEFT`, 4-bit QLoRA strictly as an approval-gated fallback), defines **M0–M13**, enforces the *Measure → Propose → Approve* parameter policy, and adopts the updated dataset plan (`DialogSum` + `FinePersonas` for `summarize`, 3-stage hybrid sampling).
- **Spec & hygiene conflicts to flag during M0 (do not auto-fix without approval):**
  - `AGENTS.md` (35.4 KB, Oct 27) still contains the superseded specification (`Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4, M0–M9, hardcoded LoRA defaults) and exceeds the `< 8 KB` guideline in PRD v4.2 §8.
  - `docs/PROGRESS.md` (Oct 27) still reports `docs/PRD.md` as absent and references the older M0–M9/M2b plans.
  - `docs/plans/` currently contains 11 outdated Oct 27 plan files (`M0_plan.md`–`M9_plan.md`, `M2b_plan.md`) written against the superseded spec, whereas PRD v4.2 §8 specifies keeping only the active milestone plan in `docs/plans/`.
- **Workspace contents:** `.venv/`, `AGENTS.md`, and `docs/` exist. No `.git/`, `.gitignore`, `requirements.txt`, `README.md`, `src/`, `scripts/`, `configs/`, `tests/`, `frontend/`, `docs/DATASETS.md`, or `docs/research/` exist yet.
- **Unverified GPU/CUDA state:** The Oct 27 `docs/PROGRESS.md` recorded Python 3.12.3 and PyTorch `2.14.1+cu132` with `torch.cuda.is_available() == False` inside the agent session, which was never compared against a normal WSL2 terminal.

## Preconditions, Scope & Approval Gates

1. **First required milestone:** M0 must be completed, reported, and explicitly approved before starting M1 or installing any dependencies.
2. **Read-only scope:** Only read-only workspace/environment inspection commands, a minimal CUDA tensor check, and updating `docs/PROGRESS.md` at the end of M0 are permitted during execution.
3. **Strict prohibitions during M0:**
   - Do **not** install or upgrade packages (`pip install`, `apt`, `npm`, NVIDIA drivers).
   - Do **not** download model weights (`Qwen/Qwen3.5-0.8B`), datasets, or evaluation models.
   - Do **not** initialize or modify Git (`.git`, `.gitignore`) or create application/config/script files.
   - Do **not** overwrite `AGENTS.md` or delete stale files in `docs/plans/` without explicit user approval.
   - Do **not** print, inspect, or log `HF_TOKEN` or any secret/credential values.
4. **Sandbox vs. normal WSL2 parity:** If CUDA is unavailable inside the agent's sandboxed shell, do not install workarounds or assume hardware specs; give the user the exact read-only diagnostic command to run in a normal WSL2 terminal and record both outputs verbatim.

## Ordered Execution Steps

1. **Confirm WSL2 workspace path & full file inventory.**
   - Verify current working directory is `/home/shams/integrated-lora` (never `/mnt/c`).
   - List all visible and hidden files/directories (excluding `.venv/` internals):
     - `pwd && ls -la /home/shams/integrated-lora`
     - `find /home/shams/integrated-lora -maxdepth 3 -not -path '*/.venv*'`
   - Record presence/sizes of `docs/PRD.md`, `AGENTS.md`, `docs/PROGRESS.md`, and `docs/plans/*`, and confirm which PRD v4.2 §8 directories/files are missing.

2. **Check Git status and repository hygiene (read-only).**
   - Run:
     - `git --version`
     - `git rev-parse --show-toplevel`
     - `git status --short --branch`
   - Report whether Git is initialized and confirm `.gitignore` is absent (needed before M1/M2 artifacts, per PRD v4.2 §8).

3. **Inspect Python, `.venv`, installed packages, and system tooling.**
   - Verify the active virtual environment without installing anything:
     - `.venv/bin/python --version`
     - `.venv/bin/python -c "import sys; print(sys.executable)"`
     - `.venv/bin/python -m pip list`
   - Specifically note installed vs. missing versions for M1–M11 dependencies:
     - **M1 core (`bf16` HF `PEFT` + `Qwen3.5`):** `torch`, `transformers`, `peft`, `accelerate`, `safetensors`, `huggingface-hub` (note whether `transformers` supports `Qwen3.5` hybrid Gated DeltaNet + Gated Attention, and whether `bitsandbytes` is present in case 4-bit fallback is ever needed).
     - **M2–M11 tooling (informational):** `datasets`, `pydantic`, `pytest`, `sentence-transformers`, `scikit-learn`, `fastapi`, `uvicorn`, `sacrebleu`, `rouge-score`, `bert-score`.
   - Check system CLI availability (read-only, no secrets printed):
     - `which nvidia-smi node npm sqlite3 hf huggingface-cli`
     - `node --version; npm --version; sqlite3 --version` (where available)

4. **Check PyTorch, CUDA, GPU hardware, `sm_120`, and `bf16` tensor execution.**
   - Run a single read-only diagnostic snippet with `.venv/bin/python`:
     - Print `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, `torch.cuda.device_count()`, and `torch.cuda.get_arch_list()`.
     - Check whether `sm_120` appears in `torch.cuda.get_arch_list()`.
     - If `torch.cuda.is_available()` is `True`:
       - Print `torch.cuda.get_device_name(0)`, total VRAM in GB (`torch.cuda.get_device_properties(0).total_memory`), and `torch.cuda.is_bf16_supported()`.
       - Run a minimal GPU tensor test in both `float32` and `bfloat16` (small matrix multiplication + `torch.cuda.synchronize()`), and log `torch.cuda.max_memory_allocated()`.
     - If `torch.cuda.is_available()` is `False`, record the exact output/error without guessing hardware specs.
   - If `nvidia-smi` is available, run `nvidia-smi` to record driver/GPU/VRAM visibility.

5. **Compare agent-session vs. normal WSL2 terminal results.**
   - If Step 4 succeeds in the agent session, confirm parity with a normal WSL2 terminal (or note if user confirmation is requested).
   - If CUDA or `nvidia-smi` fails inside the agent session (e.g., due to sandbox device isolation), provide the exact read-only `.venv/bin/python` command for the user to run in a normal WSL2 terminal and record both outputs side by side.

6. **Check disk space and host RAM.**
   - Run:
     - `df -h /home/shams/integrated-lora`
     - `free -h`
   - Record available SSD space and total/available host RAM to verify headroom before M1 model downloads and later dataset caching.

7. **Report audit summary, update `docs/PROGRESS.md`, and propose M1.**
   - Present a concise, beginner-friendly M0 completion report covering:
     - Exact commands run and observed outputs
     - Files/packages present vs. missing
     - Agent vs. normal WSL2 CUDA/GPU/`sm_120`/`bf16` comparison
     - Known issues & governance items requiring approval (trimming `AGENTS.md` to `< 8 KB` pointing to `docs/PRD.md` v4.2, cleaning up stale Oct 27 plans in `docs/plans/`, initializing Git + `.gitignore`, and any missing M1 packages)
     - Single proposed next step: **Milestone 1 — Base Model Feasibility & Adapter-Switching Check (`Qwen/Qwen3.5-0.8B`)**
   - Update `docs/PROGRESS.md` with the observed M0 state and stop.

## Acceptance Criteria

- Full workspace inventory (visible and hidden entries, excluding `.venv/` internals) is recorded from actual command output.
- Git initialization state, `.gitignore` absence, Python executable/version, installed `.venv` packages, and system tooling availability are recorded verbatim.
- PyTorch version/CUDA build, `torch.cuda.is_available()`, GPU name, total VRAM, `sm_120` presence, `bf16` support, and minimal CUDA tensor test result are recorded from actual output (never inferred from hardware descriptions).
- Agent-session vs. normal WSL2 CUDA check comparison is completed, or explicitly flagged as pending user terminal output if sandbox-restricted.
- Free disk space and host RAM are recorded from actual command output.
- Discrepancies between `docs/PRD.md` (v4.2), `AGENTS.md`, `docs/PROGRESS.md`, and stale `docs/plans/` files are explicitly documented for user decision.
- Zero packages installed, zero files downloaded, zero models/datasets loaded, zero Git mutations performed, and zero application files created.

## Progress Update & Stop Condition

When M0 is executed, update `docs/PROGRESS.md` with:

- **Current milestone:** M0 complete (awaiting approval to proceed to M1).
- **Completed:** Full M0 audit details (workspace inventory, Git state, Python/`.venv` packages, PyTorch/CUDA/GPU/`sm_120`/`bf16` results, disk/RAM).
- **Approved decisions:** Still none (until user approves M1 and any cleanup/install gates).
- **Commands/actions run:** Exact read-only commands executed during M0.
- **Known issues:** Any sandbox vs. WSL2 CUDA mismatch, missing M1 packages, uninitialized Git / missing `.gitignore`, and the `AGENTS.md` / stale `docs/plans/` spec mismatch with `docs/PRD.md` v4.2.

**STOP after presenting the M0 audit report and updating `docs/PROGRESS.md`. Propose M1 (plus any needed cleanup/dependency approvals) as the single next step and wait for explicit user approval before taking any further action.**
