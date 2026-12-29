#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-${ROOT_DIR}/.venv_vllm/bin/vllm}"
BASE_SNAPSHOT="${ROOT_DIR}/.hf_cache/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
PORT="${VLLM_PORT:-8001}"
GPU_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.65}"
MAX_LEN="${VLLM_MAX_MODEL_LEN:-4096}"

if [[ ! -x "${VLLM_BIN}" ]]; then
  echo "ERROR: vLLM executable not found at ${VLLM_BIN}." >&2
  echo "Install into isolated venv: uv venv .venv_vllm --python 3.12 && uv pip install --python .venv_vllm/bin/python vllm --torch-backend=auto" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=0

exec "${VLLM_BIN}" serve "${BASE_SNAPSHOT}" \
  --served-model-name "Qwen/Qwen3.5-0.8B" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_LEN}" \
  --max-num-seqs 32 \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --enable-lora \
  --max-loras 4 \
  --max-lora-rank 16 \
  --lora-modules \
    "fncall=${ROOT_DIR}/adapters/fncall" \
    "summarize=${ROOT_DIR}/adapters/summarize" \
    "rewrite=${ROOT_DIR}/adapters/rewrite" \
    "translate=${ROOT_DIR}/adapters/translate"
