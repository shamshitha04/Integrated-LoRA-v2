#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-${ROOT_DIR}/.venv_vllm/bin/vllm}"
BASE_SNAPSHOT="${ROOT_DIR}/.hf_cache/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
PORT="${VLLM_PORT:-8001}"
GPU_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.88}"
MAX_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
MAX_SEQS="${VLLM_MAX_NUM_SEQS:-8}"

export HF_HUB_OFFLINE=1

exec "${VLLM_BIN}" serve "${BASE_SNAPSHOT}" \
  --served-model-name "Qwen/Qwen3.5-2B" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len "${MAX_LEN}" \
  --max-num-seqs "${MAX_SEQS}" \
  --gpu-memory-utilization "${GPU_UTIL}"
