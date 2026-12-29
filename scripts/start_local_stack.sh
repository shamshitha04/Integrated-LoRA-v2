#!/usr/bin/env bash
# Launch the full local Integrated LoRA stack:
#   1) vLLM (--enable-lora, 4 promoted bf16 adapters) on 127.0.0.1:8001
#   2) FastAPI SSE backend (CPU router + orchestrator + VLLMModelBackend) on 127.0.0.1:8000
#   3) React + TypeScript 3D Pipeline Inspector UI on 127.0.0.1:5173
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_PORT="${VLLM_PORT:-8001}"
API_PORT="${API_PORT:-8000}"

cleanup() {
  echo "Shutting down Integrated LoRA local stack..."
  kill $(jobs -p) 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[1/3] Starting vLLM (--enable-lora) on 127.0.0.1:${VLLM_PORT}..."
VLLM_PORT="${VLLM_PORT}" bash "${ROOT_DIR}/scripts/run_vllm_server.sh" &
VLLM_PID=$!

echo "Waiting for vLLM /health..."
for _ in $(seq 1 120); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM server exited unexpectedly." >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM is ready."
    break
  fi
  sleep 1
done

echo "[2/3] Starting FastAPI SSE backend on 127.0.0.1:${API_PORT} (VLLM_BASE_URL=http://127.0.0.1:${VLLM_PORT})..."
VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}" \
  "${ROOT_DIR}/.venv/bin/python" -m uvicorn src.api:app --host 127.0.0.1 --port "${API_PORT}" &

echo "[3/3] Starting React 3D Pipeline Inspector UI on http://127.0.0.1:5173 ..."
npm --prefix "${ROOT_DIR}/frontend" run dev &

wait
