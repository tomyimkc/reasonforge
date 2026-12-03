#!/usr/bin/env bash
# Launch Gemma-4-26B-A4B-it (or custom HF model) on RTX PRO 6000 (`pro6000-cf`),
# tunnel to this MacBook, and run ReasonForge self-learning + MLX LoRA!
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="/Users/tom/homebrew/bin:/opt/homebrew/bin:$PATH"
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"

REMOTE_MODEL="${REMOTE_MODEL:-google/gemma-4-26B-A4B-it}"
REMOTE_PORT="${REMOTE_PORT:-18900}"
LOCAL_PORT="${LOCAL_PORT:-18900}"
STUDENT_MODEL="${STUDENT_MODEL:-mlx-community/Qwen3-14B-4bit}"
TASKS_FILE="${1:-examples/live_self_learning_tasks.jsonl}"
OUT_DIR="${2:-./runs/pro6000_round_$(date +%Y%m%d_%H%M%S)}"

echo "[1/3] Checking / starting vLLM Teacher (${REMOTE_MODEL}) on pro6000-cf:${REMOTE_PORT}..."
ssh -o BatchMode=yes pro6000-cf "bash -lc '
  if ! curl -sf http://127.0.0.1:${REMOTE_PORT}/v1/models >/dev/null 2>&1; then
    HF_HOME=/workspace/hf nohup /workspace/hf/venvs/vllm-cu129/bin/vllm serve ${REMOTE_MODEL} \
      --served-model-name reasonforge-teacher \
      --host 127.0.0.1 --port ${REMOTE_PORT} \
      --gpu-memory-utilization 0.45 \
      --max-model-len 16384 \
      > /tmp/reasonforge_vllm.log 2>&1 &
  fi
  for i in \$(seq 1 60); do
    curl -sf http://127.0.0.1:${REMOTE_PORT}/v1/models >/dev/null 2>&1 && exit 0
    sleep 2
  done
  exit 1
'"

echo "[2/3] Opening SSH tunnel localhost:${LOCAL_PORT} -> pro6000-cf:${REMOTE_PORT}..."
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" pro6000-cf &
TUNNEL_PID=$!
trap 'kill "${TUNNEL_PID}" 2>/dev/null || true' EXIT
sleep 2

echo "[3/3] Running ReasonForge self-learning loop on Apple Silicon MLX..."
.venv/bin/reasonforge run-loop \
  --tasks-file "${TASKS_FILE}" \
  --teacher-url "http://127.0.0.1:${LOCAL_PORT}/v1" \
  --teacher-model reasonforge-teacher \
  --student-backend mlx \
  --student-model "${STUDENT_MODEL}" \
  --teacher-profile rtx_pro_6000_96gb \
  --student-profile m4_max_48gb_qwen3_14b \
  --output-dir "${OUT_DIR}" \
  --auto-train-mlx
