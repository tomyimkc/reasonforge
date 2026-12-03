#!/usr/bin/env bash
# Auto-connect MacBook (M4 Max) -> DGX Spark (`spark-cf`) Teacher & run ReasonForge
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="/Users/tom/homebrew/bin:/opt/homebrew/bin:$PATH"
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"

TEACHER_MODEL="${TEACHER_MODEL:-qwen2.5:32b-instruct}"   # Or: huihui_ai/llama3.3-abliterated:70b-instruct-q4_K_M
STUDENT_MODEL="${STUDENT_MODEL:-mlx-community/Qwen3-14B-4bit}"
TASKS_FILE="${1:-examples/live_self_learning_tasks.jsonl}"
OUT_DIR="${2:-./runs/spark_round_$(date +%Y%m%d_%H%M%S)}"
LOCAL_PORT="${LOCAL_PORT:-18089}"

ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L "${LOCAL_PORT}:127.0.0.1:11434" spark-cf &
TUNNEL_PID=$!
trap 'kill "${TUNNEL_PID}" 2>/dev/null || true' EXIT
sleep 2

.venv/bin/reasonforge run-loop \
  --tasks-file "${TASKS_FILE}" \
  --teacher-url "http://127.0.0.1:${LOCAL_PORT}/v1" \
  --teacher-model "${TEACHER_MODEL}" \
  --student-backend mlx \
  --student-model "${STUDENT_MODEL}" \
  --teacher-profile dgx_spark_128gb \
  --student-profile m4_max_48gb_qwen3_14b \
  --output-dir "${OUT_DIR}" \
  --auto-train-mlx
