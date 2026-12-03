#!/usr/bin/env bash
# Teacher Launch Script — NVIDIA DGX Spark (GB10 Grace Blackwell) (128 GB)
# 128GB unified memory comfortably holds 122B-A10B-NVFP4 (~75GB) + long KV cache at ~15-20 tok/s—ideal for asynchronous Teacher abduction on hard Student failures.
set -euo pipefail

vllm serve Qwen/Qwen3.5-122B-A10B-NVFP4 \
  --served-model-name reasonforge-teacher \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.88 \
  --kv-cache-dtype fp8 \
  --max-model-len 32768 \
  --enable-prefix-caching
