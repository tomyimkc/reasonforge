#!/usr/bin/env bash
# Teacher Launch Script — NVIDIA RTX PRO 6000 Blackwell Workstation (96 GB)
# 1,792 GB/s GDDR7 bandwidth (~6x faster single-stream decode than DGX Spark). Fits 122B-A10B in NVFP4 (~75GB) or runs 32B/35B-A3B FP8 at 100+ tok/s.
set -euo pipefail

vllm serve Qwen/Qwen3.5-122B-A10B-NVFP4 \
  --served-model-name reasonforge-teacher \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 \
  --max-model-len 32768 \
  --enable-prefix-caching
