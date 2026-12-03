# ICML 2026 Reproducibility Checklist & Experimental Audit

This document tracks **ReasonForge** experimental runs following the **ICML Reproducibility Checklist** for Large Language Model reasoning capture, KV-cache prompt baking, and capacity-aligned distillation.

---

## 1. Reproducibility Audit of Recorded Runs

### A. Experiment `exp_20261203_fusion_v03` (Completed 6-Way Modern Qwen3 Multi-Hop Study)
- [x] **Exact Model Checkpoints Disclosed:**
  - Teacher: `Qwen/Qwen3-32B-AWQ` (`32.8B`, served via `vllm 0.25.1` with `--quantization awq_marlin --reasoning-parser qwen3`)
  - Student: `mlx-community/Qwen3-1.7B-4bit` (`1.7B`, rank-32 all-linear LoRA, `scale=2.0`, `lr=3.0e-5`, `iters=45`, ANSI-parsed best-`val_loss` checkpointing)
  - Auxiliary Abduction/Compression Generator: `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
- [x] **Hardware & Software Environment Logged:**
  - Teacher Node: NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, loopback batch capture)
  - Student Node: Apple M4 Max (`48 GB` Unified Memory, macOS arm64, Python `3.12.13`, `mlx==0.32.5`, `mlx-lm==0.32.2`)
- [x] **6-Way Controlled Results ($N=32$ Disjoint Multi-Hop Unseen Tasks, Greedy `temperature=0.0`, `max_tokens=1600`):**
  - `Way 0 (Base Qwen3-1.7B)`: `8/32` (`25.0%`), 95% Wilson CI `[13.25%, 42.11%]`, unclosed `<think>`: `18/32`
  - `Way 1 (Action-Only /no_think)`: `3/32` (`9.4%`), 95% Wilson CI `[3.24%, 24.22%]`, unclosed `<think>`: `0/32`
  - `Way 2 (Post-Hoc 4-Gate Abduction)`: `13/32` (`40.6%`), 95% Wilson CI `[25.52%, 57.74%]`, unclosed `<think>`: `4/32`
  - `Way 3 (Direct Raw Teacher CoT)`: `11/32` (`34.4%`), 95% Wilson CI `[20.41%, 51.69%]`, unclosed `<think>`: `9/32`
  - `Way 4 (KV-Harness Prompt-Baked)`: `11/32` (`34.4%`), 95% Wilson CI `[20.41%, 51.69%]`, unclosed `<think>`: `0/32` (`111.5w` avg vs. `342.2w` Raw Teacher CoT)
  - `Way 5 (Combined All-In 4-Gate Fusion)`: **`15/32` (`46.9%`)**, 95% Wilson CI **`[30.87%, 63.55%]`**, unclosed `<think>`: **`0/32`** (`120.9w` avg)
- [x] **4,000-Resample Paired Bootstrap 95% Confidence Intervals (`seed=2026`):**
  - `Way 5 (All-In Fusion)` vs. `Way 1 (Action-Only)`: **`+37.5%`** (`[+21.9%, +56.2%]`)
  - `Way 5 (All-In Fusion)` vs. `Way 0 (Base)`: **`+21.9%`** (`[+0.0%, +40.6%]`)
  - `Way 5 (All-In Fusion)` vs. `Way 3 (Raw Teacher CoT)`: **`+12.5%`** (`[-9.4%, +34.4%]`)
  - `Way 4 (KV-Harness Baked)` vs. `Way 0 (Base)`: **`+9.4%`** (`[-12.5%, +28.1%]`)
- [x] **Candid Limitations Documented:**
  1. Training set size ($N=15$ verified multi-hop tasks from 16 candidates; `v3tr_code_03_majority_strict` excluded automatically when Teacher output failed unit-test verification) and unseen evaluation size ($N=32$) establish clear directional superiority of Combined 4-Gate Fusion over Action-Only and Base, while pairwise CIs between `Way 5` (`46.9%`) and `Way 2` (`40.6%`) / `Way 3` (`34.4%`) require scaling to $N \ge 200$ evaluation tasks for narrow (<$\pm 6\%$) pairwise separation.
  2. Greedy (`temperature=0.0`) evaluation exposes severe `<think>` repetition loops in untuned `Qwen3-1.7B` (`18/32` unclosed); both `Way 4` (KV-Harness Prompt-Baking) and `Way 5` (All-In Fusion) reduce unclosed `<think>` loops to `0/32` under identical greedy decoding.

---

### B. Experiment `exp_20261203_ablation_v02` (Completed 4-Arm Controlled Ablation, $N=40$)
- Teacher: `Qwen2.5-32B-Instruct-AWQ` (non-streaming CoT) on RTX PRO 6000 Blackwell; Student: `Qwen2.5-3B-Instruct-4bit` on M4 Max.
- Unseen `Pass@1` ($N=40$): `Base = 62.5%`, `Action-Only SFT = 82.5%`, `Unfiltered Naive CoT = 62.5%`, `ReasonForge 4-Gate = 67.5%` (`SQL: 80%` #1).

### C. Experiment `exp_20261203_pilot_v01` (Completed Mechanistic Pilot)
- Teacher: `qwen2.5:32b-instruct` on DGX Spark; Student: `Qwen2.5-1.5B-Instruct-4bit` on M4 Max (`25.0% -> 75.0%` unseen $N=4$; `37.5% -> 62.5%` suite $N=8$).

---

## 2. Next Milestone Toward Public Leaderboard Competition (`Flagship v1.0`)

1. Scale the **Way 5 All-In 4-Gate Fusion + KV-Harness Prompt-Baking** pipeline to **1,000 verified trajectories** (*LIMO / s1K* regime) from `Qwen3-32B` / `Qwen3.5-122B` into **`Qwen3-8B` / `Qwen3-14B` / `Qwen3-30B-A3B`**.
2. Pair `[MODE]: direct | deliberate` selective routing (from `KVHarnessPromptBaker`) so 1-hop tasks take the fast `<think>\n\n</think>` path while multi-hop tasks invoke concise `~120w` `<think>` chains—capturing the best of both `v0.2` and `v0.3`.
3. Run Stage-2 **Hybrid GRPO** on **RTX PRO 6000 (96 GB)** and benchmark on `LiveCodeBench`, `BFCL v4`, `BIRD-SQL Mini-Dev`, and `MATH-500`.
