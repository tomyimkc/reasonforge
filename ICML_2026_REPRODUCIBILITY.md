# ICML 2026 Reproducibility Checklist & Experimental Roadmap

This document tracks **ReasonForge** experimental artifacts following the **ICML Reproducibility Checklist** for Large Language Model reasoning and distillation claims.

---

## 1. Reproducibility Audit of Recorded Runs

### Experiment `exp_20261203_pilot_v01` (Completed Mechanistic Pilot)
- [x] **Exact Model Checkpoints Disclosed:**
  - Teacher: `qwen2.5:32b-instruct` (`Q4_K_M`, digest `9f13ba1299af...`, non-streaming CoT)
  - Student: `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (`1.54B` total, `36.93M` trainable LoRA params = `2.392%`)
- [x] **Hardware & Software Environment Logged:**
  - Teacher Node: NVIDIA DGX Spark (`GB10`, 128 GB Unified LPDDR5X)
  - Student Node: Apple M4 Max (`48 GB` Unified Memory, macOS arm64, Python `3.12.13`, `mlx==0.32.5`, `mlx-lm==0.32.2`)
- [x] **Exact Decoding & Optimization Hyperparameters:**
  - On-Policy Rollouts: $k=2$, `temperature=0.6`, `max_tokens=1536`
  - Evaluation Decoding: Greedy (`temperature=0.0`, `max_tokens=1024`, $n=1$)
  - LoRA Configuration: `optimizer=adamw`, `lr=3.0e-5`, `num_layers=-1`, `rank=32`, `scale=2.0`, `mask_prompt=true`, `iters=50`
- [x] **Uncertainty Quantification Reported:**
  - 95% Wilson Score Confidence Intervals reported on all binomial `Pass@1` proportions alongside 4,000-resample paired bootstrap CIs in `experiments/registry/exp_20261203_pilot_v01.json`.
- [x] **Known Pilot Limitations Explicitly Documented:**
  1. Pilot sample size ($N=8$ suite, $N=4$ unseen held-out) demonstrates mechanistic feasibility but has wide confidence intervals.
  2. Training 50 iterations without mastered-task replay (`replay_ratio=0.0` in v0.1; upgraded to `replay_ratio=0.25` in `self_learning_engine.py` for v0.2+) caused `val_loss` to bottom at step 25 (`0.443`) and slightly overfit by step 50 (`0.544`), flipping 2 already-passed tasks (`mcp_canary_rollout`, `math_inclusion_exclusion`).

---

## 2. Competitive Roadmap: Proving Superiority Against Public Models

To turn `Pilot v0.1` into an unassailable ICML-grade paper and leaderboard-competitive open model release, execute the following two phases before claiming broad benchmark superiority:

### Phase B (`Ablation v0.2` — Proving Algorithmic Causality, ~2–3 Hours Compute)
Run a **4-arm controlled ablation** on `Qwen3-8B-4bit` (M4 Max) + `122B / 32B` Teacher across $N=200$ stratified tasks (`50` Python, `50` SQL, `50` MCP Tools, `50` Math) at identical gradient token budgets:
1. **`Arm 0 (Base)`:** Untuned `Qwen3-8B-4bit`.
2. **`Arm 1 (Action-Only SFT)`:** Trained directly on `(prompt -> teacher_action)` with **no `<think>` chain**.
3. **`Arm 2 (Unfiltered Naive Rationalization)`:** Backward-guessed `<think>` **without** Contrastive Diffing or 4-Gate filtering (demonstrates hindsight leakage degradation).
4. **`Arm 3 (ReasonForge Full)`:** Contrastive Abduction + 4-Gate Neural Verification + 25% Mastered Replay + Val-Loss Early Stopping.

### Phase C (`Flagship v1.0` — Competing with 70B+ Models on Public Leaderboards)
Following the *LIMO* (~817 traces) and *s1K* (1,000 traces) scaling law:
1. Curate **1,000 strictly 4-Gate-verified contrastive trajectories** using your **RTX PRO 6000 (96 GB)** (`Qwen3.5-122B-A10B-NVFP4` or `Gemma-4-26B-A4B`) as Teacher into **`Qwen3-14B`** and **`Qwen3-30B-A3B` (Sparse MoE)**.
2. Run **Stage-2 Hybrid GRPO** (`train_pro6000_grpo.py`) on your RTX PRO 6000 96 GB for boundary (`1..3/4` pass) tasks.
3. Evaluate with **Test-Time Verifier Scaling (`Best-of-4` + `DualModeOutcomeVerifier`)** on standardized contamination-free benchmarks:
   - **Code:** `LiveCodeBench` (post-cutoff split) & `HumanEval+ / MBPP+`
   - **Tool Use:** `BFCL v4` (Berkeley Function Calling Leaderboard)
   - **Math:** `MATH-500` & `AIME`
   - **SQL:** `BIRD-SQL Mini-Dev`
