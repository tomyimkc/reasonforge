<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Author: Kin Cheong Yim (嚴健鏘, tomyimkc) · ORCID 0009-0005-9520-0033 -->

# Pre-Registration: `v1.0` Thesis Scale-Up & Baseline Comparison Protocol

**Status:** Frozen prior to `v1.0` execution  
**Author of Record:** Kin Cheong Yim (嚴健鏘, `ORCID 0009-0005-9520-0033`)  
**Hardware Substrate:** NVIDIA RTX PRO 6000 Blackwell (`96 GB`), NVIDIA DGX Spark (`128 GB`), Apple M4 Max (`48 GB`)

---

## 1. Primary Hypotheses & Numeric Pass/Fail Thresholds

Before claiming statistically decisive pairwise superiority of **Failure-Inoculated KV-Harness + 4-Gate Tournament Fusion** in a formal thesis submission, the following four pre-registered predictions (`P1`–`P4`) will be scored automatically against locked JSON artifacts (preserving all misses unchanged):

| ID | Pre-Registered Prediction | Metric & Evaluation Corpus | Falsification / Miss Condition |
| :--- | :--- | :--- | :--- |
| **P1 (Failure-Inoculation Lift over Generic Orca-2 Erasure)** | Conditioning `[PITFALL_GUARD]` on $(s_t, a_S^{\text{fail}})$ beats generic `Orca-2` prompt erasure (same KV template *without* $a_S^{\text{fail}}$) by **$\ge +4.0$ percentage points** on unseen multi-hop tasks ($N \ge 200$). | Paired bootstrap 95% CI on `Pass@1` across `MATH-500` (subset $n=100$) + `LiveCodeBench` ($n=50$) + `BIRD-SQL Mini-Dev` ($n=50$). | **MISS** if mean lift $< +4.0\text{ pp}$ or 95% paired bootstrap CI lower bound $\le 0.0\text{ pp}$. |
| **P2 (Forward KV-Harness vs. Backward Answer-Leaked Trace Inversion)** | Forward Failure-Inoculated KV-Harness (`AFR = 0%`) beats backward answer-conditioned Trace Inversion (`arXiv:2603.07267` style, conditioned on gold $a_T$) by **$\ge +5.0$ percentage points** on verifiable out-of-distribution tasks. | Same $N \ge 200$ external benchmark split; `AFR` logged automatically. | **MISS** if mean lift $< +5.0\text{ pp}$. |
| **P3 (Hybrid `[MODE]: direct | deliberate` Routing Eliminates 1-Hop Tax)** | Training a unified Student on `[MODE]: direct` (`<think>\n\n</think>`) for 1-hop tasks and 4-Gate Tournament `<think>` for multi-hop tasks retains **within $-2.0\text{ pp}$** of `Action-Only SFT` on `v0.2` 1-hop tasks ($N=40$) while beating `Action-Only` by **$\ge +25.0\text{ pp}$** on `v0.3`/external multi-hop tasks. | Joint evaluation across `ablation_v02_heldout_40.jsonl` + $N \ge 200$ multi-hop suite. | **MISS** if 1-hop accuracy drops $> 2.0\text{ pp}$ below `Action-Only SFT` OR multi-hop lift $< +25.0\text{ pp}$. |
| **P4 (Capacity-Scaling Tournament Law Across `1.7B -> 4B -> 8B -> 14B`)** | As Student parameter count increases from `Qwen3-1.7B` $\rightarrow$ `Qwen3-4B` $\rightarrow$ `Qwen3-8B` $\rightarrow$ `Qwen3-14B`, the fraction of tasks where 4-Gate Tournament selects longer `raw_teacher_cot` over compact `kv_harness_baked` increases monotonically (`r_14B > r_1.7B + 15%`). | Stage-1 4-Gate Tournament selection distribution across identical 200 training tasks on 4 Student scales. | **MISS** if `r_14B <= r_1.7B + 15%` or non-monotonic by $> 5\%$. |
