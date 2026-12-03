<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Author: Kin Cheong Yim (嚴健鏘, tomyimkc) · ORCID 0009-0005-9520-0033 -->

# Evidence-to-Claim Matrix & Honest Boundary Ledger

Following the no-overclaim scientific governance protocol established by **Kin Cheong Yim (嚴健鏘, ORCID `0009-0005-9520-0033`)**, every public statement in **ReasonForge** is bound to a version-controlled artifact, statistical confidence interval, and explicit scope boundary.

---

## 1. Validated Empirical Claims (`v0.1`–`v0.3`)

| Claim ID | Exact Bounded Claim | Bound Artifact & Metric | Negative / Scope Boundary (Stated Upfront) |
| :--- | :--- | :--- | :--- |
| **C1 — Multi-Hop Collapse Without `<think>`** | On disjoint multi-hop tasks ($N=32$), stripping `<think>` (`Way 1: Action-Only /no_think`) drops `Qwen3-1.7B-4bit` `Pass@1` from `25.0%` (`8/32`) to **`9.4%` (`3/32`)**, scoring `0/8` on Code, MCP, and Math. | `experiments/registry/exp_20261203_fusion_v03.json` (`wilson_95_ci: [0.0324, 0.2422]`) | **Task-conditional:** On 1-hop / single-pass tasks (`exp_20261203_ablation_v02.json`, $N=40$), `Action-Only SFT` beat mandatory `<think>` (`82.5%` vs. `67.5%`). Always report `v0.2` and `v0.3` together—the finding is the **hop-depth crossover**, not universal `<think>` superiority. |
| **C2 — Failure-Inoculated Forward KV-Harness Efficiency & Loop Stability** | With `/no_think` forced on `Qwen3-32B-AWQ`, left-to-right KV-Harness Prompt-Baking (`Way 4`) matches Raw Exposed Teacher CoT (`Way 3`) accuracy (**`34.4%` vs. `34.4%`**, `11/32`) while cutting Student `<think>` words by **`3.1x` (`111.5w` vs. `342.2w`)** and eliminating greedy unclosed `<think>` loops (**`0/32` vs. `9/32` Raw CoT and `18/32` Base**). | `runs/fusion_v03/fusion_v03_results.json` (`way4_kv_harness_baked` vs. `way3_raw_teacher_cot`) | Standalone `Way 4` (`34.4%`) did not beat `Way 2` Post-Hoc Abduction (`40.6%`) on multi-join SQL (`2/8` vs. `5/8`), showing forward concise scaffolding alone can under-explore complex relational join permutations. |
| **C3 — 4-Gate Student-Weight Multi-Paradigm Fusion Lift** | Selecting $\arg\max_z \mathcal{U}_{\text{4-Gate}}(z; \theta_{\text{student}})$ across `{KV-Harness, Raw Teacher CoT, Contrastive Abduction}` (`Way 5`) achieves **`46.9%` (`15/32`)**—lifting `Pass@1` by **`+37.5%`** over `Action-Only` (`95%` boot CI `[+21.9%, +56.2%]`) and **`+21.9%`** over `Base` (`95%` boot CI `[+0.0%, +40.6%]`) with `0/32` unclosed `<think>` loops. | `experiments/registry/exp_20261203_fusion_v03.json` (`tournament_picks: {'kv_harness_baked': 9, 'raw_teacher_cot': 5, 'hidden_abduction': 1}`) | At $N=32$, the `+6.3%` margin over `Way 2` (`40.6%`) and `+12.5%` margin over `Way 3`/`Way 4` (`34.4%`) have overlapping binomial CIs (`[-9.4%, +34.4%]` vs. Raw CoT). Statistically indisputable pairwise separation requires $N_{\text{eval}} \ge 400$ (pre-registered in `PREREGISTRATION-V1-THESIS-SCALEUP.md`). |
| **C4 — 4-Gate Filtering Over Unfiltered Hindsight Rationalization** | On non-streaming `Qwen2.5-32B -> 3B` ($N=40$ unseen), Unfiltered Naive CoT (`Arm 2`) yielded `+0.0%` lift over Base (`62.5%`), whereas ReasonForge 4-Gate (`Arm 3`) achieved `67.5%` overall and `#1` on SQL (`80.0%` vs. `70.0%` Action-Only & `20.0%` Base). | `experiments/registry/exp_20261203_ablation_v02.json` | Forced `<think>` without `[MODE]: direct | deliberate` routing hurt already-mastered 1-hop MCP schemas (`10/10 -> 8/10`). |

---

## 2. Mandatory Prior-Art Attribution Rules (Never Claim as Ours)

1. **Prompt Erasure / Context Distillation** (stripping Teacher system prompts during Student training) belongs to **Snell et al. (2022, `arXiv:2209.15189`)**, **Mitra et al. / Orca 2 (2023, `arXiv:2311.11045`)**, and **Bhargava et al. (2024, `arXiv:2409.13697`)**. Cite them.
2. **Backward Trace Inversion & Hidden-Trace Elicitation** have concurrent 2026 formulations in **Zhang, Morris & Shmatikov (`arXiv:2603.07267`)** and **Lu et al. (`arXiv:2606.00642`, EMNLP 2026)**, while **Answer-Conditioned CoT Degradation (`arXiv:2607.14552`)** independently established why backward answer-leaking degrades distillation.
3. **Our exact priority claim** is the **causal synthesis**: *(i)* **Failure-Inoculated Forward KV-Cache Harnessing** conditioned on $(s_t, a_S^{\text{fail}})$ without gold-answer leakage (`AFR = 0%`), and *(ii)* **4-Gate Student-Weight Neural Tournament Fusion** unifying forward KV-harnessing, contrastive AST/SQL abduction, and native Teacher CoT.
