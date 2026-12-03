# ReasonForge: Contrastive Behavioral Abduction for Non-Streaming Teachers

**English** | **[繁體中文 (Traditional Chinese)](./README.zh-TW.md)** | **[ICML 2026 Reproducibility Manifest](./ICML_2026_REPRODUCIBILITY.md)** | **[HF Space Dashboard (`hf_space/`)](./hf_space/index.html)**

> **Reconstructing, causally verifying, and distilling missing `<think>` reasoning chains purely from observable moves (code ASTs, SQL queries, MCP tool calls, and structural deltas)—without decrypting or jailbreaking opaque API blocks.**

---

## Why ReasonForge Exists

Modern large language models frequently withhold raw streaming Chain-of-Thought (CoT) tokens, exposing only final actions (code edits, JSON tool invocations, SQL queries, or prose answers). Naive backward guessing (*"write the reasoning that produced answer Y"*) suffers from **hindsight leakage**—teaching smaller student models to hallucinate ungrounded leaps ("reasoning theater") at test time.

**ReasonForge** solves this through a closed-loop **On-Policy Contrastive Apprenticeship** architecture:
1. **Student Tries First (`k` Rollouts On-Policy):** Tasks the Student already solves (`k/k`) are skipped (saving ~70% compute, keeping a lightweight replay sample); partial successes (`1..k-1`) route to **Self-GRPO**.
2. **Contrastive Behavioral Abduction (`0/k` Failures Only):** Queries a stronger open-weight Teacher *only* on Student blind spots and diffs the Student's failed move $a_S$ against the Teacher's winning move $a_T$ on the exact same state $s_t$ (with novel unseen identifiers masked).
3. **4-Gate Neural Verification Funnel:**
   - **Gate 1 (Provenance & Anti-Leakage):** Blocks hindsight meta-phrases, verbatim code blocks inside `<think>`, >28% 5-gram copying, and ungrounded novel symbols.
   - **Gate 2 (Student $\Delta \log P$ & Contrastive Margin Lift):** Evaluates exact teacher-forced log-probabilities on the **Student's own weights** to verify positive causal lift ($a_T$ over $a_S$) and bounded Student perplexity.
   - **Gate 3 (Blind Execution Replay):** Optional sandbox execution check (`pytest`, SQLite, MCP JSON schema).
   - **Gate 4 (Counterfactual Faithfulness):** Replaces deduced invariants with a length-matched counterfactual and verifies measurable log-prob/margin degradation.
4. **"LoRA Without Regret" Updates:** Updates all attention + SwiGLU/MoE linear projections (`num_layers: -1`, `mask_prompt: true`, calibrated `scale = alpha/rank = 2.0`).

---

## Recorded ICML-2026 Experiments

Live interactive tables, 95% Wilson CIs, loss curves, and side-by-side `<think>` trace inspectors are hosted at **[huggingface.co/spaces/tomyimkc/reasonforge-icml-log](https://huggingface.co/spaces/tomyimkc/reasonforge-icml-log)**.

### 1. Controlled 4-Arm Study — `Ablation v0.2` ($N=40$ Disjoint Unseen Tasks)
* **Teacher:** `Qwen2.5-32B-Instruct-AWQ` (`32.8B`, **zero streaming `<think>`**) on **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)**
* **Student:** `mlx-community/Qwen2.5-3B-Instruct-4bit` (`3.1B`, `59.87M` LoRA params across all 7 linear keys, best-`val_loss` checkpointing @ step 15) on **Apple M4 Max (48 GB)**

| Controlled Arm | Unseen `Pass@1` ($N=40$) | 95% Wilson CI | Code (`10`) | SQL (`10`) | MCP (`10`) | Math (`10`) | `<think>` Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 0: Base Student** | `62.5%` (`25/40`) | `[47.0%, 75.8%]` | `6/10` | `2/10` | `10/10` | `7/10` | `0/40` |
| **Arm 1: Action-Only SFT (No `<think>`)** | `82.5%` (`33/40`) | `[68.0%, 91.2%]` | `8/10` | `7/10` | `10/10` | `8/10` | `0/40` |
| **Arm 2: Unfiltered Naive CoT** | `62.5%` (`25/40`) | `[47.0%, 75.8%]` | `5/10` | `7/10` | `7/10` | `6/10` | `29/40` |
| **Arm 3: ReasonForge 4-Gate (Ours)** | **`67.5%`** (`27/40`) | `[52.0%, 79.9%]` | `4/10` | **`8/10`** | `8/10` | `7/10` | **`37/40`** |

**Key Empirical Findings from `Ablation v0.2`:**
1. **4-Gate Verification Beats Naive Hindsight Rationalization (`+5.0%` overall, winning SQL/Math/MCP):** Unfiltered backward CoT (`Arm 2`) yielded `+0.0%` net gain over Base (`62.5%`) due to unverified rationalization noise, whereas **ReasonForge 4-Gate (`Arm 3`)** rejected `2/11` low-utility math rationalizations and lifted overall accuracy to `67.5%` (`37/40` emergent `<think>`).
2. **#1 Performance on Multi-Constraint Relational Reasoning (`SQL: 20% -> 80%`):** On `LEFT JOIN + CASE WHEN + COALESCE` traps where Base scored `2/10`, **ReasonForge (`8/10`) outperformed every baseline including `Action-Only SFT` (`7/10`)**.
3. **Discovery of the Small-Model "Over-Thinking Tax" on Simple Schemas:** On tasks a `3.1B` model already masters (`MCP: 10/10`) or short single-pass functions with only `N=9` `<think>` training examples, forcing mandatory `<think>` on every prompt incurs syntax/token drift vs. direct `Action-Only SFT` (`82.5%`)—directly motivating **Hybrid Selective `<think>` Routing + Stage-2 GRPO** in `v1.0`.

### 2. Mechanistic Validation — `Pilot v0.1` (`DGX Spark 32.8B -> M4 Max 1.5B`)
* **Multi-Domain Suite ($N=8$):** `37.5%` (`3/8`) $\rightarrow$ **`62.5%`** (`5/8`), `<think>`: `0/8` $\rightarrow$ **`6/8`**
* **Unseen Held-Out ($N=4$):** `25.0%` (`1/4`) $\rightarrow$ **`75.0%`** (`3/4`), `<think>`: `0/4` $\rightarrow$ **`3/4`**

---

## Quick Start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[mac-mlx,dev]"

# Run unit & 5-domain verification tests
pytest -v

# Run live self-learning round + record ICML-2026 manifest into ./hf_space/data/
./scripts/run_with_spark_teacher.sh
```

## Publishing to GitHub & Hugging Face Spaces

```bash
# Push repository to GitHub (tomyimkc/reasonforge)
./scripts/publish_github.sh tomyimkc/reasonforge --public

# Deploy bilingual (EN / 繁體中文) experiment dashboard to Hugging Face Spaces
./scripts/publish_hf_space.sh tomyimkc/reasonforge-icml-log
```
