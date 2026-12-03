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

## Pilot v0.1 Results (Recorded Under ICML-2026 Protocol)

* **Teacher Node:** `qwen2.5:32b-instruct` (32.8B, **zero streaming `<think>` tokens**) on **NVIDIA DGX Spark (GB10, 128 GB)**
* **Student Node:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (1.54B, `21.9x` smaller) on **Apple M4 Max (48 GB, Metal MLX @ 924 tok/s)**

| Evaluation Split | Base Student `Pass@1` (95% Wilson CI) | Self-Tuned `Pass@1` (95% Wilson CI) | Paired Lift | Spontaneous `<think>` Rate |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Domain Round Suite ($N=8$)** | `37.5%` `[13.7%, 69.4%]` (`3/8`) | **`62.5%`** `[30.6%, 86.3%]` (`5/8`) | `+25.0%` | `0/8` $\rightarrow$ **`6/8`** |
| **Unseen Held-Out Suite ($N=4$)** | `25.0%` `[4.6%, 69.9%]` (`1/4`) | **`75.0%`** `[30.1%, 95.4%]` (`3/4`) | **`+50.0%`** | `0/4` $\rightarrow$ **`3/4`** |

> **Scientific Transparency Note:** Pilot `v0.1` ($N=8$ in-domain, $N=4$ unseen held-out) validates the **end-to-end mechanism** on real cross-device hardware; wide 95% Wilson CIs reflect the small pilot sample size. See [ICML_2026_REPRODUCIBILITY.md](./ICML_2026_REPRODUCIBILITY.md) for the full 4-way ablation (`v0.2`) and `N >= 500` public benchmark (`LiveCodeBench`, `BFCL v4`, `MATH-500`) roadmap (`v1.0`).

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
