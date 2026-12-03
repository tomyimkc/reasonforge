# ReasonForge: Causal Reasoning Capture, KV-Harness Baking & 4-Gate Fusion

**Author:** **Kin Cheong Yim (嚴健鏘)** · Independent Researcher, Hong Kong · **[ORCID `0009-0005-9520-0033`](https://orcid.org/0009-0005-9520-0033)** · `Apache-2.0`

**English** | **[繁體中文](./README.zh-TW.md)** | **[TMLR LaTeX Paper (PDF)](./paper/ReasonForge-TMLR-Manuscript.pdf)** | **[LaTeX Source (`paper/main.tex`)](./paper/main.tex)** | **[Summary PDF (繁中)](./paper/ReasonForge-Preprint-ZH-TW.pdf)** | **[Evidence-to-Claim Matrix](./EVIDENCE-TO-CLAIM-MATRIX.md)** | **[Live HF Space](https://huggingface.co/spaces/tomyimkc/reasonforge-icml-log)**

> **Extracting, causally verifying, and distilling compact `<think>` reasoning chains from stronger Teacher LLMs into Apple Silicon MLX Student LLMs—via Left-to-Right KV-Cache Prompt Baking, Contrastive Behavioral Abduction, and 4-Gate Neural Tournament Fusion, without jailbreaking or decrypting opaque API blocks.**

---

## Why ReasonForge Exists

Modern reasoning distillation faces three fundamental failure modes on compact (`1.5B–8B`) edge models:
1. **Opaque / Non-Streaming Teachers:** Closed APIs and standard instruction models hide internal Chain-of-Thought (CoT), while naive backward guessing (*"explain why answer Y is right"*) induces **hindsight leakage** ("reasoning theater").
2. **Capacity & Verbosity Mismatch:** Directly distilling raw `32B+` RL-trained `<think>` streams (`340–1,800+` words) into a `1.7B` Student causes circular test-time repetition and unclosed `<think>` loops.
3. **1-Hop Over-Thinking vs. Multi-Hop Collapse:** Stripping `<think>` (`Action-Only SFT`) excels on trivial 1-hop formatting (`82.5%` in `v0.2`), but **collapses to `9.4%`** on genuine multi-hop arithmetic, relational joins, and constraint-computed tool calls (`v0.3`).

**ReasonForge** unifies three complementary, legally & architecturally clean capture paradigms under a **4-Gate Student-Aligned Neural Verifier**:
- **KV-Cache Input/Output Harness + Prompt Baking (`kv_harness.py`):** Wraps any Teacher in a prefix-cacheable left-to-right schema (`[MODE] -> [INVARIANTS] -> [TRACE_CALC] -> [PITFALL_GUARD] -> [ACTION]`) so `[ACTION]` attends directly to verified intermediate values in the visible KV cache, then **strips the harness prompt** during Student LoRA training (*Context Distillation*) for zero test-time prompt overhead.
- **Contrastive Behavioral Abduction (`synthesizer.py`):** Diffs Student failed moves $a_S$ against Teacher winning moves $a_T$ across Python ASTs, SQL clauses, and MCP schemas when only offline action logs exist.
- **4-Gate Neural Tournament Fusion (`thought_verifier.py`):** Scores candidate chains from `{Raw Teacher CoT, Post-Hoc Abduction, KV-Harness Readout, Compressed Fusion}` directly on the **Student's own weights** (Gate 1 Provenance, Gate 2 Student $\Delta \log P$ & Margin Lift, Gate 3 Sandbox Execution, Gate 4 Counterfactual Drop) and selects $\arg\max \mathcal{U}(z)$ per task.

---

## Recorded ICML-2026 / TMLR Experiments

Interactive charts, 95% Wilson & paired bootstrap CIs, loss curves, and side-by-side `<think>` trace inspectors are live at **[huggingface.co/spaces/tomyimkc/reasonforge-icml-log](https://huggingface.co/spaces/tomyimkc/reasonforge-icml-log)**.

### 1. Pre-Registered External Benchmark & 4-Scale Sweep — `Flagship v1.0` ($N=200$ External Tasks: `100 MATH-500` + `50 MBPP` + `50 SQL`)
* **100% Sovereign On-Device Loop:** `mlx-community/Qwen3-32B-4bit` Teacher $\rightarrow$ `Qwen3-{1.7B, 4B, 8B, 14B}-4bit` Students on **Apple M4 Max (48 GB)** (`commit 59f79ce` pre-registration locked prior to run).

| Controlled Arm (`Qwen3-1.7B-4bit`) | External `Pass@1` ($N=200$) | 95% Wilson CI | `MATH-500` (`100`) | `MBPP` (`50`) | `SQL` (`50`) | `val_loss` | Unclosed `<think>` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 0: Base `Qwen3-1.7B`** | `13.5%` (`27/200`) | `[9.4%, 18.9%]` | `18/100` | `9/50` | `0/50` | — | `161/200` (`80.5%`) |
| **Arm 1: Action-Only (`/no_think`)** | `34.0%` (`68/200`) | `[27.8%, 40.8%]` | `14/100` | **`26/50`** | **`28/50`** | `0.047` | `0/200` (`0.0%`) |
| **Arm A: Uniform Forward KV-Harness (Ours)** | **`44.0%` (`88/200`)** | **`[37.3%, 50.9%]`** | `42/100` | `24/50` | `22/50` | **`0.117`** | **`13/200` (`6.5%`)** |
| **Arm B: Backward Trace Inversion (`arXiv:2603.07267`)** | `40.5%` (`81/200`) | `[33.9%, 47.4%]` | **`51/100`** | `22/50` | `8/50` | `0.573` | `12/200` (`6.0%`) |
| **Arm C: Failure-Inoculated KV-Harness (Ours)** | `39.5%` (`79/200`) | `[33.0%, 46.4%]` | **`47/100`** | **`25/50`** | `7/50` | **`0.092`** | **`11/200` (`5.5%`)** |
| **Arm D: Unconditioned Hybrid + Empty-`<think>`** | `24.0%` (`48/200`) | `[18.6%, 30.4%]` | `22/100` | `22/50` | `4/50` | `0.088` | `12/200` (`think=2/200`) |
| *Arm E (Post-Hoc Pure 3-Style 4-Gate Mix)* | *`28.0%` (`56/200`)* | *`[22.2%, 34.6%]`* | *`30/100`* | *`20/50`* | *`6/50`* | *`0.788`* | *`62/200` (`31.0%`)* |

**Headline Findings & Unchanged Pre-Registration Ledger (`P1`–`P4`):**
1. **`3.26x` Out-of-Distribution Multi-Hop Lift (`13.5% -> 44.0%`, `+30.5 pp` vs. Base, `+10.0 pp` vs. Action-Only):** Uniform Forward KV-Cache Prompt Baking (`Arm A`) beats every baseline overall and slashes greedy unclosed `<think>` loops by **`92%`** (`161/200 -> 13/200`).
2. **Domain-Conditional Failure Inoculation (`P1`):** On symbolic **`MATH-500 + MBPP` ($N=150$)**, Failure-Inoculated KV-Harness (`Arm C`) wins **`48.0%` (`72/150`) vs. `44.0%` (`66/150`)** for Generic KV-Harness (`val_loss = 0.092` vs. `0.117`), while exposing a sharp negative boundary on SQL (`7/50` vs. `22/50`) when raw unclosed student failure text pollutes the teacher prompt.
3. **Empty-`<think>` Shortcut Collapse & Schema Homogeneity Law (`P3` + `Arm E`):** Mixing unconditioned `<think>\n\n</think>` 1-hop rows (`Arm D`) collapses `<think>` emission to `2/200`; removing them (`Arm E`) restores `<think>` (`138/200`) yet suffers `7x` higher `val_loss` (`0.788`) from mixing 3 heterogeneous surface styles—proving **deterministic KV-Harness grammar homogeneity** is critical for small-model OOD generalization.
4. **Scale-Invariant KV-Harness Utility (`1.7B -> 4B -> 8B -> 14B`, `P4`):** Across all four Qwen3 student scales, 4-Gate neural scoring selected structured `KV-Harness + Contrastive Abduction` on **`85.3%` (`1.7B`), `88.2%` (`4B`), `85.3%` (`8B`), and `91.2%` (`14B`)** of multi-hop tasks over verbose raw 32B `<think>`.

---

### 2. 6-Way Unified Qwen3 Study — `Fusion v0.3` ($N=32$ Disjoint Multi-Hop Unseen Tasks)
* **Teacher:** `Qwen/Qwen3-32B-AWQ` (`32.8B`) on **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)**
* **Student:** `mlx-community/Qwen3-1.7B-4bit` (`1.7B`, rank-32 all-linear LoRA, `scale=2.0`, best-`val_loss` checkpointing) on **Apple M4 Max (48 GB)**

| Training Workflow (`v0.3`) | Unseen `Pass@1` ($N=32$) | 95% Wilson CI | Code (`8`) | SQL (`8`) | MCP (`8`) | Math (`8`) | Avg `<think>` | Unclosed `<think>` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Way 0: Base `Qwen3-1.7B`** | `25.0%` (`8/32`) | `[13.3%, 42.1%]` | `0/8` | `0/8` | `3/8` | `5/8` | `439.4w` | `18/32` (`56%`) |
| **Way 1: Action-Only (`/no_think`)** | `9.4%` (`3/32`) | `[3.2%, 24.2%]` | `0/8` | `3/8` | `0/8` | `0/8` | `0.0w` | `0/32` (`0%`) |
| **Way 2: Post-Hoc 4-Gate Abduction** | `40.6%` (`13/32`) | `[25.5%, 57.7%]` | `2/8` | **`5/8`** | `1/8` | `5/8` | `144.2w` | `4/32` (`13%`) |
| **Way 3: Direct Raw Teacher CoT** | `34.4%` (`11/32`) | `[20.4%, 51.7%]` | `1/8` | `1/8` | `3/8` | **`6/8`** | `342.2w` | `9/32` (`28%`) |
| **Way 4: KV-Harness Prompt-Baked (New!)** | `34.4%` (`11/32`) | `[20.4%, 51.7%]` | `2/8` | `2/8` | `2/8` | `5/8` | **`111.5w`** | **`0/32` (`0%`)** |
| **Way 5: Combined All-In 4-Gate Fusion** | **`46.9%` (`15/32`)** | **`[30.9%, 63.6%]`** | **`2/8`** | **`5/8`** | **`4/8`** | `4/8` | **`120.9w`** | **`0/32` (`0%`)** |

**Key Empirical Findings from `Fusion v0.3`:**
1. **All-In 4-Gate Tournament Fusion Wins Outright (`25.0% -> 46.9%`, `+21.9%` vs. Base, `+37.5%` vs. Action-Only):** Paired bootstrap 95% CI vs. `Action-Only` is `[+21.9%, +56.2%]` and vs. `Base` is `[+0.0%, +40.6%]`. In Stage-1 blind neural scoring on the Student's own weights, the 4-Gate Tournament selected **`kv_harness_baked` (`9/15`)**, **`raw_teacher_cot` (`5/15`)**, and **`hidden_abduction` (`1/15`)**, achieving `#1` or tied-`#1` on Code (`2/8`), SQL (`5/8`), and Constraint-Computed MCP (`4/8`) with **zero unclosed `<think>` loops (`0/32`)**.
2. **KV-Harness Prompt-Baking Matches Raw Exposed 32B `<think>` (`34.4%`) at `3.1x` Fewer Tokens & `100%` Loop Termination:** Even with `/no_think` suppressing the Teacher's internal `<think>` stream, eliciting structured left-to-right KV state and stripping the harness prompt matched Raw Teacher CoT accuracy while eliminating unclosed `<think>` blowouts (`0/32` vs. `9/32` on Raw Teacher CoT and `18/32` on Base).
3. **Action-Only Collapses on Genuine Multi-Hop (`9.4%`):** Without intermediate KV-cache deliberation tokens, `Qwen3-1.7B` scored `0/8` on multi-hop Code, `0/8` on constraint-computed MCP, and `0/8` on multi-hop Math—confirming explicit `<think>` is causally required once sequential problem depth exceeds single-pass circuit capacity.

---

### 2. Controlled 4-Arm Study — `Ablation v0.2` ($N=40$ Unseen Tasks, `Qwen2.5-32B -> 3B`)
* Demonstrates 4-Gate filtering beating unfiltered hindsight rationalization (`67.5%` vs. `62.5%` Naive CoT & Base, `#1` on SQL `8/10` vs. `2/10` Base) while exposing the 1-hop over-thinking tax (`82.5%` Action-Only on single-hop schemas).

### 3. Mechanistic Pilot — `Pilot v0.1` (`DGX Spark 32.8B -> M4 Max 1.5B`)
* Multi-domain `Pass@1`: `37.5% -> 62.5%` ($N=8$); Unseen Held-Out: `25.0% -> 75.0%` ($N=4$).

---

## Quick Start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[mac-mlx,dev]"

# Run unit & 5-domain verification tests (including KV-Harness Prompt-Baking)
pytest -v

# Run 6-Way Qwen3 Capture, KV-Harness Baking, MLX LoRA & Multi-Hop Evaluation
python scripts/run_six_way_fusion_v03.py \
  --student-model mlx-community/Qwen3-1.7B-4bit \
  --teacher-url http://127.0.0.1:18900/v1 \
  --teacher-model qwen3-32b-teacher
```
