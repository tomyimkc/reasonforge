# ReasonForge：針對無串流思維鏈大型模型之「對比行為歸因」與自主演進框架

**[English](./README.md)** | **繁體中文** | **[ICML 2026 可重現性規範清單](./ICML_2026_REPRODUCIBILITY.md)** | **[Hugging Face 雙語實驗儀表板 (`hf_space/`)](./hf_space/index.html)**

> **不進行越獄（Jailbreak）或破解加密區塊，純粹透過可觀測之模型行為軌跡（程式碼 AST 結構差異、SQL 查詢語法、MCP 工具呼叫參數與執行回饋），逆向重構、因果驗證並蒸餾出高資訊增益之 `<think>` 推理鏈。**

---

## 核心研究動機

現今眾多雲端與開源大型語言模型僅回傳最終行動（程式碼修改、JSON 工具呼叫、SQL 查詢或結論），而不公開串流思維鏈（Chain-of-Thought, CoT）。若直接讓模型「看答案編理由（Naive Rationalization）」，極易產生**事後諸葛洩漏（Hindsight Leakage）**——導致小模型在微調後學會憑空捏造未見符號的「推理劇場（Reasoning Theater）」，在真實測試時全面崩潰。

**ReasonForge** 提出閉環式 **在策對比學徒學習（On-Policy Contrastive Apprenticeship）**：
1. **學生模型先行探索（On-Policy Rollouts）：** 學生模型已完全掌握之任務（`k/k` 通過）僅保留輕量重播樣本以防遺忘、跳過教師呼叫（節省約 70% 算力）；邊界任務（`1..k-1` 通過）導入 **Self-GRPO** 自我強化。
2. **對比行為歸因（Contrastive Behavioral Abduction）：** 僅在學生完全失敗（`0/k`）之盲點狀態 $s_t$ 呼叫大型開源教師模型，精確比對學生失敗行動 $a_S$ 與教師成功行動 $a_T$ 的結構差異（遮蔽未曾在題幹出現的新創符號），合成「修正橋接推理鏈」$\hat{z}_t^*$。
3. **四重神經網路因果驗證閘門（4-Gate Verification）：**
   - **閘門一（來源稽核與防洩漏）：** 攔截事後諸葛語句、`<think>` 內夾帶程式碼區塊、超過 28% 之五連詞照抄，以及未經假設鋪陳之未見符號偷渡。
   - **閘門二（學生模型資訊增益 $\Delta \log P$ 與對比邊際提升）：** 直接在**學生模型自身權重**上計算 Teacher-Forced 對數機率，確保 $\hat{z}_t^*$ 真實拉開 $a_T$ 相對於 $a_S$ 的生成機率且困惑度（Perplexity）符合學生容量。
   - **閘門三（盲測沙盒重播）：** 於隔離沙盒執行 Python 測試、SQLite 記憶體比對或 MCP JSON Schema 驗證。
   - **閘門四（反事實擾動忠實度檢驗）：** 將推導結論替換為等長反事實干擾項，驗證行動機率確實顯著下降，證明推理鏈具真實因果驅動力。
4. **無憾 LoRA 微調（LoRA Without Regret）：** 全層覆蓋所有 Attention 與 SwiGLU / MoE 線性投影層（`num_layers: -1`、`mask_prompt: true`、精確校準 `mlx-lm` 縮放倍率 `scale = alpha/rank = 2.0` 杜絕 FP16 溢位）。

---

## 前導實驗 Pilot v0.1 實測結果（依循 ICML 2026 紀錄規範）

* **教師節點（Teacher）：** `qwen2.5:32b-instruct`（32.8B，**零串流 `<think>` 輸出**），運行於 **NVIDIA DGX Spark (GB10, 128 GB)**
* **學生節點（Student）：** `mlx-community/Qwen2.5-1.5B-Instruct-4bit`（1.54B，參數量小 `21.9` 倍），運行於 **Apple M4 Max (48 GB, Metal MLX @ 924 tok/s)**

| 評測資料集 | 原始學生模型 `Pass@1` (95% Wilson CI) | 自主微調後 `Pass@1` (95% Wilson CI) | 成對提升幅度 | 自發生成 `<think>` 比例 |
| :--- | :--- | :--- | :--- | :--- |
| **多領域基準測試集 ($N=8$)** | `37.5%` `[13.7%, 69.4%]` (`3/8`) | **`62.5%`** `[30.6%, 86.3%]` (`5/8`) | `+25.0%` | `0/8` $\rightarrow$ **`6/8`** |
| **未見外部泛化測試集 ($N=4$)** | `25.0%` `[4.6%, 69.9%]` (`1/4`) | **`75.0%`** `[30.1%, 95.4%]` (`3/4`) | **`+50.0%`** | `0/4` $\rightarrow$ **`3/4`** |

> **科學誠信聲明：** Pilot `v0.1`（訓練相關集 $N=8$、完全未見泛化集 $N=4$）旨在驗證跨設備硬體之端到端因果機制；表中較寬之 95% Wilson 信賴區間如實反映前導樣本數規模。完整四組控制消融實驗（`v0.2`）與 `N >= 500` 公開權威榜單（`LiveCodeBench`、`BFCL v4`、`MATH-500`）擴展計畫請參閱 [ICML_2026_REPRODUCIBILITY.md](./ICML_2026_REPRODUCIBILITY.md)。
