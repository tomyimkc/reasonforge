/* Bilingual (English / 繁體中文) ICML-2026 Multi-Experiment, 4-Arm & 6-Way Fusion Viewer */

let currentLang = "en";
let activeTab = "results";

const I18N = {
  en: {
    venueTag: "ICML-2026 Reproducibility Protocol · Open Lab Log",
    mainTitle: "ReasonForge: Causal Reasoning Capture, KV-Harness Baking & Fusion",
    mainSubtitle:
      "Comparing Post-Hoc Abduction, Raw Teacher CoT, Left-to-Right KV-Cache Input/Output Harness Baking, and 4-Gate Neural Tournament Fusion into Apple Silicon MLX Students.",
    tabResults: "1. Multi-Arm Leaderboard & 95% CIs",
    tabTraces: "2. 4-Gate & KV-Harness Trace Inspector",
    tabMethod: "3. Method & Competitive Strategy",
    tabRepro: "4. ICML Reproducibility Manifest",
    kpiHeldout: "Unseen Held-Out Pass@1",
    kpiLift: "Paired Lift vs. Base",
    kpiGates: "4-Gate Verified Traces",
    kpiModel: "Teacher -> Student Scale",
    ablationTableTitle: "Controlled ICML Ablation Study (Identical LoRA Rank, LR & Best-Val Checkpointing)",
    ciChartTitle: "Greedy Pass@1 with Exact 95% Wilson Confidence Intervals",
    lossChartTitle: "Apple Silicon MLX All-Linear LoRA Loss Curve (rank=32, scale=2.0)",
    heldoutTableTitle: "Unseen Out-of-Sample Generalization Tasks (Zero Training Overlap)",
    indomainTableTitle: "Multi-Domain Apprenticeship Suite Breakdown",
    thTask: "Task ID",
    thDomain: "Domain",
    thBase: "Base",
    thActSft: "Action-Only",
    thNaiveCot: "Naive CoT",
    thPostHoc: "Post-Hoc Abduct",
    thRawCot: "Raw CoT",
    thKvBaked: "KV-Baked",
    thFusion: "All-In Fusion",
    thTuned: "ReasonForge",
    thThink: "Emergent <think>",
    traceSelectLabel: "Inspect Verified Abduction & KV-Harness Trace:",
    lblPrompt: "Task State Prompt (s_t)",
    lblStudentFail: "Student Base Attempt (a_S)",
    lblReconstructedThink: "4-Gate Tournament Winner & Multi-Paradigm <think> Comparison (z*)",
    lblTeacherWin: "32.8B Teacher Verified Action (a_T)",
    yamlTitle: "Exact MLX 'LoRA Without Regret' Configuration YAML",
    methodHtml: `
      <h2>Three Complementary Reasoning Capture Paradigms + 4-Gate Fusion</h2>
      <p>Without jailbreaking or decrypting hidden API blocks, ReasonForge unifies three principled ways to extract and align reasoning chains:</p>
      <ol>
        <li><strong>KV-Cache Input/Output Harness + Prompt Baking (Way 4):</strong> Because causal Transformer attention runs strictly left-to-right, wrapping any Teacher in a prefix-cacheable schema (<code>[MODE] &rarr; [INVARIANTS] &rarr; [TRACE_CALC] &rarr; [PITFALL_GUARD] &rarr; [ACTION]</code>) forces intermediate computation into the visible KV cache <em>before</em> action emission. During Student training, we strip the harness prompt (<em>Context Distillation / Prompt Baking</em>) so the Student internalizes native <code>&lt;think&gt;</code> chains with zero runtime prompt overhead.</li>
        <li><strong>Contrastive Behavioral Abduction (Way 2):</strong> When only final Teacher actions <code>a_T</code> are logged offline, ReasonForge diffs <code>a_S</code> vs. <code>a_T</code> across Python ASTs, SQL clauses, and MCP schemas to reconstruct compact causal bridges.</li>
        <li><strong>4-Gate Neural Tournament Fusion (Way 5):</strong> Evaluates candidates across <code>{Raw Teacher CoT, Post-Hoc Abduction, KV-Harness Readout, Capacity-Compressed Fusion}</code> directly on the Student's own weights:
          <ul>
            <li><strong>Gate 1 (Provenance):</strong> Blocks meta-hindsight, code fences in <code>&lt;think&gt;</code>, &gt;28% 5-gram copy, and ungrounded identifiers.</li>
            <li><strong>Gate 2 (Student &Delta;log P &amp; Margin Lift):</strong> Selects the reasoning chain maximizing conditional probability lift toward <code>a_T</code> over <code>a_S</code> per token budget.</li>
            <li><strong>Gate 3 (Sandbox Replay):</strong> Subprocess Python tests, in-memory SQLite execution, MCP JSON schema, and exact math verification.</li>
            <li><strong>Gate 4 (Counterfactual Drop):</strong> Corrupts deduced invariants to verify causal faithfulness.</li>
          </ul>
        </li>
      </ol>`,
    roadmapHtml: `
      <h2>Experimental Progression & Scaling Roadmap</h2>
      <table>
        <thead><tr><th>Stage</th><th>Target Scale</th><th>Key Deliverable</th><th>Status</th></tr></thead>
        <tbody>
          <tr><td><strong>Pilot v0.1</strong></td><td><code>1.5B</code> &larr; <code>32.8B</code></td><td>End-to-end 4-Gate + MLX LoRA validation (<code>25% &rarr; 75%</code> unseen, N=4)</td><td><span class="badge badge-pass">COMPLETED</span></td></tr>
          <tr><td><strong>Ablation v0.2</strong></td><td><code>3.1B</code> &larr; <code>32.8B</code></td><td>4-arm controlled ablation across N=40 unseen tasks (exposing 1-hop over-thinking tax vs. SQL lift)</td><td><span class="badge badge-pass">COMPLETED</span></td></tr>
          <tr><td><strong>Fusion v0.3</strong></td><td><code>Qwen3-1.7B</code> &larr; <code>Qwen3-32B</code></td><td>6-Way modern Qwen3 study adding KV-Cache Harness Prompt-Baking &amp; All-In Tournament Fusion (N=32 multi-hop)</td><td><span class="badge badge-pass">COMPLETED</span></td></tr>
          <tr><td><strong>Flagship v1.0</strong></td><td><code>Qwen3-14B</code> &amp; <code>30B-A3B</code></td><td>1,000 verified traces (<em>LIMO/s1K</em> law) + RTX PRO 6000 GRPO + Best-of-4 Verifier on <code>LiveCodeBench</code>, <code>BFCL v4</code>, <code>MATH-500</code></td><td><span class="badge badge-warn">NEXT</span></td></tr>
        </tbody>
      </table>`
  },
  zh_tw: {
    venueTag: "ICML-2026 可重現性實驗規範 · 開放研究紀錄",
    mainTitle: "ReasonForge：因果推理擷取、KV-Cache 提示烘烤與多路融合",
    mainSubtitle:
      "不破解加密區塊，系統化對照事後行為歸因、原生教師 CoT、由左至右 KV-Cache 輸入/輸出提示烘烤（Prompt Baking）與四重神經網路錦標賽融合。",
    tabResults: "1. 多組控制排行榜與信賴區間",
    tabTraces: "2. 四重驗證與 KV-Harness 軌跡檢視器",
    tabMethod: "3. 核心方法與公開榜單競爭策略",
    tabRepro: "4. ICML 2026 可重現性雜湊清單",
    kpiHeldout: "未見外部測試集 Pass@1",
    kpiLift: "成對提升幅度（對比基線）",
    kpiGates: "四重驗證收錄軌跡數",
    kpiModel: "教師 -> 學生模型規模",
    ablationTableTitle: "ICML 嚴格控制消融實驗（相同題庫、LoRA 秩、學習率與最佳驗證損失選點）",
    ciChartTitle: "Greedy Pass@1 與精確 95% Wilson 信賴區間",
    lossChartTitle: "Apple Silicon MLX 全線性層 LoRA 損失曲線 (rank=32, scale=2.0)",
    heldoutTableTitle: "完全未見之外部泛化測試集逐題對照（零訓練重疊）",
    indomainTableTitle: "多領域學徒訓練基準集逐題表現",
    thTask: "任務編號",
    thDomain: "領域",
    thBase: "原始模型",
    thActSft: "純行動",
    thNaiveCot: "未過濾 CoT",
    thPostHoc: "事後歸因",
    thRawCot: "原生 CoT",
    thKvBaked: "KV 烘烤",
    thFusion: "全融合",
    thTuned: "ReasonForge",
    thThink: "自發 <think>",
    traceSelectLabel: "選擇通過四重驗證與 KV-Harness 對照之推理軌跡：",
    lblPrompt: "任務當下狀態提示詞 (s_t)",
    lblStudentFail: "學生模型基礎嘗試 (a_S)",
    lblReconstructedThink: "四重驗證錦標賽勝出推理鏈與多範式對照 (z*)",
    lblTeacherWin: "32.8B 教師模型已驗證正確行動 (a_T)",
    yamlTitle: "精確 MLX「無憾 LoRA (LoRA Without Regret)」設定檔",
    methodHtml: `
      <h2>三大推理鏈擷取範式與四重神經網路錦標賽融合</h2>
      <p>在不破解封閉 API 加密區塊的前提下，ReasonForge 整合三種互補的因果推理擷取機制：</p>
      <ol>
        <li><strong>KV-Cache 輸入/輸出提示支架與提示烘烤（Way 4）：</strong> 利用因果 Transformer 由左至右單向注意力特性，透過結構化輸入支架強制教師在輸出 <code>[ACTION]</code> 前先依序寫出 <code>[MODE] &rarr; [INVARIANTS] &rarr; [TRACE_CALC] &rarr; [PITFALL_GUARD]</code> 至可見 KV 快取；微調學生時則完全移除支架提示詞（<em>Prompt Baking / Context Distillation</em>），達成推論零額外 Token 負擔。</li>
        <li><strong>對比行為歸因（Way 2）：</strong> 當僅有離線最終行動紀錄時，比對 <code>a_S</code> 與 <code>a_T</code> 之 Python AST、SQL 子句與 MCP Schema 差異以逆向重構橋接推理。</li>
        <li><strong>四重神經網路錦標賽融合（Way 5）：</strong> 直接在學生模型自身權重上對 <code>{原生教師 CoT, 事後歸因, KV-Harness 輸出, 容量對齊壓縮融合}</code> 進行評選：
          <ul>
            <li><strong>閘門一（來源防洩漏）：</strong> 阻擋事後諸葛語句、程式碼混入 <code>&lt;think&gt;</code>、超過 28% 五連詞照抄與未見符號偷渡。</li>
            <li><strong>閘門二（學生 &Delta;log P 與對比邊際提升）：</strong> 選出單位 Token 最能拉升學生對正確行動 <code>a_T</code> 條件機率之推理鏈。</li>
            <li><strong>閘門三（沙盒盲測重播）：</strong> 隔離執行 Python 測試、記憶體內 SQLite 比對與 MCP JSON Schema 驗證。</li>
            <li><strong>閘門四（反事實擾動檢驗）：</strong> 以反事實結論替換推導步驟，驗證因果忠實度。</li>
          </ul>
        </li>
      </ol>`,
    roadmapHtml: `
      <h2>實驗演進與挑戰 70B+ 模型路線圖</h2>
      <table>
        <thead><tr><th>階段</th><th>模型規模</th><th>核心驗證指標</th><th>狀態</th></tr></thead>
        <tbody>
          <tr><td><strong>Pilot v0.1</strong></td><td><code>1.5B</code> &larr; <code>32.8B</code></td><td>跨設備端到端四重驗證 + MLX LoRA 實證（未見集 <code>25% &rarr; 75%</code>, N=4）</td><td><span class="badge badge-pass">已完成</span></td></tr>
          <tr><td><strong>Ablation v0.2</strong></td><td><code>3.1B</code> &larr; <code>32.8B</code></td><td>四組嚴格控制消融實驗（N=40 未見題庫，揭示單步任務過度思考稅與 SQL 提升）</td><td><span class="badge badge-pass">已完成</span></td></tr>
          <tr><td><strong>Fusion v0.3</strong></td><td><code>Qwen3-1.7B</code> &larr; <code>Qwen3-32B</code></td><td>六路現代 Qwen3 對照：新增 KV-Cache 提示烘烤與全融合錦標賽（N=32 多步推理）</td><td><span class="badge badge-pass">已完成</span></td></tr>
          <tr><td><strong>Flagship v1.0</strong></td><td><code>Qwen3-14B</code> &amp; <code>30B-A3B</code></td><td>1,000 筆嚴選軌跡（<em>LIMO/s1K</em> 定律）+ RTX PRO 6000 GRPO + Best-of-4 驗證器挑戰公開榜單</td><td><span class="badge badge-warn">下一階段</span></td></tr>
        </tbody>
      </table>`
  }
};

function getExperimentsList() {
  const payload = window.REASONFORGE_DATA || { experiments: [] };
  return [...payload.experiments].reverse();
}

function populateExpSelector() {
  const exps = getExperimentsList();
  const sel = document.getElementById("expSelect");
  const prev = sel.value;
  sel.innerHTML = exps
    .map((e, i) => `<option value="${i}">${e.title[currentLang] || e.experiment_id}</option>`)
    .join("");
  if (prev && parseInt(prev, 10) < exps.length) {
    sel.value = prev;
  } else {
    sel.value = "0";
  }
}

function getActiveExp() {
  const exps = getExperimentsList();
  const idx = parseInt(document.getElementById("expSelect").value || "0", 10);
  return exps[idx] || exps[0] || null;
}

function setLang(lang) {
  currentLang = lang;
  document.getElementById("btnEn").classList.toggle("active", lang === "en");
  document.getElementById("btnZh").classList.toggle("active", lang === "zh_tw");
  populateExpSelector();
  renderAll();
}

function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${tab}`);
  });
}

function renderCiSvg(exp) {
  const t = I18N[currentLang];
  let rows = [];
  if (exp.flagship_v10) {
    const a = exp.flagship_v10.external_200_arms;
    rows = [
      { label: currentLang === "en" ? "Arm 0: Base Qwen3-1.7B" : "組別 0：原始 Qwen3-1.7B", rate: a.arm0_base.pass_rate, ci: a.arm0_base.wilson_95_ci, color: "#94a3b8" },
      { label: currentLang === "en" ? "Arm 1: Action-Only (/no_think)" : "組別 1：純行動無思考", rate: a.arm1_action_only.pass_rate, ci: a.arm1_action_only.wilson_95_ci, color: "#64748b" },
      { label: currentLang === "en" ? "Arm A: Orca-2 Generic" : "組別 A：通用 Orca-2 抹除", rate: a.armA_orca2_generic.pass_rate, ci: a.armA_orca2_generic.wilson_95_ci, color: "#2563eb" },
      { label: currentLang === "en" ? "Arm B: Backward Trace Inv" : "組別 B：逆向軌跡反演", rate: a.armB_backward_trace_inv.pass_rate, ci: a.armB_backward_trace_inv.wilson_95_ci, color: "#d97706" },
      { label: currentLang === "en" ? "Arm C: KV-Inoculated (Ours)" : "組別 C：失敗免疫 KV 烘烤", rate: a.armC_kv_inoculated.pass_rate, ci: a.armC_kv_inoculated.wilson_95_ci, color: "#0d9488" },
      { label: currentLang === "en" ? "Arm D: Hybrid 4-Gate Fusion" : "組別 D：混合四重驗證融合", rate: a.armD_hybrid_4gate_fusion.pass_rate, ci: a.armD_hybrid_4gate_fusion.wilson_95_ci, color: "#15803d" }
    ];
  } else if (exp.six_way_fusion) {
    const w = exp.six_way_fusion.ways;
    rows = [
      { label: currentLang === "en" ? "Way 0: Base Qwen3-1.7B" : "路徑 0：原始 Qwen3-1.7B", rate: w.way0_base.pass_rate, ci: w.way0_base.wilson_95_ci, color: "#94a3b8" },
      { label: currentLang === "en" ? "Way 1: Action-Only (/no_think)" : "路徑 1：純行動無思考", rate: w.way1_action_only.pass_rate, ci: w.way1_action_only.wilson_95_ci, color: "#64748b" },
      { label: currentLang === "en" ? "Way 2: Post-Hoc Abduction" : "路徑 2：事後行為歸因", rate: w.way2_hidden_cot_abduction.pass_rate, ci: w.way2_hidden_cot_abduction.wilson_95_ci, color: "#2563eb" },
      { label: currentLang === "en" ? "Way 3: Raw Teacher CoT" : "路徑 3：原生教師 CoT", rate: w.way3_raw_teacher_cot.pass_rate, ci: w.way3_raw_teacher_cot.wilson_95_ci, color: "#7c3aed" },
      { label: currentLang === "en" ? "Way 4: KV-Harness Baked" : "路徑 4：KV-Harness 烘烤", rate: w.way4_kv_harness_baked.pass_rate, ci: w.way4_kv_harness_baked.wilson_95_ci, color: "#0d9488" },
      { label: currentLang === "en" ? "Way 5: Combined All-In Fusion" : "路徑 5：全融合錦標賽", rate: w.way5_combined_all_fusion.pass_rate, ci: w.way5_combined_all_fusion.wilson_95_ci, color: "#15803d" }
    ];
  } else if (exp.five_way_fusion) {
    const w = exp.five_way_fusion.ways;
    rows = [
      { label: currentLang === "en" ? "Way 0: Base Qwen3-1.7B" : "路徑 0：原始 Qwen3-1.7B", rate: w.way0_base.pass_rate, ci: w.way0_base.wilson_95_ci, color: "#94a3b8" },
      { label: currentLang === "en" ? "Way 1: Action-Only (/no_think)" : "路徑 1：純行動無思考", rate: w.way1_action_only.pass_rate, ci: w.way1_action_only.wilson_95_ci, color: "#64748b" },
      { label: currentLang === "en" ? "Way 2: Hidden-CoT Abduction" : "路徑 2：隱藏 CoT 逆向歸因", rate: w.way2_hidden_cot_abduction.pass_rate, ci: w.way2_hidden_cot_abduction.wilson_95_ci, color: "#2563eb" },
      { label: currentLang === "en" ? "Way 3: Raw Teacher CoT" : "路徑 3：原生教師 CoT", rate: w.way3_raw_teacher_cot.pass_rate, ci: w.way3_raw_teacher_cot.wilson_95_ci, color: "#7c3aed" },
      { label: currentLang === "en" ? "Way 4: Combined Fusion" : "路徑 4：混合錦標賽融合", rate: w.way4_combined_fusion.pass_rate, ci: w.way4_combined_fusion.wilson_95_ci, color: "#15803d" }
    ];
  } else if (exp.four_arm_ablation) {
    const a = exp.four_arm_ablation.arms;
    rows = [
      { label: currentLang === "en" ? "Arm 0: Base Student" : "組別 0：原始模型", rate: a.arm0_base.pass_rate, ci: a.arm0_base.wilson_95_ci, color: "#94a3b8" },
      { label: currentLang === "en" ? "Arm 1: Action-Only SFT" : "組別 1：純行動 SFT", rate: a.arm1_action_only_sft.pass_rate, ci: a.arm1_action_only_sft.wilson_95_ci, color: "#64748b" },
      { label: currentLang === "en" ? "Arm 2: Naive CoT" : "組別 2：未過濾 CoT", rate: a.arm2_naive_unfiltered_cot.pass_rate, ci: a.arm2_naive_unfiltered_cot.wilson_95_ci, color: "#d97706" },
      { label: currentLang === "en" ? "Arm 3: ReasonForge (Ours)" : "組別 3：ReasonForge", rate: a.arm3_reasonforge_4gate.pass_rate, ci: a.arm3_reasonforge_4gate.wilson_95_ci, color: "#15803d" }
    ];
  } else {
    const inDom = exp.evaluations.in_domain_suite;
    const held = exp.evaluations.unseen_heldout_suite;
    rows = [
      { label: currentLang === "en" ? "Unseen Held-Out (Base)" : "未見測試集 (微調前)", rate: held.base.pass_rate, ci: held.base.wilson_95_ci, color: "#94a3b8" },
      { label: currentLang === "en" ? "Unseen Held-Out (Tuned)" : "未見測試集 (微調後)", rate: held.tuned.pass_rate, ci: held.tuned.wilson_95_ci, color: "#15803d" },
      { label: currentLang === "en" ? "8-Task Suite (Base)" : "多領域集 (微調前)", rate: inDom.base.pass_rate, ci: inDom.base.wilson_95_ci, color: "#94a3b8" },
      { label: currentLang === "en" ? "8-Task Suite (Tuned)" : "多領域集 (微調後)", rate: inDom.tuned.pass_rate, ci: inDom.tuned.wilson_95_ci, color: "#1d4ed8" }
    ];
  }
  const w = 500, h = 48 + rows.length * 38, left = 200, right = 470;
  const scaleX = (v) => left + v * (right - left);
  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img" aria-label="${t.ciChartTitle}">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const x = scaleX(tick);
    svg += `<line x1="${x}" y1="18" x2="${x}" y2="${h - 28}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${x}" y="${h - 10}" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(tick * 100)}%</text>`;
  });
  rows.forEach((r, idx) => {
    const y = 36 + idx * 38;
    const bx = scaleX(r.rate);
    const x1 = scaleX(r.ci[0]);
    const x2 = scaleX(r.ci[1]);
    svg += `<text x="${left - 10}" y="${y + 4}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">${r.label}</text>`;
    svg += `<rect x="${left}" y="${y - 9}" width="${Math.max(2, bx - left)}" height="18" rx="4" fill="${r.color}" opacity="0.88"/>`;
    svg += `<line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="#0f172a" stroke-width="2"/>`;
    svg += `<line x1="${x1}" y1="${y - 5}" x2="${x1}" y2="${y + 5}" stroke="#0f172a" stroke-width="2"/>`;
    svg += `<line x1="${x2}" y1="${y - 5}" x2="${x2}" y2="${y + 5}" stroke="#0f172a" stroke-width="2"/>`;
    svg += `<circle cx="${bx}" cy="${y}" r="4" fill="#0f172a"/>`;
  });
  svg += `</svg>`;
  return svg;
}

function renderLossSvg(curve) {
  if (!curve || !curve.length) return "<p>No curve logged.</p>";
  const w = 480, h = 215, padL = 48, padR = 24, padT = 20, padB = 32;
  const maxIter = Math.max(...curve.map((p) => p.iter), 10);
  const allVals = curve.flatMap((p) => [p.train_loss, p.val_loss]).filter((v) => v !== undefined);
  const maxLoss = Math.max(...allVals, 0.5) * 1.1;
  const sx = (it) => padL + (it / maxIter) * (w - padL - padR);
  const sy = (loss) => padT + (1 - Math.min(loss, maxLoss) / maxLoss) * (h - padT - padB);

  const trainPts = curve.filter((p) => p.train_loss !== undefined);
  const valPts = curve.filter((p) => p.val_loss !== undefined);
  const polyTrain = trainPts.map((p) => `${sx(p.iter)},${sy(p.train_loss)}`).join(" ");
  const polyVal = valPts.map((p) => `${sx(p.iter)},${sy(p.val_loss)}`).join(" ");

  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="215">`;
  [0, 0.33, 0.66, 1.0].forEach((frac) => {
    const v = frac * maxLoss;
    const y = sy(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${v.toFixed(2)}</text>`;
  });
  svg += `<polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="${polyTrain}"/>`;
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.5" stroke-dasharray="5,4" points="${polyVal}"/>`;
  trainPts.forEach((p) => {
    svg += `<circle cx="${sx(p.iter)}" cy="${sy(p.train_loss)}" r="3.5" fill="#1d4ed8"/>`;
  });
  valPts.forEach((p) => {
    svg += `<circle cx="${sx(p.iter)}" cy="${sy(p.val_loss)}" r="4.5" fill="#15803d"/>`;
  });
  svg += `<text x="${w - padR}" y="30" text-anchor="end" font-size="11.5" font-weight="600" fill="#1d4ed8">— Train Loss</text>`;
  svg += `<text x="${w - padR}" y="46" text-anchor="end" font-size="11.5" font-weight="600" fill="#15803d">-- Val Loss (Best-Val Selected)</text>`;
  svg += `</svg>`;
  return svg;
}

function renderAblationTable(exp, t) {
  const abCard = document.getElementById("ablationCard");
  if (exp.flagship_v10) {
    abCard.style.display = "block";
    document.getElementById("ablationTableTitle").textContent =
      currentLang === "en"
        ? "Flagship v1.0 (Pre-Registered): External Benchmark Suite (N=200: 100 MATH-500, 50 MBPP, 50 SQL) & P1-P4 Ledger"
        : "旗艦預註冊實驗 v1.0：外部權威基準集（N=200：100 MATH-500、50 MBPP、50 SQL）與 P1-P4 檢驗帳本";
    const a = exp.flagship_v10.external_200_arms;
    const led = exp.flagship_v10.preregistration_ledger;
    const maxR = Math.max(
      a.arm0_base.pass_rate,
      a.arm1_action_only.pass_rate,
      a.armA_orca2_generic.pass_rate,
      a.armB_backward_trace_inv.pass_rate,
      a.armC_kv_inoculated.pass_rate,
      a.armD_hybrid_4gate_fusion.pass_rate
    );
    const rows = [
      ["Arm 0: Base Qwen3-1.7B", "組別 0：原始 Qwen3-1.7B", a.arm0_base],
      ["Arm 1: Action-Only (/no_think)", "組別 1：純行動 SFT（無思考）", a.arm1_action_only],
      ["Arm A: Generic Orca-2 Prompt Erasure (P1 Baseline)", "組別 A：通用 Orca-2 提示抹除（P1 基線）", a.armA_orca2_generic],
      ["Arm B: Backward Answer-Leaked Trace Inversion (P2 Baseline)", "組別 B：逆向看答案軌跡反演（P2 基線）", a.armB_backward_trace_inv],
      ["Arm C: Failure-Inoculated Forward KV-Harness (Ours)", "組別 C：失敗免疫前向 KV-Harness（本方法）", a.armC_kv_inoculated],
      ["Arm D: Hybrid 4-Gate Tournament + Mode Routing (Ours Full)", "組別 D：四重驗證錦標賽與自動模式路由（完整方法）", a.armD_hybrid_4gate_fusion]
    ];
    let html = `<thead><tr>
      <th>${currentLang === "en" ? "Controlled Arm" : "控制實驗組別"}</th>
      <th>Pass@1 (N=200)</th>
      <th>95% Wilson CI</th>
      <th>MATH-500 (100)</th><th>MBPP (50)</th><th>SQL (50)</th>
      <th>Unclosed &lt;think&gt;</th>
    </tr></thead><tbody>`;
    rows.forEach(([enN, zhN, arm]) => {
      const d = arm.domain_breakdown || {};
      const hi = arm.pass_rate === maxR;
      const style = hi ? `style="background:#f0fdf4; font-weight:700;"` : "";
      const pct = (arm.pass_rate * 100).toFixed(1) + "%";
      const ci = `[${(arm.wilson_95_ci[0] * 100).toFixed(1)}%, ${(arm.wilson_95_ci[1] * 100).toFixed(1)}%]`;
      const fmtDom = (k) => (d[k] ? `${d[k].passed}/${d[k].total}` : "-");
      html += `<tr ${style}>
        <td>${currentLang === "en" ? enN : zhN}</td>
        <td>${arm.passed}/${arm.total} (<strong>${pct}</strong>)</td>
        <td><code>${ci}</code></td>
        <td>${fmtDom("math_logic")}</td><td>${fmtDom("code")}</td><td>${fmtDom("sql_data")}</td>
        <td>${arm.unclosed_think_count || 0}/${arm.total}</td>
      </tr>`;
    });
    const sc = led.P4_capacity_scaling_law.raw_cot_shares;
    html += `</tbody>`;
    document.getElementById("ablationTable").innerHTML =
      html +
      `<caption style="caption-side:bottom; text-align:left; padding-top:10px; font-size:12.5px; color:#334155;">
        <strong>Pre-Registered Ledger (commit 59f79ce):</strong>
        P1=${led.P1_inoculation_vs_orca2.verdict} ·
        P2=${led.P2_forward_kv_vs_backward_inv.verdict} (AFR: Inv=${(led.P2_forward_kv_vs_backward_inv.afr_rates.backward_trace_inversion*100).toFixed(1)}% vs KV=${(led.P2_forward_kv_vs_backward_inv.afr_rates.kv_inoculated_forward*100).toFixed(1)}%) ·
        P3=${led.P3_hybrid_mode_routing.verdict} ·
        P4=${led.P4_capacity_scaling_law.verdict} (Raw Teacher CoT share across scales: 1.7B=${(sc["1.7B"]*100).toFixed(1)}%, 4B=${(sc["4B"]*100).toFixed(1)}%, 8B=${(sc["8B"]*100).toFixed(1)}%, 14B=${(sc["14B"]*100).toFixed(1)}%)
      </caption>`;
    return;
  }
  if (exp.six_way_fusion) {
    abCard.style.display = "block";
    document.getElementById("ablationTableTitle").textContent =
      currentLang === "en"
        ? "6-Way Unified Qwen3 Study: Abduction vs. Raw Teacher CoT vs. KV-Harness Baking vs. All-In Fusion (N=32 Multi-Hop)"
        : "六路統一 Qwen3 對照實驗：事後歸因 vs. 原生教師 CoT vs. KV-Harness 提示烘烤 vs. 全融合錦標賽（N=32 多步推理）";
    const w = exp.six_way_fusion.ways;
    const maxRate = Math.max(
      w.way0_base.pass_rate,
      w.way1_action_only.pass_rate,
      w.way2_hidden_cot_abduction.pass_rate,
      w.way3_raw_teacher_cot.pass_rate,
      w.way4_kv_harness_baked.pass_rate,
      w.way5_combined_all_fusion.pass_rate
    );
    const rows = [
      ["Way 0: Base Student (Qwen3-1.7B)", "路徑 0：原始學生模型 (Qwen3-1.7B)", w.way0_base],
      ["Way 1: Action-Only (/no_think)", "路徑 1：純行動 SFT（無思考模式）", w.way1_action_only],
      ["Way 2: Post-Hoc Behavioral Abduction (Hidden CoT)", "路徑 2：隱藏 CoT 事後對比行為歸因", w.way2_hidden_cot_abduction],
      ["Way 3: Direct Raw Teacher CoT (Exposed <think>)", "路徑 3：直接蒸餾原生教師 CoT", w.way3_raw_teacher_cot],
      ["Way 4: KV-Harness Prompt-Baked (Left-to-Right KV)", "路徑 4：KV-Harness 結構提示烘烤（新方法）", w.way4_kv_harness_baked],
      ["Way 5: Combined All-In 4-Gate Fusion", "路徑 5：四重驗證全融合錦標賽", w.way5_combined_all_fusion]
    ];
    let html = `<thead><tr>
      <th>${currentLang === "en" ? "Training Workflow" : "訓練工作流"}</th>
      <th>Pass@1 (N=${w.way5_combined_all_fusion.total})</th>
      <th>95% Wilson CI</th>
      <th>Code</th><th>SQL</th><th>MCP</th><th>Math</th>
      <th>Avg &lt;think&gt;</th>
    </tr></thead><tbody>`;
    rows.forEach(([enN, zhN, arm]) => {
      const d = arm.domain_breakdown || {};
      const hi = arm.pass_rate === maxRate;
      const style = hi ? `style="background:#f0fdf4; font-weight:700;"` : "";
      const pct = (arm.pass_rate * 100).toFixed(1) + "%";
      const ci = `[${(arm.wilson_95_ci[0] * 100).toFixed(1)}%, ${(arm.wilson_95_ci[1] * 100).toFixed(1)}%]`;
      const fmtDom = (k) => (d[k] ? `${d[k].passed}/${d[k].total}` : "-");
      html += `<tr ${style}>
        <td>${currentLang === "en" ? enN : zhN}</td>
        <td>${arm.passed}/${arm.total} (<strong>${pct}</strong>)</td>
        <td><code>${ci}</code></td>
        <td>${fmtDom("code")}</td><td>${fmtDom("sql_data")}</td><td>${fmtDom("tool_mcp")}</td><td>${fmtDom("math_logic")}</td>
        <td>${arm.avg_thought_words || 0}w (${arm.explicit_think_count}/${arm.total})</td>
      </tr>`;
    });
    html += `</tbody>`;
    document.getElementById("ablationTable").innerHTML = html;
    return;
  }
  if (exp.four_arm_ablation) {
    abCard.style.display = "block";
    document.getElementById("ablationTableTitle").textContent = t.ablationTableTitle;
    const arms = exp.four_arm_ablation.arms;
    const rows = [
      ["Arm 0: Base Student", "組別 0：原始學生模型", arms.arm0_base, false],
      ["Arm 1: Action-Only SFT (No <think>)", "組別 1：純行動 SFT（無推理鏈）", arms.arm1_action_only_sft, false],
      ["Arm 2: Unfiltered Naive CoT", "組別 2：未過濾事後諸葛 CoT", arms.arm2_naive_unfiltered_cot, false],
      ["Arm 3: ReasonForge 4-Gate (Ours)", "組別 3：ReasonForge 四重驗證（本方法）", arms.arm3_reasonforge_4gate, true]
    ];
    let html = `<thead><tr>
      <th>${currentLang === "en" ? "Experimental Arm" : "控制實驗組別"}</th>
      <th>Pass@1 (N=${arms.arm3_reasonforge_4gate.total})</th>
      <th>95% Wilson CI</th>
      <th>Code</th><th>SQL</th><th>MCP Tool</th><th>Math</th>
      <th>&lt;think&gt; Rate</th>
    </tr></thead><tbody>`;
    rows.forEach(([enName, zhName, arm, isOurs]) => {
      const d = arm.domain_breakdown || {};
      const style = isOurs ? `style="background:#f0fdf4; font-weight:700;"` : "";
      const pct = (arm.pass_rate * 100).toFixed(1) + "%";
      const ci = `[${(arm.wilson_95_ci[0] * 100).toFixed(1)}%, ${(arm.wilson_95_ci[1] * 100).toFixed(1)}%]`;
      const fmtDom = (k) => (d[k] ? `${d[k].passed}/${d[k].total}` : "-");
      html += `<tr ${style}>
        <td>${currentLang === "en" ? enName : zhName}</td>
        <td>${arm.passed}/${arm.total} (<strong>${pct}</strong>)</td>
        <td><code>${ci}</code></td>
        <td>${fmtDom("code")}</td><td>${fmtDom("sql_data")}</td><td>${fmtDom("tool_mcp")}</td><td>${fmtDom("math_logic")}</td>
        <td>${arm.explicit_think_count}/${arm.total}</td>
      </tr>`;
    });
    html += `</tbody>`;
    document.getElementById("ablationTable").innerHTML = html;
    return;
  }
  abCard.style.display = "none";
}

function renderTaskTable(tableEl, tasks, t, mode) {
  const badge = (ok) =>
    ok ? `<span class="badge badge-pass">PASS</span>` : `<span class="badge badge-fail">FAIL</span>`;
  if (mode === "six_way") {
    let html = `<thead><tr>
      <th>${t.thTask}</th>
      <th>${t.thDomain}</th>
      <th>${t.thBase}</th>
      <th>${t.thActSft}</th>
      <th>${t.thPostHoc}</th>
      <th>${t.thRawCot}</th>
      <th>${t.thKvBaked}</th>
      <th>${t.thFusion}</th>
      <th>${t.thThink}</th>
    </tr></thead><tbody>`;
    tasks.forEach((row) => {
      const thinkInfo = row.tuned_think
        ? `<span class="badge badge-pass">&lt;think&gt; ${row.tuned_thought_words}w</span>`
        : `<span style="color:#94a3b8;">0w</span>`;
      html += `<tr>
        <td><code>${row.task_id}</code></td>
        <td>${row.domain}</td>
        <td>${badge(row.base_passed)}</td>
        <td>${badge(row.action_sft_passed)}</td>
        <td>${badge(row.hidden_abduct_passed)}</td>
        <td>${badge(row.raw_teacher_passed)}</td>
        <td>${badge(row.kv_harness_passed)}</td>
        <td>${badge(row.fusion_passed)}</td>
        <td>${thinkInfo}</td>
      </tr>`;
    });
    html += `</tbody>`;
    tableEl.innerHTML = html;
    return;
  }
  const isFourArm = mode === "four_arm";
  let html = `<thead><tr>
    <th>${t.thTask}</th>
    <th>${t.thDomain}</th>
    <th>${t.thBase}</th>
    ${isFourArm ? `<th>${t.thActSft}</th><th>${t.thNaiveCot}</th>` : ""}
    <th>${t.thTuned}</th>
    <th>${t.thThink}</th>
  </tr></thead><tbody>`;
  tasks.forEach((row) => {
    const thinkInfo = row.tuned_think
      ? `<span class="badge badge-pass">&lt;think&gt; ${row.tuned_thought_words}w</span>`
      : `<span style="color:#94a3b8;">0w</span>`;
    html += `<tr>
      <td><code>${row.task_id}</code></td>
      <td>${row.domain}</td>
      <td>${badge(row.base_passed)}</td>
      ${isFourArm ? `<td>${badge(row.action_sft_passed)}</td><td>${badge(row.naive_cot_passed)}</td>` : ""}
      <td>${badge(row.tuned_passed)}</td>
      <td>${thinkInfo}</td>
    </tr>`;
  });
  html += `</tbody>`;
  tableEl.innerHTML = html;
}

function renderSelectedTrace() {
  const exp = getActiveExp();
  if (!exp || !exp.verified_abduction_traces.length) return;
  const idx = parseInt(document.getElementById("traceSelect").value || "0", 10);
  const tr = exp.verified_abduction_traces[idx] || exp.verified_abduction_traces[0];
  document.getElementById("tracePrompt").textContent = tr.prompt;
  document.getElementById("traceStudentFail").textContent = tr.student_failed_attempt || "(empty)";
  document.getElementById("traceThought").textContent = tr.reconstructed_thought;
  document.getElementById("traceTeacherWin").textContent = tr.teacher_winning_action;
  document.getElementById("traceGateBadges").innerHTML =
    `<span class="badge badge-pass">4/4 GATES VERIFIED (${tr.synthesis_mode || "verified"})</span> ` +
    `<span class="badge badge-pass">IG/Lift: +${tr.info_gain_bits_per_tok} bits/tok</span> ` +
    `<span class="badge badge-pass">Margin: ${tr.margin_gain_nats_per_tok >= 0 ? "+" : ""}${tr.margin_gain_nats_per_tok} nats/tok</span>`;
}

function renderAll() {
  const t = I18N[currentLang];
  const exp = getActiveExp();
  document.getElementById("venueTag").textContent = t.venueTag;
  document.getElementById("mainTitle").textContent = t.mainTitle;
  document.getElementById("mainSubtitle").textContent = t.mainSubtitle;

  document.getElementById("tabBtnResults").textContent = t.tabResults;
  document.getElementById("tabBtnTraces").textContent = t.tabTraces;
  document.getElementById("tabBtnMethod").textContent = t.tabMethod;
  document.getElementById("tabBtnRepro").textContent = t.tabRepro;

  if (!exp) return;
  document.getElementById("scientificNotice").innerHTML =
    `<strong>${exp.stage_badge}:</strong> ${exp.notes[currentLang] || exp.notes.en}`;

  const held = exp.evaluations.unseen_heldout_suite;
  const basePct = (held.base.pass_rate * 100).toFixed(1) + "%";
  const tunedPct = (held.tuned.pass_rate * 100).toFixed(1) + "%";
  const liftVal = ((held.tuned.pass_rate - held.base.pass_rate) * 100).toFixed(1);
  const liftSign = liftVal >= 0 ? "+" : "";

  let secondSub = `vs Base (N=${held.total_tasks} unseen)`;
  if (exp.four_arm_ablation) {
    const sftLift = (exp.four_arm_ablation.paired_significance_vs_reasonforge.vs_action_only_sft.mean_lift * 100).toFixed(1);
    secondSub = `vs Base (${sftLift >= 0 ? "+" : ""}${sftLift}% vs Action-Only SFT)`;
  } else if (exp.six_way_fusion) {
    const w = exp.six_way_fusion.ways;
    secondSub = `KV-Baked: ${(w.way4_kv_harness_baked.pass_rate * 100).toFixed(1)}% · Fusion: ${(w.way5_combined_all_fusion.pass_rate * 100).toFixed(1)}%`;
  }

  document.getElementById("kpiGrid").innerHTML = `
    <div class="card">
      <div class="kpi-label">${t.kpiHeldout} (N=${held.total_tasks})</div>
      <div class="kpi-value">${basePct} &rarr; ${tunedPct}</div>
      <div class="kpi-sub">95% Wilson CI: [${(held.tuned.wilson_95_ci[0] * 100).toFixed(1)}%, ${(held.tuned.wilson_95_ci[1] * 100).toFixed(1)}%]</div>
    </div>
    <div class="card">
      <div class="kpi-label">${t.kpiLift}</div>
      <div class="kpi-value">${liftSign}${liftVal}%</div>
      <div class="kpi-sub">${secondSub}</div>
    </div>
    <div class="card">
      <div class="kpi-label">${t.kpiGates}</div>
      <div class="kpi-value">${exp.verified_abduction_traces.length} traces</div>
      <div class="kpi-sub">&lt;think&gt; emergence: ${held.base.explicit_think_count}/${held.total_tasks} &rarr; ${held.tuned.explicit_think_count}/${held.total_tasks}</div>
    </div>
    <div class="card">
      <div class="kpi-label">${t.kpiModel}</div>
      <div class="kpi-value">${exp.models.parameter_ratio_teacher_to_student.split(" ")[0]}</div>
      <div class="kpi-sub">${exp.models.teacher_checkpoint} &rarr; ${exp.models.student_checkpoint.split("/").pop()}</div>
    </div>
  `;

  renderAblationTable(exp, t);

  document.getElementById("ciChartTitle").textContent = t.ciChartTitle;
  document.getElementById("lossChartTitle").textContent = t.lossChartTitle;
  document.getElementById("ciSvgContainer").innerHTML = renderCiSvg(exp);
  document.getElementById("lossSvgContainer").innerHTML = renderLossSvg(exp.training_curve);

  document.getElementById("heldoutTableTitle").textContent = `${t.heldoutTableTitle} (N=${held.total_tasks})`;
  const tableMode = exp.six_way_fusion ? "six_way" : exp.four_arm_ablation ? "four_arm" : "two_arm";
  renderTaskTable(document.getElementById("heldoutTable"), held.tasks, t, tableMode);

  const indomCard = document.getElementById("indomainCard");
  if (exp.evaluations.in_domain_suite) {
    indomCard.style.display = "block";
    document.getElementById("indomainTableTitle").textContent = t.indomainTableTitle;
    renderTaskTable(document.getElementById("indomainTable"), exp.evaluations.in_domain_suite.tasks, t, "two_arm");
  } else {
    indomCard.style.display = "none";
  }

  document.getElementById("traceSelectLabel").textContent = t.traceSelectLabel;
  document.getElementById("lblPrompt").textContent = t.lblPrompt;
  document.getElementById("lblStudentFail").textContent = t.lblStudentFail;
  document.getElementById("lblReconstructedThink").textContent = t.lblReconstructedThink;
  document.getElementById("lblTeacherWin").textContent = t.lblTeacherWin;

  const sel = document.getElementById("traceSelect");
  sel.innerHTML = exp.verified_abduction_traces
    .map((tr, i) => `<option value="${i}">[${tr.domain}] ${tr.task_id} (${tr.record_id})</option>`)
    .join("");
  sel.value = "0";
  renderSelectedTrace();

  document.getElementById("methodCard").innerHTML = t.methodHtml;
  document.getElementById("roadmapCard").innerHTML = t.roadmapHtml;

  document.getElementById("yamlTitle").textContent = t.yamlTitle;
  document.getElementById("yamlBlock").textContent = exp.decoding_and_training_hyperparameters.lora_config_yaml;

  document.getElementById("reproEnvCard").innerHTML = `
    <h2>${currentLang === "en" ? "Hardware & Checkpoint Provenance" : "硬體拓樸與模型權重來源"}</h2>
    <table>
      <tbody>
        <tr><th>Experiment ID</th><td><code>${exp.experiment_id}</code> (${exp.stage_badge})</td></tr>
        <tr><th>Recorded UTC</th><td>${exp.recorded_utc}</td></tr>
        <tr><th>Teacher Node</th><td>${exp.hardware_and_runtime.teacher_node}<br/><code>${exp.models.teacher_checkpoint}</code> (Streams CoT: <code>${Boolean(exp.models.teacher_streams_cot)}</code>)</td></tr>
        <tr><th>Student Node</th><td>${exp.hardware_and_runtime.student_node}<br/><code>${exp.models.student_checkpoint}</code></td></tr>
        <tr><th>Runtime</th><td>${exp.hardware_and_runtime.host_os} · Python ${exp.hardware_and_runtime.python_version}</td></tr>
      </tbody>
    </table>`;

  const hashes = exp.checksums_sha256;
  document.getElementById("reproHashCard").innerHTML = `
    <h2>${currentLang === "en" ? "Artifact SHA-256 Checksums" : "實驗產物 SHA-256 校驗碼"}</h2>
    <div class="hash-list">
      ${Object.entries(hashes)
        .map(([k, v]) => `<p><strong>${k}:</strong><br/>${v || "N/A"}</p>`)
        .join("")}
    </div>`;
}

document.addEventListener("DOMContentLoaded", () => {
  populateExpSelector();
  renderAll();
});
