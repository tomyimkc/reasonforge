/* Bilingual (English / 繁體中文) ICML-2026 Multi-Experiment & 4-Arm Ablation Viewer */

let currentLang = "en";
let activeTab = "results";

const I18N = {
  en: {
    venueTag: "ICML-2026 Reproducibility Protocol · Open Lab Log",
    mainTitle: "ReasonForge: Contrastive Behavioral Abduction",
    mainSubtitle:
      "Capturing, 4-Gate neural-verifying, and distilling latent <think> chains from non-streaming 32.8B Teacher moves into compact Apple Silicon MLX Students.",
    tabResults: "1. Ablation Leaderboard & 95% CIs",
    tabTraces: "2. 4-Gate <think> Trace Inspector",
    tabMethod: "3. Method & Competitive Strategy",
    tabRepro: "4. ICML Reproducibility Manifest",
    kpiHeldout: "Unseen Held-Out Pass@1",
    kpiLift: "Paired Lift vs. Action-Only / Base",
    kpiGates: "4-Gate Verified Traces",
    kpiModel: "Teacher -> Student Scale",
    ablationTableTitle: "Controlled 4-Arm ICML Ablation Study (Identical LoRA Rank, LR & Best-Val Checkpointing)",
    ciChartTitle: "Greedy Pass@1 with Exact 95% Wilson Confidence Intervals",
    lossChartTitle: "Apple Silicon MLX All-Linear LoRA Loss Curve (rank=32, scale=2.0)",
    heldoutTableTitle: "Unseen Out-of-Sample Generalization Tasks (Zero Training Overlap)",
    indomainTableTitle: "Multi-Domain Apprenticeship Suite Breakdown",
    thTask: "Task ID",
    thDomain: "Domain",
    thBase: "Arm 0: Base",
    thActSft: "Arm 1: Action-Only SFT",
    thNaiveCot: "Arm 2: Naive CoT",
    thTuned: "Arm 3: ReasonForge (Ours)",
    thThink: "Emergent <think>",
    traceSelectLabel: "Inspect Verified Abduction Trace:",
    lblPrompt: "Task State Prompt (s_t)",
    lblStudentFail: "Student Failed Rollout (a_S — 0/2 Pass)",
    lblReconstructedThink: "Reconstructed & 4-Gate Verified <think> Bridge (z*)",
    lblTeacherWin: "32.8B Teacher Action (a_T — Zero Streaming CoT Exposed)",
    yamlTitle: "Exact MLX 'LoRA Without Regret' Configuration YAML",
    methodHtml: `
      <h2>How Contrastive Behavioral Abduction Works</h2>
      <p>Instead of jailbreaking encrypted API blocks or doing naive backward guessing (which causes <em>hindsight leakage</em>), ReasonForge treats observable actions as behavioral footprints:</p>
      <ol>
        <li><strong>On-Policy Triage:</strong> Student attempts <code>k</code> rollouts first. Mastered tasks (<code>k/k</code>) skip Teacher calls (+replay retention); boundary tasks (<code>1..k-1</code>) route to <strong>Self-GRPO</strong>.</li>
        <li><strong>Contrastive Diffing (<code>0/k</code> Blind Spots):</strong> Queries the stronger Teacher at failure state <code>s_t</code>, masks unseen identifiers, and diffs <code>a_S</code> vs. <code>a_T</code> across Python ASTs, SQL clauses, MCP JSON schemas, and rubric criteria.</li>
        <li><strong>4-Gate Neural Verification:</strong>
          <ul>
            <li><strong>Gate 1 (Provenance):</strong> Blocks meta-hindsight, code fences in <code>&lt;think&gt;</code>, &gt;28% 5-gram copy, and ungrounded symbols.</li>
            <li><strong>Gate 2 (Student &Delta;log P &amp; Margin Lift):</strong> Verifies positive preference shift toward <code>a_T</code> over <code>a_S</code> directly on the Student's own weights.</li>
            <li><strong>Gate 3 (Sandbox Replay):</strong> Subprocess <code>pytest</code>, in-memory SQLite, or JSON schema validation.</li>
            <li><strong>Gate 4 (Counterfactual Drop):</strong> Corrupts deduced invariants to verify causal faithfulness.</li>
          </ul>
        </li>
      </ol>`,
    roadmapHtml: `
      <h2>Roadmap to Compete with 70B+ Models</h2>
      <table>
        <thead><tr><th>Stage</th><th>Target Scale</th><th>Key Deliverable</th><th>Status</th></tr></thead>
        <tbody>
          <tr><td><strong>Pilot v0.1</strong></td><td><code>1.5B</code> &larr; <code>32.8B</code></td><td>End-to-end 4-Gate + MLX LoRA validation (<code>25% &rarr; 75%</code> unseen, N=4)</td><td><span class="badge badge-pass">COMPLETED</span></td></tr>
          <tr><td><strong>Ablation v0.2</strong></td><td><code>3.1B</code> &larr; <code>32.8B</code></td><td>4-arm controlled ablation across N=40 unseen Python, SQL, MCP, Math tasks</td><td><span class="badge badge-pass">COMPLETED</span></td></tr>
          <tr><td><strong>Flagship v1.0</strong></td><td><code>Qwen3-14B</code> &amp; <code>30B-A3B</code></td><td>1,000 verified traces (<em>LIMO/s1K</em> law) + RTX PRO 6000 GRPO + Best-of-4 Verifier on <code>LiveCodeBench</code>, <code>BFCL v4</code>, <code>MATH-500</code></td><td><span class="badge badge-warn">NEXT</span></td></tr>
        </tbody>
      </table>`
  },
  zh_tw: {
    venueTag: "ICML-2026 可重現性實驗規範 · 開放研究紀錄",
    mainTitle: "ReasonForge：對比行為歸因與自主演進實驗室",
    mainSubtitle:
      "不破解加密區塊，純粹由無串流思維鏈之 32.8B 教師模型行動軌跡逆向重構、四重神經網路因果驗證，並蒸餾至輕量 Apple Silicon MLX 學生模型。",
    tabResults: "1. 四組控制消融排行榜與信賴區間",
    tabTraces: "2. 四重驗證 <think> 軌跡檢視器",
    tabMethod: "3. 核心方法與公開榜單競爭策略",
    tabRepro: "4. ICML 2026 可重現性雜湊清單",
    kpiHeldout: "未見外部測試集 Pass@1",
    kpiLift: "成對提升幅度（對比基線）",
    kpiGates: "四重驗證收錄軌跡數",
    kpiModel: "教師 -> 學生模型規模",
    ablationTableTitle: "ICML 四組嚴格控制消融實驗（相同題庫、LoRA 秩、學習率與最佳驗證損失選點）",
    ciChartTitle: "Greedy Pass@1 與精確 95% Wilson 信賴區間",
    lossChartTitle: "Apple Silicon MLX 全線性層 LoRA 損失曲線 (rank=32, scale=2.0)",
    heldoutTableTitle: "完全未見之外部泛化測試集逐題對照（零訓練重疊）",
    indomainTableTitle: "多領域學徒訓練基準集逐題表現",
    thTask: "任務編號",
    thDomain: "領域",
    thBase: "組別 0：原始模型",
    thActSft: "組別 1：純行動 SFT",
    thNaiveCot: "組別 2：未過濾 CoT",
    thTuned: "組別 3：ReasonForge",
    thThink: "自發 <think>",
    traceSelectLabel: "選擇通過四重驗證之逆向推理軌跡：",
    lblPrompt: "任務當下狀態提示詞 (s_t)",
    lblStudentFail: "學生模型失敗嘗試 (a_S — 0/2 通過)",
    lblReconstructedThink: "逆向重構且通過四重驗證之 <think> 橋接推理鏈 (z*)",
    lblTeacherWin: "32.8B 教師模型正確行動 (a_T — 原生無串流 CoT)",
    yamlTitle: "精確 MLX「無憾 LoRA (LoRA Without Regret)」設定檔",
    methodHtml: `
      <h2>對比行為歸因（Contrastive Behavioral Abduction）運作機制</h2>
      <p>傳統「看答案編理由」會產生嚴重的<em>事後諸葛洩漏（Hindsight Leakage）</em>。ReasonForge 將可觀測行動視為底層決策之結構足跡：</p>
      <ol>
        <li><strong>在策分流（On-Policy Triage）：</strong> 由學生模型先行抽樣 <code>k</code> 次。已掌握任務（<code>k/k</code>）跳過教師呼叫並保留防遺忘樣本；邊界任務（<code>1..k-1</code>）送入 <strong>Self-GRPO</strong>。</li>
        <li><strong>對比結構差分（<code>0/k</code> 盲點任務）：</strong> 僅在失敗狀態 <code>s_t</code> 查詢大型教師模型，自動遮蔽未見符號，並針對 Python AST、SQL 子句、MCP JSON Schema 計算 <code>a_S</code> 對比 <code>a_T</code> 之結構差異。</li>
        <li><strong>四重神經網路驗證閘門：</strong>
          <ul>
            <li><strong>閘門一（來源防洩漏）：</strong> 阻擋事後諸葛語句、程式碼混入 <code>&lt;think&gt;</code>、超過 28% 五連詞照抄與未見符號偷渡。</li>
            <li><strong>閘門二（學生 &Delta;log P 與對比邊際提升）：</strong> 直接以學生模型自身權重計算對數機率，確認推理鏈真實拉升 <code>a_T</code> 相對於 <code>a_S</code> 之偏好。</li>
            <li><strong>閘門三（沙盒盲測重播）：</strong> 隔離執行 <code>pytest</code>、記憶體內 SQLite 比對或 JSON Schema 驗證。</li>
            <li><strong>閘門四（反事實擾動檢驗）：</strong> 以等長反事實結論替換推導步驟，驗證行動對數機率顯著下降。</li>
          </ul>
        </li>
      </ol>`,
    roadmapHtml: `
      <h2>挑戰 70B+ 大型模型之三階段競爭路線圖</h2>
      <table>
        <thead><tr><th>階段</th><th>模型規模</th><th>核心驗證指標</th><th>狀態</th></tr></thead>
        <tbody>
          <tr><td><strong>Pilot v0.1</strong></td><td><code>1.5B</code> &larr; <code>32.8B</code></td><td>跨設備端到端四重驗證 + MLX LoRA 機制實證（未見集 <code>25% &rarr; 75%</code>, N=4）</td><td><span class="badge badge-pass">已完成</span></td></tr>
          <tr><td><strong>Ablation v0.2</strong></td><td><code>3.1B</code> &larr; <code>32.8B</code></td><td>四組嚴格控制消融實驗（N=40 未見 Python、SQL、MCP、數學題庫）</td><td><span class="badge badge-pass">已完成</span></td></tr>
          <tr><td><strong>Flagship v1.0</strong></td><td><code>Qwen3-14B</code> &amp; <code>30B-A3B</code></td><td>1,000 筆嚴選軌跡（<em>LIMO/s1K</em> 定律）+ RTX PRO 6000 GRPO + Best-of-4 驗證器挑戰公開權威榜單</td><td><span class="badge badge-warn">下一階段</span></td></tr>
        </tbody>
      </table>`
  }
};

function getExperimentsList() {
  const payload = window.REASONFORGE_DATA || { experiments: [] };
  // Put newest/highest-version experiments first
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
  if (exp.four_arm_ablation) {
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
  const w = 480, h = 215, left = 175, right = 450;
  const scaleX = (v) => left + v * (right - left);
  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="215" role="img" aria-label="${t.ciChartTitle}">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const x = scaleX(tick);
    svg += `<line x1="${x}" y1="18" x2="${x}" y2="182" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${x}" y="200" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(tick * 100)}%</text>`;
  });
  rows.forEach((r, idx) => {
    const y = 38 + idx * 38;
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
  if (!exp.four_arm_ablation) {
    abCard.style.display = "none";
    return;
  }
  abCard.style.display = "block";
  document.getElementById("ablationTableTitle").textContent = t.ablationTableTitle;
  const arms = exp.four_arm_ablation.arms;
  const sig = exp.four_arm_ablation.paired_significance_vs_reasonforge;
  const rows = [
    ["Arm 0: Base Student", "組別 0：原始學生模型", arms.arm0_base, null],
    ["Arm 1: Action-Only SFT (No <think>)", "組別 1：純行動 SFT（無推理鏈）", arms.arm1_action_only_sft, sig.vs_action_only_sft],
    ["Arm 2: Unfiltered Naive CoT", "組別 2：未過濾事後諸葛 CoT", arms.arm2_naive_unfiltered_cot, sig.vs_naive_unfiltered_cot],
    ["Arm 3: ReasonForge 4-Gate (Ours)", "組別 3：ReasonForge 四重驗證（本方法）", arms.arm3_reasonforge_4gate, "OURS"]
  ];

  let html = `<thead><tr>
    <th>${currentLang === "en" ? "Experimental Arm" : "控制實驗組別"}</th>
    <th>Pass@1 (N=${arms.arm3_reasonforge_4gate.total})</th>
    <th>95% Wilson CI</th>
    <th>Code</th><th>SQL</th><th>MCP Tool</th><th>Math</th>
    <th>&lt;think&gt; Rate</th>
  </tr></thead><tbody>`;

  rows.forEach(([enName, zhName, arm, sigInfo]) => {
    const d = arm.domain_breakdown || {};
    const isOurs = sigInfo === "OURS";
    const style = isOurs ? `style="background:#f0fdf4; font-weight:700;"` : "";
    const pct = (arm.pass_rate * 100).toFixed(1) + "%";
    const ci = `[${(arm.wilson_95_ci[0] * 100).toFixed(1)}%, ${(arm.wilson_95_ci[1] * 100).toFixed(1)}%]`;
    const fmtDom = (k) => d[k] ? `${d[k].passed}/${d[k].total}` : "-";
    html += `<tr ${style}>
      <td>${currentLang === "en" ? enName : zhName}</td>
      <td>${arm.passed}/${arm.total} (<strong>${pct}</strong>)</td>
      <td><code>${ci}</code></td>
      <td>${fmtDom("code")}</td>
      <td>${fmtDom("sql_data")}</td>
      <td>${fmtDom("tool_mcp")}</td>
      <td>${fmtDom("math_logic")}</td>
      <td>${arm.explicit_think_count}/${arm.total}</td>
    </tr>`;
  });
  html += `</tbody>`;
  document.getElementById("ablationTable").innerHTML = html;
}

function renderTaskTable(tableEl, tasks, t, isFourArm) {
  let html = `<thead><tr>
    <th>${t.thTask}</th>
    <th>${t.thDomain}</th>
    <th>${t.thBase}</th>
    ${isFourArm ? `<th>${t.thActSft}</th><th>${t.thNaiveCot}</th>` : ""}
    <th>${t.thTuned}</th>
    <th>${t.thThink}</th>
  </tr></thead><tbody>`;
  const badge = (ok) => ok ? `<span class="badge badge-pass">PASS</span>` : `<span class="badge badge-fail">FAIL</span>`;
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
    `<span class="badge badge-pass">4/4 GATES VERIFIED</span> ` +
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
  }

  document.getElementById("kpiGrid").innerHTML = `
    <div class="card">
      <div class="kpi-label">${t.kpiHeldout} (N=${held.total_tasks})</div>
      <div class="kpi-value">${basePct} &rarr; ${tunedPct}</div>
      <div class="kpi-sub">95% Wilson CI: [${(held.tuned.wilson_95_ci[0]*100).toFixed(1)}%, ${(held.tuned.wilson_95_ci[1]*100).toFixed(1)}%]</div>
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
  renderTaskTable(document.getElementById("heldoutTable"), held.tasks, t, Boolean(exp.four_arm_ablation));

  const indomCard = document.getElementById("indomainCard");
  if (exp.evaluations.in_domain_suite) {
    indomCard.style.display = "block";
    document.getElementById("indomainTableTitle").textContent = t.indomainTableTitle;
    renderTaskTable(document.getElementById("indomainTable"), exp.evaluations.in_domain_suite.tasks, t, false);
  } else {
    indomCard.style.display = "none";
  }

  // Traces selector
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
        <tr><th>Teacher Node</th><td>${exp.hardware_and_runtime.teacher_node}<br/><code>${exp.models.teacher_checkpoint}</code> (Streams CoT: <code>false</code>)</td></tr>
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
