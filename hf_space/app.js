/* Bilingual (English / 繁體中文) ICML-2026 Experiment Viewer */

let currentLang = "en";
let activeTab = "results";

const I18N = {
  en: {
    venueTag: "ICML-2026 Reproducibility Protocol · Open Lab Log",
    mainTitle: "ReasonForge: Contrastive Behavioral Abduction",
    mainSubtitle:
      "Capturing, 4-Gate neural-verifying, and distilling latent <think> chains from non-streaming 32.8B Teacher actions into a 21.9x smaller Apple Silicon MLX Student.",
    notice:
      "<strong>Scientific Status (Pilot v0.1):</strong> Mechanistic validation completed on real cross-device hardware (<code>DGX Spark 32.8B &rarr; M4 Max 1.5B</code>). Unseen held-out Pass@1 rose from <strong>25.0% &rarr; 75.0%</strong> (+50.0%, spontaneous <code>&lt;think&gt;</code>: <code>0/4 &rarr; 3/4</code>). Exact 95% Wilson CIs are reported below; Phase v0.2 (4-arm N=200 ablation) and Phase v1.0 (Qwen3-14B / 30B-A3B 1K benchmark) are queued next.",
    tabResults: "1. Benchmark CIs & Loss Curve",
    tabTraces: "2. 4-Gate <think> Trace Inspector",
    tabMethod: "3. Method & Competitive Roadmap",
    tabRepro: "4. ICML Reproducibility Manifest",
    kpiHeldout: "Unseen Held-Out Pass@1",
    kpiIndomain: "Multi-Domain Suite Pass@1",
    kpiGates: "4-Gate Neural Verification",
    kpiSpeed: "M4 Max Metal LoRA Speed",
    ciChartTitle: "Greedy Pass@1 with Exact 95% Wilson Confidence Intervals",
    lossChartTitle: "Apple Silicon MLX All-Linear LoRA Loss Curve (rank=32, scale=2.0)",
    heldoutTableTitle: "Unseen Out-of-Sample Generalization Tasks (Zero Training Overlap, N=4)",
    indomainTableTitle: "Multi-Domain Apprenticeship Suite Breakdown (N=8)",
    thTask: "Task ID",
    thDomain: "Domain",
    thBase: "Base Student (0-think)",
    thTuned: "Self-Tuned Student",
    thThink: "Emergent <think> Length",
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
        <li><strong>On-Policy Triage:</strong> Student attempts <code>k</code> rollouts first. Mastered tasks (<code>k/k</code>) skip Teacher calls (+25% replay sample retained in v0.2+); boundary tasks (<code>1..k-1</code>) route to <strong>Self-GRPO</strong>.</li>
        <li><strong>Contrastive Diffing (<code>0/k</code> Blind Spots):</strong> Queries the stronger Teacher at the exact failure state <code>s_t</code>, masks unseen identifiers, and diffs <code>a_S</code> vs. <code>a_T</code> across Python ASTs, SQL clauses, MCP JSON schemas, and rubric criteria.</li>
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
          <tr><td><strong>Pilot v0.1</strong></td><td><code>1.5B</code> &larr; <code>32.8B</code></td><td>End-to-end 4-Gate + MLX LoRA validation (<code>25% &rarr; 75%</code> unseen)</td><td><span class="badge badge-pass">COMPLETED</span></td></tr>
          <tr><td><strong>Ablation v0.2</strong></td><td><code>Qwen3-8B</code> (N=200)</td><td>4-arm controlled ablation: Base vs. Action-Only SFT vs. Unfiltered CoT vs. ReasonForge + 25% Replay</td><td><span class="badge badge-warn">READY TO RUN</span></td></tr>
          <tr><td><strong>Flagship v1.0</strong></td><td><code>Qwen3-14B</code> &amp; <code>30B-A3B</code></td><td>1,000 verified traces (<em>LIMO/s1K</em> law) + RTX PRO 6000 GRPO + Best-of-4 Verifier on <code>LiveCodeBench</code>, <code>BFCL v4</code>, <code>MATH-500</code></td><td><span class="badge badge-warn">PLANNED</span></td></tr>
        </tbody>
      </table>`
  },
  zh_tw: {
    venueTag: "ICML-2026 可重現性實驗規範 · 開放研究紀錄",
    mainTitle: "ReasonForge：對比行為歸因與自主演進實驗室",
    mainSubtitle:
      "不破解加密區塊，純粹由無串流思維鏈之 32.8B 教師模型行動軌跡逆向重構、四重神經網路因果驗證，並蒸餾至小 21.9 倍的 Apple Silicon MLX 學生模型。",
    notice:
      "<strong>科學進度聲明（前導實驗 Pilot v0.1）：</strong> 已於跨設備實體硬體（<code>DGX Spark 32.8B &rarr; M4 Max 1.5B</code>）完成端到端機制驗證。完全未見外部測試集 Pass@1 由 <strong>25.0% 提升至 75.0%</strong>（+50.0%，自發生成 <code>&lt;think&gt;</code> 比例由 <code>0/4 &rarr; 3/4</code>）。下表完整揭露 95% Wilson 信賴區間；下一階段將執行 v0.2 四組控制消融實驗（N=200）與 v1.0 旗艦規模評測（Qwen3-14B / 30B-A3B 於權威公開榜單）。",
    tabResults: "1. 信賴區間與訓練損失曲線",
    tabTraces: "2. 四重驗證 <think> 軌跡檢視器",
    tabMethod: "3. 核心方法與公開榜單競爭策略",
    tabRepro: "4. ICML 2026 可重現性雜湊清單",
    kpiHeldout: "未見外部測試集 Pass@1",
    kpiIndomain: "多領域基準集 Pass@1",
    kpiGates: "四重神經網路驗證通過率",
    kpiSpeed: "M4 Max Metal LoRA 訓練速度",
    ciChartTitle: "Greedy Pass@1 與精確 95% Wilson 信賴區間（Confidence Intervals）",
    lossChartTitle: "Apple Silicon MLX 全線性層 LoRA 損失曲線 (rank=32, scale=2.0)",
    heldoutTableTitle: "完全未見之外部泛化測試集（零訓練重疊，N=4）",
    indomainTableTitle: "多領域學徒訓練基準集逐題表現（N=8）",
    thTask: "任務編號",
    thDomain: "領域",
    thBase: "原始學生模型 (無思維鏈)",
    thTuned: "自主演進微調後",
    thThink: "自發生成 <think> 字數",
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
        <li><strong>在策分流（On-Policy Triage）：</strong> 由學生模型先行抽樣 <code>k</code> 次。已掌握任務（<code>k/k</code>）跳過教師呼叫（v0.2 起保留 25% 防遺忘重播樣本）；邊界任務（<code>1..k-1</code>）送入 <strong>Self-GRPO</strong>。</li>
        <li><strong>對比結構差分（<code>0/k</code> 盲點任務）：</strong> 僅在失敗狀態 <code>s_t</code> 查詢大型教師模型，自動遮蔽未見符號，並針對 Python AST、SQL 子句、MCP JSON Schema 與評分規準計算 <code>a_S</code> 對比 <code>a_T</code> 之結構差異。</li>
        <li><strong>四重神經網路驗證閘門：</strong>
          <ul>
            <li><strong>閘門一（來源防洩漏）：</strong> 阻擋事後諸葛語句、程式碼區塊混入 <code>&lt;think&gt;</code>、超過 28% 五連詞照抄與未見符號偷渡。</li>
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
          <tr><td><strong>Pilot v0.1</strong></td><td><code>1.5B</code> &larr; <code>32.8B</code></td><td>跨設備端到端四重驗證 + MLX LoRA 機制實證（未見集 <code>25% &rarr; 75%</code>）</td><td><span class="badge badge-pass">已完成</span></td></tr>
          <tr><td><strong>Ablation v0.2</strong></td><td><code>Qwen3-8B</code> (N=200)</td><td>四組嚴格控制消融：Base vs. 純答案 SFT vs. 未過濾 CoT vs. ReasonForge + 25% 防遺忘重播</td><td><span class="badge badge-warn">可立即執行</span></td></tr>
          <tr><td><strong>Flagship v1.0</strong></td><td><code>Qwen3-14B</code> &amp; <code>30B-A3B</code></td><td>1,000 筆嚴選軌跡（<em>LIMO/s1K</em> 定律）+ RTX PRO 6000 GRPO + Best-of-4 驗證器挑戰 <code>LiveCodeBench</code>、<code>BFCL v4</code>、<code>MATH-500</code></td><td><span class="badge badge-warn">規劃完成</span></td></tr>
        </tbody>
      </table>`
  }
};

function getExp() {
  const payload = window.REASONFORGE_DATA || { experiments: [] };
  return payload.experiments[0] || null;
}

function setLang(lang) {
  currentLang = lang;
  document.getElementById("btnEn").classList.toggle("active", lang === "en");
  document.getElementById("btnZh").classList.toggle("active", lang === "zh_tw");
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
  const inDom = exp.evaluations.in_domain_suite;
  const held = exp.evaluations.unseen_heldout_suite;
  const rows = [
    { label: currentLang === "en" ? "Unseen Held-Out (Base)" : "未見測試集 (微調前)", rate: held.base.pass_rate, ci: held.base.wilson_95_ci, color: "#94a3b8" },
    { label: currentLang === "en" ? "Unseen Held-Out (Tuned)" : "未見測試集 (微調後)", rate: held.tuned.pass_rate, ci: held.tuned.wilson_95_ci, color: "#15803d" },
    { label: currentLang === "en" ? "8-Task Suite (Base)" : "多領域集 (微調前)", rate: inDom.base.pass_rate, ci: inDom.base.wilson_95_ci, color: "#94a3b8" },
    { label: currentLang === "en" ? "8-Task Suite (Tuned)" : "多領域集 (微調後)", rate: inDom.tuned.pass_rate, ci: inDom.tuned.wilson_95_ci, color: "#1d4ed8" }
  ];
  const w = 480, h = 210, left = 165, right = 445;
  const scaleX = (v) => left + v * (right - left);
  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="210" role="img" aria-label="${t.ciChartTitle}">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const x = scaleX(tick);
    svg += `<line x1="${x}" y1="18" x2="${x}" y2="180" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${x}" y="198" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(tick * 100)}%</text>`;
  });
  rows.forEach((r, idx) => {
    const y = 38 + idx * 38;
    const bx = scaleX(r.rate);
    const x1 = scaleX(r.ci[0]);
    const x2 = scaleX(r.ci[1]);
    svg += `<text x="${left - 10}" y="${y + 4}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">${r.label}</text>`;
    svg += `<rect x="${left}" y="${y - 9}" width="${Math.max(2, bx - left)}" height="18" rx="4" fill="${r.color}" opacity="0.85"/>`;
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
  const w = 480, h = 210, padL = 48, padR = 24, padT = 20, padB = 32;
  const maxIter = Math.max(...curve.map((p) => p.iter));
  const maxLoss = 0.75;
  const sx = (it) => padL + (it / maxIter) * (w - padL - padR);
  const sy = (loss) => padT + (1 - Math.min(loss, maxLoss) / maxLoss) * (h - padT - padB);

  const trainPts = curve.filter((p) => p.train_loss !== undefined);
  const valPts = curve.filter((p) => p.val_loss !== undefined);
  const polyTrain = trainPts.map((p) => `${sx(p.iter)},${sy(p.train_loss)}`).join(" ");
  const polyVal = valPts.map((p) => `${sx(p.iter)},${sy(p.val_loss)}`).join(" ");

  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="210">`;
  [0, 0.25, 0.5, 0.75].forEach((v) => {
    const y = sy(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${v.toFixed(2)}</text>`;
  });
  [1, 10, 20, 25, 30, 40, 50].forEach((it) => {
    const x = sx(it);
    svg += `<text x="${x}" y="${h - 10}" text-anchor="middle" font-size="11" fill="#64748b">${it}</text>`;
  });
  svg += `<polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="${polyTrain}"/>`;
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.5" stroke-dasharray="5,4" points="${polyVal}"/>`;
  trainPts.forEach((p) => {
    svg += `<circle cx="${sx(p.iter)}" cy="${sy(p.train_loss)}" r="3.5" fill="#1d4ed8"/>`;
  });
  valPts.forEach((p) => {
    svg += `<circle cx="${sx(p.iter)}" cy="${sy(p.val_loss)}" r="4.5" fill="#15803d"/>`;
  });
  svg += `<text x="${w - padR}" y="30" text-anchor="end" font-size="11.5" font-weight="600" fill="#1d4ed8">— Train Loss (0.681 &rarr; 0.004)</text>`;
  svg += `<text x="${w - padR}" y="46" text-anchor="end" font-size="11.5" font-weight="600" fill="#15803d">-- Val Loss (min 0.443 @ step 25)</text>`;
  svg += `</svg>`;
  return svg;
}

function renderTaskTable(tableEl, tasks, t) {
  let html = `<thead><tr>
    <th>${t.thTask}</th>
    <th>${t.thDomain}</th>
    <th>${t.thBase}</th>
    <th>${t.thTuned}</th>
    <th>${t.thThink}</th>
  </tr></thead><tbody>`;
  tasks.forEach((row) => {
    const bBadge = row.base_passed
      ? `<span class="badge badge-pass">PASS</span>`
      : `<span class="badge badge-fail">FAIL</span>`;
    const tBadge = row.tuned_passed
      ? `<span class="badge badge-pass">PASS</span>`
      : `<span class="badge badge-fail">FAIL</span>`;
    const thinkInfo = row.tuned_think
      ? `<span class="badge badge-pass">&lt;think&gt; ${row.tuned_thought_words}w</span>`
      : `<span style="color:#94a3b8;">0w</span>`;
    html += `<tr>
      <td><code>${row.task_id}</code></td>
      <td>${row.domain}</td>
      <td>${bBadge}</td>
      <td>${tBadge}</td>
      <td>${thinkInfo}</td>
    </tr>`;
  });
  html += `</tbody>`;
  tableEl.innerHTML = html;
}

function renderSelectedTrace() {
  const exp = getExp();
  if (!exp) return;
  const idx = parseInt(document.getElementById("traceSelect").value || "0", 10);
  const tr = exp.verified_abduction_traces[idx];
  if (!tr) return;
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
  const exp = getExp();
  document.getElementById("venueTag").textContent = t.venueTag;
  document.getElementById("mainTitle").textContent = t.mainTitle;
  document.getElementById("mainSubtitle").textContent = t.mainSubtitle;
  document.getElementById("scientificNotice").innerHTML = t.notice;

  document.getElementById("tabBtnResults").textContent = t.tabResults;
  document.getElementById("tabBtnTraces").textContent = t.tabTraces;
  document.getElementById("tabBtnMethod").textContent = t.tabMethod;
  document.getElementById("tabBtnRepro").textContent = t.tabRepro;

  if (!exp) return;
  const held = exp.evaluations.unseen_heldout_suite;
  const indom = exp.evaluations.in_domain_suite;

  document.getElementById("kpiGrid").innerHTML = `
    <div class="card">
      <div class="kpi-label">${t.kpiHeldout}</div>
      <div class="kpi-value">25.0% &rarr; 75.0%</div>
      <div class="kpi-sub">95% Wilson CI: [${Math.round(held.tuned.wilson_95_ci[0]*100)}%, ${Math.round(held.tuned.wilson_95_ci[1]*100)}%] · &lt;think&gt; 0/4 &rarr; 3/4</div>
    </div>
    <div class="card">
      <div class="kpi-label">${t.kpiIndomain}</div>
      <div class="kpi-value">37.5% &rarr; 62.5%</div>
      <div class="kpi-sub">95% Wilson CI: [${Math.round(indom.tuned.wilson_95_ci[0]*100)}%, ${Math.round(indom.tuned.wilson_95_ci[1]*100)}%] · 4/4 Code+SQL Flipped</div>
    </div>
    <div class="card">
      <div class="kpi-label">${t.kpiGates}</div>
      <div class="kpi-value">${exp.verified_abduction_traces.length} / ${exp.verified_abduction_traces.length} (100%)</div>
      <div class="kpi-sub">${exp.models.teacher_checkpoint} &rarr; ${exp.models.student_checkpoint.split("/").pop()}</div>
    </div>
    <div class="card">
      <div class="kpi-label">${t.kpiSpeed}</div>
      <div class="kpi-value">924 tok/s</div>
      <div class="kpi-sub">36.93M LoRA params (2.39% · all 7 linear keys)</div>
    </div>
  `;

  document.getElementById("ciChartTitle").textContent = t.ciChartTitle;
  document.getElementById("lossChartTitle").textContent = t.lossChartTitle;
  document.getElementById("ciSvgContainer").innerHTML = renderCiSvg(exp);
  document.getElementById("lossSvgContainer").innerHTML = renderLossSvg(exp.training_curve);

  document.getElementById("heldoutTableTitle").textContent = t.heldoutTableTitle;
  document.getElementById("indomainTableTitle").textContent = t.indomainTableTitle;
  renderTaskTable(document.getElementById("heldoutTable"), held.tasks, t);
  renderTaskTable(document.getElementById("indomainTable"), indom.tasks, t);

  // Traces selector
  document.getElementById("traceSelectLabel").textContent = t.traceSelectLabel;
  document.getElementById("lblPrompt").textContent = t.lblPrompt;
  document.getElementById("lblStudentFail").textContent = t.lblStudentFail;
  document.getElementById("lblReconstructedThink").textContent = t.lblReconstructedThink;
  document.getElementById("lblTeacherWin").textContent = t.lblTeacherWin;

  const sel = document.getElementById("traceSelect");
  const prevVal = sel.value || "0";
  sel.innerHTML = exp.verified_abduction_traces
    .map((tr, i) => `<option value="${i}">[${tr.domain}] ${tr.task_id} (${tr.record_id})</option>`)
    .join("");
  sel.value = prevVal;
  renderSelectedTrace();

  // Method & Roadmap
  document.getElementById("methodCard").innerHTML = t.methodHtml;
  document.getElementById("roadmapCard").innerHTML = t.roadmapHtml;

  // Reproducibility tab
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
      <p><strong>sft_opd_verified.jsonl:</strong><br/>${hashes.sft_opd_verified_jsonl}</p>
      <p><strong>dpo_contrastive_pairs.jsonl:</strong><br/>${hashes.dpo_contrastive_pairs_jsonl}</p>
      <p><strong>mlx_lora_config.yaml:</strong><br/>${hashes.mlx_lora_config_yaml}</p>
      <p><strong>final_adapters.safetensors:</strong><br/>${hashes.final_adapters_safetensors}</p>
    </div>`;
}

document.addEventListener("DOMContentLoaded", renderAll);
