/* Matrix Studio 前端主逻辑（原生 JS，零外部依赖） */
(() => {
  const LS_KEY = "matrix_studio_graph_v1";
  const NODE_W = 236;
  const EXPANDED_W = 460;
  const EXPERT_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fb923c", "#fbbf24", "#34d399", "#2dd4bf", "#818cf8", "#f87171", "#a3e635", "#e879f9", "#60a5fa", "#facc15", "#4ade80", "#c084fc", "#fb7185"];
  const MULTI_PORTS = new Set([
    "transformer_block:hidden", "transformer_block:ctx", "linear_proj:in",
    "cross_attn_adapter:hidden", "cross_attn_adapter:context",
  ]);
  const FUSION_LABELS = { sum: "求和", mean: "平均", weighted: "加权", concat_proj: "拼接投影" };

  const state = {
    specs: {},
    defaultGlobals: {},
    knownPaths: {},
    presets: [],
    lang: (window.getLang ? window.getLang() : 'en'),
    specsZh: null, specsEn: null,
    graph: null,
    analysis: null,
    selectedNodeId: null,
    selectedEdgeId: null,
    pan: { x: 120, y: 20 },
    zoom: 0.75,
    showEdgeLabels: true,
    stackOpen: false,
    undoStack: [],
    portOffsets: {},
    nodeEls: new Map(),
    edgeEls: new Map(),
    lastVerify: null,
    lastExport: null,
    verifyRunning: false,
    importPreview: null,
    mig: { source: "", out: "", mode: "origin", dtype: "fp16", overwrite: false, post_check: false },
    exp: { target_dir: "" },
    migPolling: null,
    verCheckpoint: "",
    moeExpanded: new Set(),
    moeDemo: {},
    moeCkptPath: "",
    moeTokensStr: "",
    moeBusy: {},
    ckpt: { srcMode: "inherit", source: "", out: "", layerMode: "origin", dtype: "fp16", overwrite: false },
    lastCkptResult: null,
    selectedIds: new Set(),
    snapshots: [],
    genForm: { prompt: "你好，请用一句话介绍你自己。", ckpt: "", maxNew: 24, temp: 0.8, wrap: true, tok: "" },
    genTimer: null,
    lastGenResult: null,
  };

  const $ = (id) => document.getElementById(id);
  const viewport = $("canvas-viewport");
  const world = $("world");
  const nodesLayer = $("nodes-layer");
  const edgesGroup = $("edges-group");
  const edgeLabelsLayer = $("edge-labels-layer");
  const tempWire = $("temp-wire");

  function esc(s) {
    let raw = String(s == null ? "" : s);
    if (window.dispData) raw = window.dispData(raw);
    return raw
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function fmtParams(n) {
    n = Number(n) || 0;
    if (n >= 1e9) return (n / 1e9).toFixed(3) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  function fmtGb(g) { return Number(g || 0).toFixed(2) + " GB"; }

  function uid(prefix = "n") {
    return prefix + "_" + Math.random().toString(36).slice(2, 8);
  }

  function toast(msg, kind = "") {
    if (state.readOnlyShot) return;
    const box = $("toasts");
    const el = document.createElement("div");
    el.className = "toast " + kind;
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity .3s"; }, 3600);
    setTimeout(() => el.remove(), 4000);
  }

  function snapshot() {
    if (!state.graph) return;
    state.undoStack.push(JSON.stringify(state.graph));
    if (state.undoStack.length > 50) state.undoStack.shift();
  }

  function undo() {
    if (!state.undoStack.length) { toast(T("没有可撤销的操作")); return; }
    const prev = JSON.parse(state.undoStack.pop());
    state.graph = prev;
    if (state.selectedNodeId && !getNode(state.selectedNodeId)) state.selectedNodeId = null;
    state.selectedEdgeId = null;
    refreshAll();
    toast(T("已撤销一步"));
  }

  function saveLocal() {
    if (state.readOnlyShot) return;
    clearTimeout(saveLocal._t);
    saveLocal._t = setTimeout(() => {
      try { localStorage.setItem(LS_KEY, JSON.stringify(state.graph)); } catch (e) {}
    }, 400);
  }

  function getNode(nid) { return state.graph?.nodes.find((n) => n.id === nid) || null; }
  function getSpec(type) { return state.specs[type] || { label: type, params: [], inputs: [], outputs: [], color: "#38bdf8", category: "backbone" }; }

  function effParam(node, key, fallback = 0) {
    const v = node.params?.[key];
    if (v !== null && v !== undefined && v !== "") return v;
    const gv = state.graph.globals?.[key];
    return gv !== undefined && gv !== null ? gv : fallback;
  }

  // ==================== 初始化 ====================
  async function init() {
    const qp = new URLSearchParams(location.search);
    const qpLang = qp.get("lang");
    state.lang = (qpLang === "zh" || qpLang === "en") ? qpLang : (window.getLang ? window.getLang() : "en");
    window.__uiLang = state.lang;
    const meta = await fetch("/api/meta").then((r) => r.json());
    state.specsZh = meta.specs;
    state.specsEn = meta.specs_en || meta.specs;
    state.specs = state.lang === "en" ? state.specsEn : state.specsZh;
    state.defaultGlobals = meta.default_globals;
    state.knownPaths = meta.known_paths || {};
    state.presets = meta.presets || [];
    state.mig.source = state.knownPaths.v5_sft || "";
    state.verCheckpoint = state.knownPaths.v5_sft || "";
    state.moeCkptPath = state.knownPaths.v5_sft || "";
    state.mig.out = defaultMigOutPath();

    renderPresetSelect("playground");
    state.readOnlyShot = qp.get("shot") === "1";
    const qpPreset = qp.get("preset");
    let initial = null;
    let fromPresetParam = false;
    try {
      if (qpPreset) {
        const all = await fetch("/api/presets").then((r) => r.json());
        const target = all.presets.find((p) => p.id === qpPreset);
        if (target) { initial = JSON.parse(JSON.stringify(target.graph)); fromPresetParam = true; }
      }
    } catch (e) {}
    if (!initial) {
      try {
        const saved = localStorage.getItem(LS_KEY);
        if (saved) {
          const parsed = JSON.parse(saved);
          if (parsed && Array.isArray(parsed.nodes) && parsed.nodes.length && parsed.globals) initial = parsed;
        }
      } catch (e) {}
    }
    if (!initial) {
      const all = await fetch("/api/presets").then((r) => r.json());
      const target = all.presets.find((p) => p.id === "playground") || all.presets[0];
      initial = JSON.parse(JSON.stringify(target.graph));
    } else if (!fromPresetParam && !state.readOnlyShot) {
      setTimeout(() => toast(T("已恢复浏览器上次编辑的图（左上角可载入预设模板）")), 600);
    }
    state.graph = initial;
    if (window.innerWidth < 1120 || viewport.clientWidth < 360) {
      state.stackOpen = false;
      $("main-layout").classList.add("hide-left");
    }
    renderGlobalForm();
    renderPalette();
    bindEvents();
    window.addEventListener('resize', () => {
      clearTimeout(window._msResizeT);
      window._msResizeT = setTimeout(() => {
        if (viewport.clientWidth < 380) { $('main-layout').classList.add('hide-left'); }
        if (!state.userMovedPan) fitReadable();
      }, 200);
    });
    await refreshAll(true);
    // 可用性：本机没有检测到的预训练权重时隐藏对应快捷按钮
    if (!state.knownPaths.v5_sft) {
      for (const id of ["import-quick-sft", "ckpt-quick-sft"]) if ($(id)) $(id).style.display = "none";
    }
    if (!state.knownPaths.v5_pre) {
      for (const id of ["import-quick-pre", "ckpt-quick-pre"]) if ($(id)) $(id).style.display = "none";
    }
    if (fromPresetParam && [...$("preset-select").options].some((o) => o.value === qpPreset)) $("preset-select").value = qpPreset;
    if (qp.get("hide_topbar") === "1") document.body.classList.add("hide-topbar");
    if (qp.get("expand_only")) {
      state.moeExpanded.clear();
      for (const nid of qp.get("expand_only").split(",")) if (getNode(nid)) state.moeExpanded.add(nid);
      renderNodes(); renderEdges(); layoutClean();
    } else if (qp.get("expand_moe") === "1") {
      for (const n of state.graph.nodes) {
        if (n.type === "transformer_block" && (n.params?.ffn_type || "moe") !== "dense") state.moeExpanded.add(n.id);
      }
      renderNodes(); renderEdges(); layoutClean();
    }
    if (qp.get("hide_right") === "1") $("main-layout").classList.add("hide-right");
    if (qp.get("select")) state.selectedNodeId = qp.get("select");
    if (state.selectedNodeId) renderNodes(), renderEdges(), renderInspectorProps();
    if (qp.get("tab")) switchRightTab(qp.get("tab"));
    if (qp.get("clean") === "1") { $("main-layout").classList.add("hide-left"); }
    window.applyStaticHtml(state.lang);
    renderVramPill();
    renderOnboardBar();
    if (!state.userMovedPan) layoutClean();
    if (qp.get("focus")) {
      if (qp.get("zoom")) state.zoom = Number(qp.get("zoom")) || 0.85;
      centerOnNode(qp.get("focus"));
    } else if (qp.get("fit") === "1") {
      fitView();
    } else {
      fitReadable();
    }
    if (qp.get("demo_moe")) {
      await runMoeDemo(qp.get("demo_moe"), qp.get("demo_mode") || "sim");
    }
    if (qp.get("insp_anchor") === "1") {
      setTimeout(() => {
        const box = $("rtab-props");
        const el = document.getElementById("moe-demo-card");
        if (el && box) box.scrollTop = el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 6;
      }, 120);
    } else if (qp.get("insp_scroll")) {
      setTimeout(() => { $("rtab-props").scrollTop = Number(qp.get("insp_scroll")) || 0; }, 120);
    }
  }

  function defaultMigOutPath() {
    const base = (state.knownPaths.export_root || ".") .replace(/[\\/]+$/, "");
    return `${base}\\weights\\custom_init_${new Date().toISOString().slice(11, 19).replace(/:/g, "")}.pth`;
  }

  async function checkDefaultPresetKeys() {
    // 启动后静默跑一次轻量 analyze，无需额外请求
  }

  async function loadPresetById(pid) {
    const all = await fetch("/api/presets").then((r) => r.json());
    const p = all.presets.find((x) => x.id === pid);
    if (!p) return;
    snapshot();
    state.graph = JSON.parse(JSON.stringify(p.graph));
    renderPresetSelect(pid);
    state.selectedNodeId = null;
    state.selectedEdgeId = null;
    state.undoStack = [];
    state.moeExpanded.clear();
    state.moeDemo = {};
    refreshAll(true).then(() => { layoutClean(); fitReadable(); });
    toast(T`已载入预设：${p.name}`, "success");
  }

  // ==================== 全局表单与组件库 ====================
  const GLOBAL_FIELDS = [
    { key: "hidden_size", label: "隐藏维度 D", labelEn: "Hidden width D" },
    { key: "vocab_size", label: "词表大小 V", labelEn: "Vocab size V" },
    { key: "seq_len", label: "参考序列长度", labelEn: "Ref seq length" },
    { key: "micro_batch_size", label: "微批大小 bs", labelEn: "Micro batch bs" },
    { key: "num_attention_heads", label: "Q 注意力头数", labelEn: "Query heads Q" },
    { key: "num_key_value_heads", label: "KV 头数 (GQA)", labelEn: "KV heads (GQA)" },
    { key: "head_dim", label: "每头维度 head_dim", labelEn: "Head dim" },
    { key: "intermediate_size", label: "Dense 中间维", labelEn: "Dense inner dim" },
    { key: "num_experts", label: "专家数 E", labelEn: "Experts E" },
    { key: "num_experts_per_tok", label: "激活专家 top_k", labelEn: "Top-k experts" },
    { key: "moe_intermediate_size", label: "专家中间维", labelEn: "Expert inner dim" },
    { key: "n_shared_experts", label: "共享专家数", labelEn: "Shared experts" },
    { key: "shared_expert_intermediate_size", label: "共享专家中间维", labelEn: "Shared inner dim", span2: true },
    { key: "optimizer", label: "优化器 (显存估算)", labelEn: "Optimizer (VRAM est.)", type: "select", options: [{ value: "muon", label: "Muon (推荐)", labelEn: "Muon (recommended)" }, { value: "adamw", label: "AdamW" }], span2: true },
  ];

  function renderPresetSelect(preferred) {
    const sel = $("preset-select");
    if (!sel) return;
    const prev = preferred || sel.value;
    sel.innerHTML = state.presets.map((p) => {
      const label = state.lang === "en" && window.MatrixI18N?.PRESET_EN?.[p.id] ? window.MatrixI18N.PRESET_EN[p.id] : p.name;
      return `<option value="${esc(p.id)}">${esc(label)}</option>`;
    }).join("");
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  }

  function applyLanguage(lang) {
    state.lang = lang === "zh" ? "zh" : "en";
    window.__uiLang = state.lang;
    try { localStorage.setItem("matrix_studio_lang", state.lang); } catch (e) {}
    state.specs = state.lang === "en" ? (state.specsEn || state.specsZh) : state.specsZh;
    const rt = $("rtab-export");
    if (rt) { rt.dataset.built = "0"; rt.innerHTML = ""; }
    renderPresetSelect();
    renderGlobalForm();
    renderPalette();
    renderNodes();
    renderEdges();
    renderStackList();
    renderAllRightTabs();
    renderVramPill();
    renderOnboardBar();
    window.applyStaticHtml(state.lang);
  }

  function renderOnboardBar() {
    const bar = $("onboard-bar");
    if (!bar) return;
    let hidden = false;
    try { hidden = localStorage.getItem("ms_onboard_hide") === "1"; } catch (e) {}
    const qpHide = new URLSearchParams(location.search).get("hide_onboard") === "1";
    if (hidden || qpHide) { bar.classList.add("hidden"); return; }
    bar.classList.remove("hidden");
    bar.innerHTML = `<span class="onboard-steps">${esc(T("① 选预设或「从零新建」搭骨架 → ② 点积木或拖端口连线 → ③ 验证并导出模型"))}</span><button class="onboard-close" id="btn-close-onboard" title="×">×</button>`;
    $("btn-close-onboard").onclick = () => {
      bar.classList.add("hidden");
      if (!state.readOnlyShot) { try { localStorage.setItem("ms_onboard_hide", "1"); } catch (e) {} }
    };
  }

  function renderGlobalForm() {
    const g = state.graph.globals;
    const primaryKeys = new Set(["hidden_size", "vocab_size", "num_experts", "num_experts_per_tok"]);
    const renderField = (f) => {
      const span = f.span2 ? " span2" : "";
      const flabel = T(f.label);
      let h = `<div class="g-field${span}"><label title="${esc(flabel)}">${esc(flabel)}</label>`;
      if (f.type === "select") {
        h += `<select data-gkey="${f.key}">` + f.options.map((o) => `<option value="${o.value}" ${g[f.key] === o.value ? "selected" : ""}>${esc(T(o.label))}</option>`).join("") + `</select>`;
      } else {
        h += `<input type="number" data-gkey="${f.key}" value="${esc(g[f.key])}" step="1" />`;
      }
      return h + `</div>`;
    };
    const prim = GLOBAL_FIELDS.filter((f) => primaryKeys.has(f.key)).map(renderField).join("");
    const advList = GLOBAL_FIELDS.filter((f) => !primaryKeys.has(f.key));
    const adv = advList.map(renderField).join("")
      + T`<label class="g-check" title="Muon 动量存 CPU 内存以节省 16GB 显存"><input type="checkbox" data-gcheck="muon_momentum_cpu" ${g.muon_momentum_cpu ? "checked" : ""}/> Muon 动量放 CPU</label>`
      + T`<label class="g-check" title="重计算激活以进一步省显存"><input type="checkbox" data-gcheck="gradient_checkpointing" ${g.gradient_checkpointing ? "checked" : ""}/> 梯度检查点估算</label>`;
    $("global-form").innerHTML = prim + `<details class="adv-params g-adv"><summary>${esc(T("高级参数"))} (${advList.length})</summary><div class="global-form adv-inner">${adv}</div></details>`;
  }

  const PALETTE_GROUPS = [
    { title: "现成与中层块 (推荐直接改宽度)", types: ["transformer_block", "matrix_block", "loop_block", "nnt_block", "embed_tokens"] },
    { title: "扩散与条件积木", types: ["input_latent", "timestep_embed", "noise_pred_head"] },
    { title: "显式输入源", types: ["src_ids", "src_image", "src_audio"] },
    { title: "原子积木与表达式 (自由拼内部)", types: ["layer_norm", "activation", "conv1d_seq", "linear_proj", "binary_op", "expr_node", "dropout"] },
    { title: "归一化与连接融合", types: ["rms_norm", "cross_attn_adapter", "token_concat_inject", "merge_add", "merge_concat"] },
    { title: "视觉 / 音频编码塔", types: ["vision_encoder", "audio_encoder"] },
    { title: "输出与外挂头", types: ["lm_head", "mtp_head", "motion_bridge"] },
  ];

  function renderPalette() {
    let html = "";
    PALETTE_GROUPS.forEach((grp, gi) => {
      html += `<details class="pal-group" ${gi === 0 ? "open" : ""}><summary><span>${esc(T(grp.title))}</span><span class="pal-count">${grp.types.length}</span></summary><div class="pal-items">`;
      for (const t of grp.types) {
        const sp = getSpec(t);
        html += `<div class="palette-item" draggable="true" data-palette-type="${t}" title="${esc(sp.desc || "")}">
          <span class="palette-dot" style="background:${sp.color}"></span>
          <span class="palette-name">${esc(sp.label)}</span>
          <span class="palette-add">+</span>
        </div>`;
      }
      html += `</div></details>`;
    });
    const tpls = loadTemplates();
    if (tpls.length) {
      html += `<details class="pal-group" open><summary><span>${esc(T("我的自定义块模板"))}</span><span class="pal-count">${tpls.length}</span></summary><div class="pal-items">`;
      for (const tp of tpls) {
        html += T`<div class="palette-item" data-tpl-inst="${tp.id}" title="实例化自定义模板：${esc(tp.name)}（含 ${tp.nodes.length} 个内部节点）">
          <span class="palette-dot" style="background:#34d399"></span>
          <span class="palette-name">${esc(tp.name)}</span>
          <span class="palette-add">+</span>
        </div>`;
      }
      html += `</div></details>`;
    }
    $("palette").innerHTML = html;
  }

  // ==================== 分析刷新 ====================
  let analyzeSeq = 0;
  async function runAnalyze() {
    const seq = ++analyzeSeq;
    const res = await fetch("/api/analyze", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ graph: state.graph }),
    }).then((r) => r.json()).catch(() => null);
    if (!res || seq !== analyzeSeq || res.error) return null;
    state.analysis = res;
    return res;
  }

  async function refreshAll(initial = false) {
    await runAnalyze();
    renderNodes();
    renderEdges();
    renderStackList();
    renderAllRightTabs();
    renderVramPill();
    applyTransform();
    saveLocal();
  }

  // 仅轻量重渲染（用于参数变化，避免闪烁）
  async function refreshLight() {
    await runAnalyze();
    renderNodes();
    renderEdges();
    renderStackList();
    renderAllRightTabs();
    renderVramPill();
    applyTransform();
    saveLocal();
  }

  function renderVramPill() {
    if (!state.analysis) return;
    const v = state.analysis.stats.vram;
    const pill = $("vram-pill");
    const ratio = v.ratio;
    pill.className = "vram-pill" + (ratio > 1 ? " over" : ratio > 0.85 ? " warn" : "");
    pill.textContent = T`训练显存估算 ${v.total_gb.toFixed(1)} / ${v.budget_gb.toFixed(0)} GB`;
    pill.title = dispData(v.note);
  }

  // ==================== 节点渲染 ====================
  function barRow(label, val, maxVal, color, dimText) {
    const pct = Math.max(3, Math.min(100, (Number(val || 1) / Math.max(1, Number(maxVal || 1))) * 100));
    return `<div class="mbar-row"><span class="mbar-label">${esc(label)}</span>
      <div class="mbar-track"><div class="mbar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div>
      <span>${esc(dimText || val)}</span></div>`;
  }

  function nodeBodySummary(n, anNode) {
    const p = n.params || {};
    const outM = anNode?.outputs?.out || anNode?.outputs?.logits;
    const shapeText = outM ? (outM.kind === "logits" ? `[B, L_text, ${outM.dim}]` : `[B, ${outM.seq || "L"}, ${outM.dim}]`) : "aux head";
    if (n.type === "transformer_block") {
      const D = Number(effParam(n, "hidden_size", state.graph.globals.hidden_size));
      const ft = p.ffn_type || "moe";
      const qd = effParam(n, "num_attention_heads", 16) * effParam(n, "head_dim", 96);
      const kvd = effParam(n, "num_key_value_heads", 8) * effParam(n, "head_dim", 96);
      const ffnW = ft === "dense" ? effParam(n, "intermediate_size", 4096) : effParam(n, "moe_intermediate_size", 2048);
      const maxW = Math.max(D, qd, ffnW);
      const ftBadge = ft === "moe" ? "MoE" : ft === "hash_moe" ? "Hash-MoE" : ft === "none" ? T("纯注意力") : "Dense";
      let badges = `<span class="nbadge cyan">${ftBadge}</span><span class="nbadge">D=${D}</span>`;
      if (ft === "moe") badges += T`<span class="nbadge">${effParam(n, "num_experts", 8)}专家·top${effParam(n, "num_experts_per_tok", 2)}</span>`;
      else if (ft === "hash_moe") badges += T`<span class="nbadge">${effParam(n, "num_experts", 8)}专家·哈希</span>`;
      if (Number(effParam(n, "n_shared_experts", 0)) > 0 && ft !== "dense") badges += T`<span class="nbadge green">+${effParam(n, "n_shared_experts", 1)}共享</span>`;
      const ctxLinks = (state.graph.edges || []).filter((e) => e.target === n.id && e.targetPort === "ctx");
      if (ctxLinks.length === 1) badges += T`<span class="nbadge violet">ctx 交叉注意力</span>`;
      if (ctxLinks.length > 1) badges += T`<span class="nbadge violet">多源ctx×${ctxLinks.length}联合</span>`;
      const hiddenLinks = (state.graph.edges || []).filter((e) => e.target === n.id && e.targetPort === "hidden");
      if (hiddenLinks.length > 1) badges += T`<span class="nbadge green" title="多路输入融合：${esc(FUSION_LABELS[p.fusion_mode || 'sum'] || p.fusion_mode)}">多路并联×${hiddenLinks.length}·${esc(FUSION_LABELS[p.fusion_mode || "sum"] || T("求和"))}</span>`;
      return {
        badges,
        body: `<div class="matrix-bars">
          ${barRow("Q", qd, maxW, "#38bdf8", qd)}
          ${barRow("KV", kvd, maxW, "#818cf8", kvd)}
          ${ft !== "none" ? barRow(ft === "dense" ? "FFN" : T("专家I"), ffnW, maxW, "#22d3ee", ffnW) : T('<div style="font-size:10px;color:#a78bfa;padding:2px 0">无 FFN (Attention-only 子层)</div>')}
        </div>`,
        shapeText,
      };
    }
    if (n.type === "linear_proj") {
      const outDim = Number(p.out_dim || 64);
      const e = state.analysis?.edges || {};
      const inEdge = (state.graph.edges || []).find((ed) => ed.target === n.id && ed.targetPort === "in");
      const inDim = inEdge && e[inEdge.id] ? e[inEdge.id].dim : outDim;
      const mx = Math.max(inDim, outDim, 1);
      return {
        badges: T`<span class="nbadge cyan">投影变换</span>`,
        body: `<div class="matrix-bars">
          ${barRow(T("输入"), inDim, mx, "#64748b", inDim)}
          ${barRow(T("输出"), outDim, mx, "#818cf8", outDim)}
        </div>`,
        shapeText,
      };
    }
    if (n.type === "vision_encoder") {
      return {
        badges: T`<span class="nbadge violet">ViT 外挂</span>${p.freeze_encoder ? T('<span class="nbadge green">主干冻结</span>') : ""}`,
        body: T`图像 token 数 ≈ ${anNode?.extra?.seq_tokens ?? "—"} × ${anNode?.outputs?.out?.dim || "?"}`,
        shapeText: `[B, N_img, ${anNode?.outputs?.out?.dim || "?"}]`,
      };
    }
    if (n.type === "audio_encoder") {
      return {
        badges: T`<span class="nbadge amber">音频塔外挂</span>${p.freeze_encoder ? T('<span class="nbadge green">主干冻结</span>') : ""}`,
        body: T`音频 token 数 ≈ ${anNode?.extra?.seq_tokens ?? "—"} × ${anNode?.outputs?.out?.dim || "?"}`,
        shapeText: `[B, N_aud, ${anNode?.outputs?.out?.dim || "?"}]`,
      };
    }
    if (n.type === "embed_tokens") {
      return { badges: `<span class="nbadge cyan">Embedding</span>`, body: T`V=${effParam(n, "vocab_size", 64000)} · 共享矩阵表`, shapeText };
    }
    if (n.type === "lm_head") {
      return {
        badges: `<span class="nbadge" style="color:#f9a8d4">Logits</span>${p.tie_embeddings ? T('<span class="nbadge green">权重绑定</span>') : ""}${p.strip_injected !== false ? T('<span class="nbadge cyan">自动裁非文本</span>') : ""}`,
        body: T`输出维度 V = ${anNode?.outputs?.logits?.dim || "?"}`, shapeText,
      };
    }
    if (n.type === "cross_attn_adapter") {
      return { badges: `<span class="nbadge violet">Cross-Attn</span>`, body: T`门控 tanh(${p.gate_init ?? 0}) · ${p.num_heads || 8} 头`, shapeText };
    }
    if (n.type === "token_concat_inject") {
      return { badges: T`<span class="nbadge violet">序列注入</span>`, body: p.position === "append" ? T("拼在文本序列末尾 (append)") : T("拼在文本序列前面 (prepend)"), shapeText };
    }
    if (n.type === "merge_add") {
      return { badges: T`<span class="nbadge green">残差融合</span>`, body: `out = ${p.scale_a ?? 1}·a + ${p.scale_b ?? 1}·b${p.auto_project !== false ? T(" (自动投影)") : ""}`, shapeText };
    }
    if (n.type === "merge_concat") {
      const dm = anNode?.outputs?.out?.dim || "?";
      return { badges: `<span class="nbadge green">Concat</span>`, body: T`通道维相加 → D=${dm}`, shapeText };
    }
    if (n.type === "motion_bridge") {
      return { badges: T`<span class="nbadge green">层桥</span>`, body: T`桥宽 ${p.bridge_dim || 64}D · ${p.num_motion_channels || 9} 动作通道 · ${p.num_emotions || 16} 表情`, shapeText: `aux.motion` };
    }
    if (n.type === "mtp_head") {
      return { badges: T`<span class="nbadge green">MTP 辅助头</span>`, body: T`额外预测 depth=${p.depth || 1} · 权重 ${p.loss_weight ?? 0.3}`, shapeText: `aux.mtp_logits` };
    }
    if (n.type === "src_ids") return { badges: T`<span class="nbadge cyan">原始输入</span>`, body: T("模型输入 input_ids [B, L] (int64)"), shapeText: "[B, L] (ids)" };
    if (n.type === "src_image") return { badges: T`<span class="nbadge violet">原始输入</span>`, body: T("模型输入 pixel_values [B, C, H, W]"), shapeText: `[B, ${p.channels || 3}, H, W]` };
    if (n.type === "src_audio") return { badges: T`<span class="nbadge amber">原始输入</span>`, body: T("模型输入 audio_mel [B, n_mels, T]"), shapeText: `[B, ${p.n_mels || 80}, T]` };
    if (n.type === "layer_norm") return { badges: `<span class="nbadge">LayerNorm</span>`, body: T`weight + bias (2D 参数)`, shapeText };
    if (n.type === "activation") return { badges: `<span class="nbadge cyan">${esc((p.act || "silu").toUpperCase())}</span>`, body: T("逐元素激活 / Softmax (0 参数)"), shapeText };
    if (n.type === "dropout") return { badges: `<span class="nbadge">Dropout</span>`, body: T`训练时随机丢弃 p=${p.p ?? 0.1}`, shapeText };
    if (n.type === "conv1d_seq") {
      const od = p.out_dim || anNode?.outputs?.out?.dim || "?";
      return { badges: `<span class="nbadge cyan">Conv1D</span>`, body: T`核 k=${p.kernel_size || 3} · stride=${p.stride || 1} → ${od} 通道`, shapeText };
    }
    if (n.type === "binary_op") {
      const opSym = { mul: "a × b", add: "a + b", sub: "a - b", div: "a ÷ b", matmul: p.transpose_b !== false ? "a @ bᵀ" : "a @ b" }[p.op || "mul"] || "a op b";
      return { badges: T`<span class="nbadge green">二元算子</span>`, body: T`${opSym} · 输出维度 ${anNode?.outputs?.out?.dim || "?"}`, shapeText };
    }
    if (n.type === "expr_node") {
      const ex = String(p.expr || "a");
      return { badges: T`<span class="nbadge violet">表达式</span>`, body: `<span class="mono" style="color:#f0abfc">${esc(ex.slice(0, 34))}${ex.length > 34 ? "…" : ""}</span>`, shapeText };
    }
    if (n.type === "matrix_block") {
      const ex = anNode?.extra || {};
      const mi = ex.d_mid || p.inner_dim || "?";
      const do_ = ex.d_out || p.out_dim || anNode?.outputs?.out?.dim || "?";
      const di = ex.d_in || do_;
      const mx = Math.max(Number(di) || 1, Number(mi) || 1, Number(do_) || 1);
      return {
        badges: `<span class="nbadge cyan">${p.mode === "gated" ? T("SwiGLU 矩阵块") : T("矩阵块")}</span><span class="nbadge">${di}→${mi}→${do_}</span>${p.residual !== false ? T('<span class="nbadge green">残差</span>') : ""}`,
        body: `<div class="matrix-bars">${barRow("in", di, mx, "#64748b", di)}${barRow("mid", mi, mx, "#60a5fa", mi)}${barRow("out", do_, mx, "#34d399", do_)}</div>`,
        shapeText,
      };
    }
    if (n.type === "nnt_block") {
      const gr = Math.max(1, Math.min(Number(p.grid_rows || 4), 8));
      const gc = Math.max(1, Math.min(Number(p.grid_cols || 4), 8));
      const sh = p.share_weights !== false;
      const cm = p.channel_mode || "subspace";
      let cellsHtml = "";
      for (let r = 0; r < gr; r++) {
        for (let c = 0; c < gc; c++) {
          const bg = r === gr - 1 ? "#38bdf8" : (r === 0 ? "#a78bfa" : "#475569");
          const op = r === gr - 1 || r === 0 ? "0.95" : "0.85";
          cellsHtml += `<span style="width:11px;height:11px;border-radius:2px;background:${bg};opacity:${op};display:inline-block" title="L${gr - r}c${c}"></span>`;
        }
      }
      const badges = `<span class="nbadge" style="color:#fdba74;border-color:rgba(251,146,60,.35)">${gr}×${gc} ${esc(T("单元网格"))}</span>`
        + `<span class="nbadge cyan">${esc(T(sh ? "共享单元块" : "独立单元块"))}</span>`
        + `<span class="nbadge violet">${esc(T(cm === "subspace" ? "子空间通道" : (cm === "attention" ? "注意力通道" : "无通道")))}</span>`;
      const body = `<div style="background:#0b1526;border:1px solid rgba(148,163,184,.14);border-radius:6px;padding:6px 4px;margin-bottom:5px">
          <div style="display:grid;grid-template-columns:repeat(${gc}, 11px);gap:3px;justify-content:center">${cellsHtml}</div>
        </div>
        <div class="muted-small" style="text-align:center;font-size:10px"><b>P = ${Number(p.passes || 8)}</b> · ${esc(T("每轮底部注入并重缩放"))}</div>`;
      return { badges, body, shapeText };
    }
    if (n.type === "loop_block") {
      const loopT = p.loop_count || 4;
      const sh = p.share_weights !== false;
      const inn = p.inner_graph?.nodes?.length || 0;
      return { badges: `<span class="nbadge amber">Loop ×${loopT}</span>${sh ? T('<span class="nbadge green">共享权重</span>') : T('<span class="nbadge violet">独立权重</span>')}`, body: T`内部子图节点 ${inn} 个 · 每步迭代后把输出传回下一步`, shapeText };
    }
    if (n.type === "input_latent") return { badges: T`<span class="nbadge cyan">z_t 输入</span>`, body: T`连续潜变量/噪声，通道 C=${p.latent_channels || 64}`, shapeText: `[B, L, ${p.latent_channels || 64}]` };
    if (n.type === "timestep_embed") return { badges: T`<span class="nbadge violet">时间/步条件</span>`, body: p.use_loop_step ? T("编码循环步序号 step_idx") : T("编码扩散步 timesteps (sinusoidal+MLP)"), shapeText: `[B, 1, ${anNode?.outputs?.out?.dim || "?"}]` };
    if (n.type === "noise_pred_head") return { badges: T`<span class="nbadge" style="color:#f9a8d4">ε 预测头</span>`, body: T`输出噪声通道 ${anNode?.extra?.out_channels || p.out_channels || "?"}`, shapeText };
    if (n.type === "delta_block") {
      const d = Number(anNode?.outputs?.hidden?.dim || effParam(n, "hidden_size", state.graph.globals.hidden_size)) || 512;
      const H = Number(p.num_heads || 4) || 4;
      const hd = Number(p.head_dim || 64) || 64;
      const inner = H * hd;
      const mx = Math.max(d, inner);
      return {
        badges: `<span class="nbadge violet">Gated DeltaNet</span><span class="nbadge">${H} heads</span>${p.residual !== false ? T('<span class="nbadge green">残差</span>') : ""}`,
        body: `<div class="matrix-bars">${barRow("D", d, mx, "#38bdf8", d)}${barRow("inner", inner, mx, "#a78bfa", H + "×" + hd)}</div>`,
        shapeText: `[B, L, ${d}]`,
      };
    }
    return { badges: `<span class="nbadge">RMSNorm</span>`, body: T("RMS 归一化，不改变维度"), shapeText };
  }

  function moeEff(n, key, def) {
    const v = n.params?.[key];
    if (v !== null && v !== undefined && v !== "") return Number(v);
    const gv = state.graph.globals?.[key];
    return gv !== undefined && gv !== null ? Number(gv) : def;
  }

  function expertBarHtml(label, frac, color) {
    return `<div class="exp-bar-row" title="${label}"><span>${label}</span><div class="exp-bar-track"><div style="width:${Math.max(8, Math.min(100, frac * 100)).toFixed(0)}%;height:100%;background:${color}"></div></div></div>`;
  }

  function renderMoeCanvasSection(n, anNode) {
    if (n.type !== "transformer_block") return "";
    const ft = n.params?.ffn_type || "moe";
    if (ft === "dense") return "";
    const E = moeEff(n, "num_experts", 8);
    const NS = Math.max(0, moeEff(n, "n_shared_experts", 1));
    const D = Number(effParam(n, "hidden_size", state.graph.globals.hidden_size)) || 1536;
    const MI = moeEff(n, "moe_intermediate_size", 2048) || 2048;
    const SI = moeEff(n, "shared_expert_intermediate_size", MI) || MI;
    const demo = state.moeDemo[n.id];
    if (!state.moeExpanded.has(n.id)) {
      return T`<button class="moe-open-strip" data-moe-toggle="${n.id}" title="展开查看每个专家的 gate/up/down 矩阵与路由分配">▸ 展开 ${E} 个专家矩阵${NS ? T` + ${NS} 共享专家` : ""}</button>`;
    }
    const maxCnt = demo ? Math.max(1, ...demo.experts.map((e) => e.count || 0)) : 1;
    let html = T`<div class="moe-panel">
      <div class="moe-router-label">
        <span>${ft === "hash_moe" ? T("Hash 路由条 (token_id % ") + E + ")" : T("Router Gate 输出维度 ") + E + T(" (Sqrt-Softplus 路由)")}</span>
        <button class="link-btn" data-moe-toggle="${n.id}" style="font-size:10px">收起 ▾</button>
      </div>
      <div class="moe-router-bar">` + Array.from({ length: Math.min(E, 64) }, (_, i) =>
        T`<div class="moe-router-seg" style="background:${EXPERT_COLORS[i % EXPERT_COLORS.length]}" title="专家 ${i}">#${i}</div>`).join("") + `</div>`;

    html += `<div class="exp-grid-canvas">`;
    const showE = Math.min(E, 64);
    for (let i = 0; i < showE; i++) {
      const c = EXPERT_COLORS[i % EXPERT_COLORS.length];
      const ed = demo?.experts?.find((x) => x.id === i);
      const cnt = ed ? ed.count : null;
      const hit = cnt !== null && cnt !== undefined && cnt > 0;
      const loadPct = cnt !== null && cnt !== undefined ? (cnt / maxCnt) * 100 : 0;
      html += T`<div class="exp-box${hit ? " hit" : ""}" data-moe-detail="${n.id}" title="专家 #${i}: gate_proj ${D}×${MI}, up_proj ${D}×${MI}, down_proj ${MI}×${D}${ed ? T` | 演示命中 ${cnt} tokens` : ""}">
        <div class="exp-head"><span style="color:${c}">● #${i}</span><span style="color:#94a3b8;font-size:9px">${cnt !== null && cnt !== undefined ? "×" + cnt : ""}</span></div>
        <div class="exp-bars">
          ${expertBarHtml("G", MI / Math.max(D, MI), c)}
          ${expertBarHtml("U", MI / Math.max(D, MI), c)}
          ${expertBarHtml("D", MI / Math.max(D, MI), "#64748b")}
        </div>
        <div class="exp-dim-txt">${D}↔${MI}</div>
        <div class="exp-load-track"><div style="width:${loadPct.toFixed(0)}%;height:100%;background:${c}"></div></div>
      </div>`;
    }
    html += `</div>`;
    if (E > 64) html += T`<div class="muted-small" style="margin-top:4px">其余 ${E - 64} 个专家省略绘制（共 ${E} 个专家）</div>`;

    if (NS > 0) {
      html += T`<div class="moe-shared-wrap"><div class="moe-shared-title">共享专家 shared_experts × ${NS}（所有 token 始终激活，不经路由选择）</div><div style="display:grid;grid-template-columns:repeat(${Math.min(NS, 4)},1fr);gap:5px">`;
      for (let s = 0; s < Math.min(NS, 4); s++) {
        html += T`<div style="border:1px solid rgba(52,211,153,.3);border-radius:5px;padding:4px 6px">
          <div style="font-size:10px;color:#6ee7b7;font-family:var(--mono);font-weight:700">共享 #${s}</div>
          <div class="exp-bars">${expertBarHtml("G", SI / Math.max(D, SI), "#34d399")}${expertBarHtml("U", SI / Math.max(D, SI), "#34d399")}${expertBarHtml("D", SI / Math.max(D, SI), "#10b981")}</div>
          <div class="exp-dim-txt">${D}↔${SI}</div>
        </div>`;
      }
      html += `</div></div>`;
    }

    const demoLine = demo ? `<div style="font-size:9.5px;color:#a7f3d0;margin-top:5px">${esc(T(demo.mode === "simulated" ? "模拟路由演示：共 " : "真实路由演示：共 ") + (demo.tokens_used?.length || demo.per_token?.length || 0) + T(" 个采样 token 的专家命中分布已标在卡片上"))}</div>` : "";
    html += T`<div class="moe-ctrl-row">
      <button class="mini-btn" data-moe-demo="sim" data-nid="${n.id}">模拟路由</button>
      <button class="mini-btn" data-moe-demo="real" data-nid="${n.id}" title="mmap 只读 V5 权重的真实 Router 与词嵌入行做专家分配">真实 V5 路由实测</button>
      <button class="mini-btn" data-moe-detail="${n.id}">右侧专家详情</button>
    </div>${demoLine}</div>`;
    return html;
  }

  function renderPortsHtml(n) {
    const spec = getSpec(n.type);
    const inPorts = spec.inputs || [];
    const outPorts = spec.outputs || [];
    let html = "";
    const topIns = inPorts.filter((p) => (p.side || "top") === "top");
    if (topIns.length) {
      html += `<div class="ports-top" style="position:relative;height:24px">`;
      topIns.forEach((p, i) => {
        const leftPct = ((i + 1) / (topIns.length + 1)) * 100;
        html += T`<div class="port-handle in" data-port-node="${n.id}" data-port-id="${p.id}" data-port-dir="in" data-side="top"
          title="输入端口: ${esc(p.label)}（从输出端口拖线到此）" style="left:${leftPct}%;top:6px;--port-color:${getSpec(n.type).color}"></div>
          <div style="position:absolute;left:${leftPct}%;top:13px;transform:translateX(-50%);font-size:9px;font-family:var(--mono);color:#94a3b8;pointer-events:none">${esc(p.id)}</div>`;
      });
      html += `</div>`;
    }
    const leftIns = inPorts.filter((p) => p.side === "left");
    if (leftIns.length) {
      html += `<div style="padding:1px 0 3px 0;border-bottom:1px dashed rgba(148,163,184,0.1)">`;
      for (const p of leftIns) {
        html += T`<div style="position:relative;height:20px;display:flex;align-items:center;padding-left:14px;font-size:10px;color:#a5b4fc">
          <div class="port-handle in" data-port-node="${n.id}" data-port-id="${p.id}" data-port-dir="in" data-side="left"
            title="输入端口: ${esc(p.label)}（从外挂编码器右侧输出拖线到此）" style="left:0px;top:50%;--port-color:#a78bfa"></div>
          <span>${esc(p.label)}</span>
        </div>`;
      }
      html += `</div>`;
    }
    return html;
  }

  function renderOutputsStrip(n) {
    const spec = getSpec(n.type);
    const outPorts = spec.outputs || [];
    if (!outPorts.length) return "";
    const bottomOuts = outPorts.filter((p) => (p.side || "bottom") === "bottom");
    const rightOuts = outPorts.filter((p) => p.side === "right");
    let html = `<div style="position:relative;height:24px;border-top:1px solid rgba(148,163,184,0.08)">`;
    bottomOuts.forEach((p, i) => {
      const leftPct = ((i + 1) / (bottomOuts.length + 1)) * 100;
      html += T`<div style="position:absolute;left:${leftPct}%;top:4px;transform:translateX(-50%);font-size:9px;font-family:var(--mono);color:#94a3b8;pointer-events:none">${esc(p.label)}</div>
        <div class="port-handle out" data-port-node="${n.id}" data-port-id="${p.id}" data-port-dir="out" data-side="bottom"
          title="输出端口: ${esc(p.label)}（按住拖到目标输入端口）" style="left:${leftPct}%;top:18px;--port-color:${getSpec(n.type).color}"></div>`;
    });
    rightOuts.forEach((p, i) => {
      html += T`<div style="position:absolute;right:12px;top:50%;transform:translateY(-50%);font-size:9px;font-family:var(--mono);color:#c4b5fd;pointer-events:none">${esc(p.label)} →</div>
        <div class="port-handle out" data-port-node="${n.id}" data-port-id="${p.id}" data-port-dir="out" data-side="right"
          title="输出端口: ${esc(p.label)}（按住拖到主干层的 ctx 输入端口）" style="left:100%;top:50%;--port-color:${getSpec(n.type).color}"></div>`;
    });
    html += `</div>`;
    return html;
  }

  function renderNodes() {
    const an = state.analysis;
    const nodeErrMap = {};
    if (an) {
      for (const iss of an.issues) {
        if (iss.level === "error" && iss.node_id) {
          if (!nodeErrMap[iss.node_id]) nodeErrMap[iss.node_id] = [];
          nodeErrMap[iss.node_id].push(iss.message);
        }
      }
    }
    const oldScroll = { pan: { ...state.pan }, zoom: state.zoom };
    nodesLayer.innerHTML = "";
    state.nodeEls.clear();
    for (const n of state.graph.nodes) {
      const spec = getSpec(n.type);
      const anNode = an?.nodes?.[n.id];
      const summ = nodeBodySummary(n, anNode);
      const errs = nodeErrMap[n.id] || [];
      const execIdx = anNode?.exec_index;
      const isBlock = n.type === "transformer_block";
      const card = document.createElement("div");
      card.className = "node-card" + (state.moeExpanded.has(n.id) ? " moe-open" : "") + (state.selectedNodeId === n.id ? " selected" : "") + (state.selectedIds.has(n.id) ? " multi-selected" : "") + (errs.length ? " has-error" : "");
      card.dataset.nid = n.id;
      card.style.left = n.x + "px";
      card.style.top = n.y + "px";
      card.style.setProperty("--node-color", spec.color);
      const leftInCount = (spec.inputs || []).filter((p) => p.side === "left").length;

      let moveBtns = "";
      if (isBlock) {
        moveBtns = T`<button class="node-move-btn" data-act="up" title="在主干中上移一层（重排执行顺序）">↑</button>
          <button class="node-move-btn" data-act="down" title="在主干中下移一层（重排执行顺序）">↓</button>`;
      }
      const execBadge = isBlock && execIdx !== undefined && execIdx !== null ? T`<span class="nbadge cyan" title="当前执行顺序第 ${execIdx + 1} 个 Transformer 层">执行#${execIdx + 1}</span>` : "";
      const originBadge = isBlock && n.params?.origin_layer_id !== null && n.params?.origin_layer_id !== undefined && n.params?.origin_layer_id !== ""
        ? T`<span class="nbadge violet" title="继承权重时对应源模型的第 ${n.params.origin_layer_id + 1} 层 (index ${n.params.origin_layer_id})">源L${n.params.origin_layer_id}</span>` : "";
      const ctxPortHeightNote = leftInCount ? "" : "";

      card.innerHTML = T`
        <div class="node-head">
          <span style="width:7px;height:7px;border-radius:50%;background:${spec.color};flex-shrink:0"></span>
          <input class="node-title" data-title-node="${n.id}" value="${esc(n.name || spec.label)}" title="双击或点击改名" />
          ${errs.length ? `<span class="node-err-mark" title="${esc(errs.join("\n"))}">!</span>` : ""}
          ${moveBtns}
          <button class="node-del-btn" data-act="del" title="删除节点 (Delete)">×</button>
        </div>
        ${renderPortsHtml(n)}
        <div class="node-badges">${execBadge}${originBadge}${summ.badges}</div>
        <div class="node-body">${summ.body}</div>
        ${renderMoeCanvasSection(n, anNode)}
        <div class="node-foot"><span>${fmtParams(anNode?.params_total || 0)}</span><span class="shape">${esc(summ.shapeText)}</span></div>
        ${renderOutputsStrip(n)}
      `;
      nodesLayer.appendChild(card);
      state.nodeEls.set(n.id, card);
    }
    measurePorts();
    updateSelBar();
    updateEmptyHint();
  }

  function measurePorts() {
    state.portOffsets = {};
    for (const n of state.graph.nodes) {
      const card = state.nodeEls.get(n.id);
      if (!card) continue;
      n._h = card.offsetHeight || 120;
      const offs = {};
      const handles = card.querySelectorAll(".port-handle");
      for (const h of handles) {
        let x = 0, y = 0, el = h;
        while (el && el !== card) {
          x += el.offsetLeft;
          y += el.offsetTop;
          el = el.offsetParent;
        }
        // handle 使用 CSS transform translate(-50%,-50%) 居中，offsetLeft/Top 即为其圆心坐标
        const dir = h.dataset.side;
        const normal = dir === "top" ? [0, -1] : dir === "bottom" ? [0, 1] : dir === "left" ? [-1, 0] : [1, 0];
        const key = `${h.dataset.portDir}:${h.dataset.portId}`;
        offs[key] = { x: n.x + x, y: n.y + y, nx: normal[0], ny: normal[1] };
      }
      state.portOffsets[n.id] = offs;
    }
  }

  // ==================== 连线渲染 ====================
  function edgeStyleFor(ed, info) {
    const mismatch = info?.mismatch;
    const mod = info?.modality || "text";
    let color = "#38bdf8";
    if (mismatch) color = "#f87171";
    else if (mod === "vision") color = "#a78bfa";
    else if (mod === "audio") color = "#fbbf24";
    else if (mod === "control") color = "#4ade80";
    else if (mod === "mixed") color = "#67e8f9";
    const dim = info?.dim || 512;
    const w = Math.max(1.8, Math.min(16, 1.6 + 6.8 * Math.sqrt(Math.min(dim, 160000) / 1536)));
    return { color, w, dim, mismatch };
  }

  function getPortPos(nid, portId, dir) {
    const offs = state.portOffsets[nid];
    if (offs && offs[`${dir}:${portId}`]) return offs[`${dir}:${portId}`];
    const n = getNode(nid);
    if (!n) return { x: 0, y: 0, nx: 1, ny: 0 };
    return { x: n.x + NODE_W / 2, y: n.y + (dir === "out" ? 100 : 0), nx: 0, ny: dir === "out" ? 1 : -1 };
  }

  function bezierGeom(p1, p2) {
    const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const k = Math.max(32, Math.min(190, dist * 0.42));
    const c1 = { x: p1.x + p1.nx * k, y: p1.y + p1.ny * k };
    const c2 = { x: p2.x + p2.nx * k, y: p2.y + p2.ny * k };
    const d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} C ${c1.x.toFixed(1)} ${c1.y.toFixed(1)}, ${c2.x.toFixed(1)} ${c2.y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
    const mx = 0.125 * p1.x + 0.375 * c1.x + 0.375 * c2.x + 0.125 * p2.x;
    const my = 0.125 * p1.y + 0.375 * c1.y + 0.375 * c2.y + 0.125 * p2.y;
    let tx = p2.x - c2.x, ty = p2.y - c2.y;
    const tl = Math.hypot(tx, ty) || 1;
    tx /= tl; ty /= tl;
    return { d, mx, my, tx, ty };
  }

  function renderEdges() {
    const edges = state.graph.edges || [];
    const validIds = new Set(edges.map((e) => e.id));
    for (const [eid, refs] of state.edgeEls.entries()) {
      if (!validIds.has(eid)) {
        refs.hit.remove(); refs.path.remove(); refs.arrow.remove(); refs.pill.remove();
        state.edgeEls.delete(eid);
      }
    }
    const svgNS = "http://www.w3.org/2000/svg";
    for (const e of edges) {
      let refs = state.edgeEls.get(e.id);
      if (!refs) {
        const path = document.createElementNS(svgNS, "path");
        path.setAttribute("class", "edge-path");
        const hit = document.createElementNS(svgNS, "path");
        hit.setAttribute("class", "edge-hit");
        const arrow = document.createElementNS(svgNS, "polygon");
        const pill = document.createElement("div");
        pill.className = "edge-pill";
        edgesGroup.appendChild(path);
        edgesGroup.appendChild(hit);
        edgesGroup.appendChild(arrow);
        edgeLabelsLayer.appendChild(pill);
        refs = { path, hit, arrow, pill };
        state.edgeEls.set(e.id, refs);
      }
      refs.hit.dataset.eid = e.id;
      refs.path.dataset.eid = e.id;
      refs.pill.dataset.eid = e.id;
      const info = state.analysis?.edges?.[e.id];
      const st = edgeStyleFor(e, info);
      const selected = state.selectedEdgeId === e.id;
      refs.path.setAttribute("stroke", st.color);
      refs.path.setAttribute("stroke-width", selected ? st.w + 3 : st.w);
      refs.path.setAttribute("stroke-opacity", selected ? "1" : "0.78");
      refs.path.setAttribute("stroke-dasharray", st.mismatch ? "7 5" : (info?.skip ? "12 7" : ""));
      refs.hit.setAttribute("stroke-width", Math.max(16, st.w + 8));
      refs.arrow.setAttribute("fill", st.color);
      refs.pill.className = "edge-pill" + (selected ? " selected" : "") + (st.mismatch ? " mismatch" : "");
      refs.pill.style.borderColor = selected ? "" : st.color + "66";
      refs.pill.style.color = st.mismatch ? "" : "#e2e8f0";
      refs.pill.textContent = st.mismatch ? `⚠ ${st.dim}` : String(st.dim);
      refs.pill.title = T`连线 ${e.source} → ${e.target} · ${info?.shape || ""} · 点击查看/删除`;
      refs.pill.style.display = state.showEdgeLabels ? "" : "none";
      updateOneEdgeGeometry(e.id);
    }
  }

  function updateOneEdgeGeometry(eid) {
    const e = (state.graph.edges || []).find((x) => x.id === eid);
    const refs = state.edgeEls.get(eid);
    if (!e || !refs) return;
    const p1 = getPortPos(e.source, e.sourcePort, "out");
    const p2 = getPortPos(e.target, e.targetPort, "in");
    const g = bezierGeom(p1, p2);
    refs.path.setAttribute("d", g.d);
    refs.hit.setAttribute("d", g.d);
    const info = state.analysis?.edges?.[eid];
    const w = edgeStyleFor(e, info).w;
    const asz = Math.max(7, Math.min(15, w * 1.15));
    const bw = asz * 0.58;
    const tipX = p2.x, tipY = p2.y;
    const bx = tipX - g.tx * asz, by = tipY - g.ty * asz;
    const px = -g.ty, py = g.tx;
    refs.arrow.setAttribute("points", `${tipX.toFixed(1)},${tipY.toFixed(1)} ${(bx + px * bw).toFixed(1)},${(by + py * bw).toFixed(1)} ${(bx - px * bw).toFixed(1)},${(by - py * bw).toFixed(1)}`);
    refs.pill.style.left = g.mx + "px";
    refs.pill.style.top = g.my + "px";
  }

  function updateAllEdgeGeometry() {
    for (const eid of state.edgeEls.keys()) updateOneEdgeGeometry(eid);
  }

  function applyTransform() {
    world.style.transform = `translate(${state.pan.x}px, ${state.pan.y}px) scale(${state.zoom})`;
    viewport.style.backgroundSize = `${24 * state.zoom}px ${24 * state.zoom}px`;
    viewport.style.backgroundPosition = `${state.pan.x}px ${state.pan.y}px`;
    $("btn-zoom-reset").textContent = Math.round(state.zoom * 100) + "%";
  }

  function screenToWorld(clientX, clientY) {
    const rect = viewport.getBoundingClientRect();
    return {
      x: (clientX - rect.left - state.pan.x) / state.zoom,
      y: (clientY - rect.top - state.pan.y) / state.zoom,
    };
  }

  function fitReadable() {
    const nodes = state.graph.nodes;
    if (!nodes.length) return;
    measurePorts();
    const mainSeq = mainChainSequence();
    const seq = mainSeq.length ? mainSeq : nodes;
    const firstN = seq.slice(0, Math.min(seq.length, 4));
    const lastN = firstN[firstN.length - 1];
    const cutY = (lastN.y || 0) + (state.nodeEls.get(lastN.id)?.offsetHeight || 200);
    const minMainX = Math.min(...firstN.map((n) => n.x));
    const maxMainX = Math.max(...firstN.map((n) => n.x + (state.nodeEls.get(n.id)?.offsetWidth || NODE_W)));

    let minX = minMainX, maxX = maxMainX, minY = firstN[0].y, maxY = cutY;
    for (const n of nodes) {
      if (n.y >= minY - 40 && n.y <= cutY) {
        const w = state.nodeEls.get(n.id)?.offsetWidth || NODE_W;
        const h = state.nodeEls.get(n.id)?.offsetHeight || 150;
        minX = Math.min(minX, n.x); maxX = Math.max(maxX, n.x + w);
        maxY = Math.max(maxY, Math.min(cutY + 120, n.y + h));
      }
    }
    const bw = Math.max(260, maxX - minX), bh = Math.max(240, maxY - minY);
    const vw = viewport.clientWidth, vh = viewport.clientHeight;
    const topSafe = 108, bottomSafe = 70;
    const z = Math.max(0.38, Math.min(0.9, Math.min((vw - 50) / bw, (vh - topSafe - bottomSafe) / bh)));
    state.zoom = z;
    state.pan.x = vw / 2 - (minX + bw / 2) * z;
    state.pan.y = topSafe - minY * z + 4;
    applyTransform();
  }

  function fitView() {
    const nodes = state.graph.nodes;
    if (!nodes.length) return;
    measurePorts();
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      const w = state.nodeEls.get(n.id)?.offsetWidth || (state.moeExpanded.has(n.id) ? EXPANDED_W : NODE_W);
      minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + w); maxY = Math.max(maxY, n.y + (n._h || 130));
    }
    const bw = maxX - minX, bh = maxY - minY;
    const vw = viewport.clientWidth, vh = viewport.clientHeight;
    const z = Math.max(0.1, Math.min(1.2, Math.min((vw - 70) / Math.max(1, bw), (vh - 150) / Math.max(1, bh))));
    state.zoom = z;
    state.pan.x = vw / 2 - (minX + bw / 2) * z;
    state.pan.y = 100 - minY * z + Math.max(0, (vh - 170 - bh * z) / 2);
    applyTransform();
  }

  function centerOnNode(nid) {
    const n = getNode(nid);
    if (!n) return;
    const vw = viewport.clientWidth, vh = viewport.clientHeight;
    const cw = state.nodeEls.get(nid)?.offsetWidth || (state.moeExpanded.has(nid) ? EXPANDED_W : NODE_W);
    state.pan.x = vw / 2 - (n.x + cw / 2) * state.zoom;
    state.pan.y = vh / 2 - (n.y + 60) * state.zoom;
    applyTransform();
  }

  // ==================== 层栈与重排 ====================
  function renderStackList() {
    const an = state.analysis;
    if (!an) return;
    const rows = an.block_order.map((bid, idx) => {
      const n = getNode(bid);
      if (!n) return "";
      const ft = n.params?.ffn_type || "moe";
      const orig = n.params?.origin_layer_id;
      return T`<div class="stack-row" draggable="true" data-stack-id="${bid}">
        <span style="color:#64748b;font-size:11px">⠿</span>
        <span class="stack-idx">#${idx + 1}</span>
        <span class="stack-name" data-select-node="${bid}" title="点击选中该层并在右侧查看矩阵细节">${esc(n.name || bid)}</span>
        ${orig !== null && orig !== undefined && orig !== "" ? T`<span class="stack-origin" title="继承源权重第 ${orig} 层">L${orig}</span>` : T`<span class="stack-origin" title="新插入的层，无原层身份">NEW</span>`}
        <select class="stack-ffn" data-stack-ffn="${bid}" title="该层 FFN 类型">
          <option value="moe" ${ft === "moe" ? "selected" : ""}>MoE</option>
          <option value="hash_moe" ${ft === "hash_moe" ? "selected" : ""}>Hash-MoE</option>
          <option value="dense" ${ft === "dense" ? "selected" : ""}>Dense</option>
          <option value="none" ${ft === "none" ? "selected" : ""}>仅Attn</option>
        </select>
      </div>`;
    }).join("");
    $("stack-list").innerHTML = rows || T`<div class="hint-text" style="padding:8px">当前图中没有 Transformer 主干层</div>`;
  }

  function uniqueEdgeId() { return uid("e"); }

  function reorderBlocksTo(newIds, relayout = true) {
    const an = state.analysis;
    if (!an) return;
    const oldIds = an.block_order.slice();
    if (oldIds.length < 2) return;
    const oldSet = new Set(oldIds);
    const isBlockNode = (nid) => getNode(nid)?.type === "transformer_block";
    const edges = state.graph.edges;

    // 保存链头非 block 入边与链尾到最终 norm/lm_head 的出口
    const firstOld = oldIds[0], lastOld = oldIds[oldIds.length - 1];
    let entrySources = edges.filter((e) => e.target === firstOld && e.targetPort === "hidden" && !oldSet.has(e.source))
      .map((e) => ({ source: e.source, sourcePort: e.sourcePort }));
    if (!entrySources.length) {
      const emb = state.graph.nodes.find((n) => n.type === "embed_tokens");
      if (emb) entrySources = [{ source: emb.id, sourcePort: "out" }];
    }
    const finalNormIds = new Set(state.graph.nodes.filter((n) => n.type === "rms_norm" && an.nodes[n.id]?.is_final_norm).map((n) => n.id));
    let exitTargets = edges.filter((e) => e.source === lastOld && e.target !== e.source && e.targetPort !== "ctx")
      .filter((e) => ["in", "hidden", "a", "main"].includes(e.targetPort))
      .filter((e) => getNode(e.target)?.type !== "motion_bridge" && getNode(e.target)?.type !== "cross_attn_adapter")
      .map((e) => ({ target: e.target, targetPort: e.targetPort }));
    if (!exitTargets.length) {
      const fn = state.graph.nodes.find((n) => n.id === (state.graph.nodes.find((x) => x.type === "rms_norm" && an.nodes[x.id]?.is_final_norm)?.id));
      if (fn) exitTargets = [{ target: fn.id, targetPort: "in" }];
    }

    // 移除 block→block 主干直连、链头旧入边、链尾旧主干出口；保留 motion_bridge 等旁路抽头
    const keep = [];
    const exitSet = new Set(exitTargets.map((t) => t.target + "|" + t.targetPort));
    for (const e of edges) {
      if (oldSet.has(e.source) && oldSet.has(e.target) && e.targetPort === "hidden") continue;
      if (e.target === firstOld && e.targetPort === "hidden" && !oldSet.has(e.source)) continue;
      if (e.source === lastOld && exitSet.has(e.target + "|" + e.targetPort)) continue;
      keep.push(e);
    }
    let seq = 0;
    const pushLink = (s, sp, t, tp) => keep.push({ id: uniqueEdgeId() + "_" + (++seq), source: s, sourcePort: sp, target: t, targetPort: tp });
    for (const es of entrySources) pushLink(es.source, es.sourcePort, newIds[0], "hidden");
    for (let i = 0; i < newIds.length - 1; i++) pushLink(newIds[i], "out", newIds[i + 1], "hidden");
    for (const et of exitTargets) pushLink(newIds[newIds.length - 1], "out", et.target, et.targetPort);
    state.graph.edges = keep;

    if (relayout) {
      const oldBlocks = oldIds.map(getNode).filter(Boolean);
      const xs = oldBlocks.map((n) => n.x).sort((a, b) => a - b);
      const baseX = xs.length ? xs[Math.floor(xs.length / 2)] : 620;
      const baseY = oldBlocks.length ? Math.min(...oldBlocks.map((n) => n.y)) : 190;
      const step = 148;
      newIds.forEach((bid, i) => {
        const n = getNode(bid);
        if (n) { n.x = baseX; n.y = baseY + i * step; }
      });
    }
  }

  function moveBlockBy(nid, delta) {
    if (!state.analysis) return;
    const order = state.analysis.block_order.slice();
    const idx = order.indexOf(nid);
    if (idx < 0) return;
    const ni = Math.max(0, Math.min(order.length - 1, idx + delta));
    if (ni === idx) return;
    snapshot();
    order.splice(idx, 1);
    order.splice(ni, 0, nid);
    reorderBlocksTo(order, true);
    refreshLight().then(() => layoutClean());
    toast(T`已将层移动到执行位置 #${ni + 1}（origin_layer_id 不变）`);
  }

  function wireSequentialChain() {
    snapshot();
    const an = state.analysis;
    let order = an.block_order.slice();
    const emb = state.graph.nodes.find((n) => n.type === "embed_tokens");
    let norm = state.graph.nodes.find((n) => n.type === "rms_norm" && an.nodes[n.id]?.is_final_norm)
      || state.graph.nodes.find((n) => n.type === "rms_norm");
    const lms = state.graph.nodes.filter((n) => n.type === "lm_head");
    const blockSet = new Set(order);
    state.graph.edges = state.graph.edges.filter((e) => {
      // 清理主干链相关旧边（保留 ctx 交叉注意力与 motion_bridge 等旁路抽头）
      if (emb && e.source === emb.id && blockSet.has(e.target)) return false;
      if (blockSet.has(e.source) && blockSet.has(e.target) && e.targetPort === "hidden") return false;
      if (norm && blockSet.has(e.source) && e.target === norm.id && e.targetPort === "in") return false;
      return true;
    });
    let k = 0;
    const link = (s, sp, t, tp) => state.graph.edges.push({ id: uniqueEdgeId() + "_w" + (++k), source: s, sourcePort: sp, target: t, targetPort: tp });
    if (emb && order.length) link(emb.id, "out", order[0], "hidden");
    for (let i = 0; i < order.length - 1; i++) link(order[i], "out", order[i + 1], "hidden");
    if (norm) {
      if (order.length) link(order[order.length - 1], "out", norm.id, "in");
      for (const lm of lms) link(norm.id, "out", lm.id, "hidden");
    } else if (order.length) {
      for (const lm of lms) link(order[order.length - 1], "out", lm.id, "hidden");
    }
    refreshLight();
    toast(T("已按当前层栈顺序串联主干（保留 ctx 与层桥旁路连接）"), "success");
  }

  // ==================== 增删改节点与连线 ====================
  function addNodeOfType(type, wx, wy) {
    snapshot();
    const spec = getSpec(type);
    const id = uid(type === "transformer_block" ? "blk" : "n");
    let params = {};
    for (const f of spec.params) params[f.key] = f.default;
    if (type === "transformer_block") params.origin_layer_id = null;
    const n = { id, type, name: spec.label + (type === "transformer_block" ? T` (新增)` : ""), x: Math.round(wx), y: Math.round(wy), params };
    state.graph.nodes.push(n);
    state.selectedNodeId = id;
    state.selectedEdgeId = null;

    let insertedOnMain = false;
    if (type === "transformer_block" && state.analysis) {
      // 自动把新层插入主干末端（最后一个 block 与下游主干节点之间）
      const blocks = state.analysis.block_order.slice();
      if (blocks.length) {
        const lastId = blocks[blocks.length - 1];
        const lastNode = getNode(lastId);
        n.x = lastNode.x;
        n.y = lastNode.y + 148;
        const downstream = state.graph.edges.filter((e) => e.source === lastId && e.target !== n.id && e.targetPort !== "ctx"
          && ["in", "hidden", "a", "main"].includes(e.targetPort)
          && getNode(e.target)?.type !== "motion_bridge" && getNode(e.target)?.type !== "cross_attn_adapter");
        if (downstream.length) {
          const targets = downstream.map((e) => ({ target: e.target, targetPort: e.targetPort }));
          const dIds = new Set(downstream.map((e) => e.id));
          state.graph.edges = state.graph.edges.filter((e) => !dIds.has(e.id));
          state.graph.edges.push({ id: uniqueEdgeId(), source: lastId, sourcePort: "out", target: id, targetPort: "hidden" });
          for (const t of targets) state.graph.edges.push({ id: uniqueEdgeId(), source: id, sourcePort: "out", target: t.target, targetPort: t.targetPort });
          insertedOnMain = true;
        }
      }
    }
    refreshLight().then(() => {
      if (insertedOnMain) centerOnNode(n.id);
      renderInspectorProps();
    });
    toast(type === "transformer_block" ? T("已新增一层并自动接入主干末端（origin_layer_id=空，可在属性中指定）") : T`已添加「${spec.label}」，请从端口拖线连接`);
  }

  function centerOnNewNodeIfNeeded(n) {
    // 保持在当前视口，不做强制跳跃
  }

  function deleteNode(nid) {
    snapshot();
    state.graph.nodes = state.graph.nodes.filter((n) => n.id !== nid);
    state.graph.edges = state.graph.edges.filter((e) => e.source !== nid && e.target !== nid);
    if (state.selectedNodeId === nid) state.selectedNodeId = null;
    refreshLight();
    toast(T("已删除节点及其相连连线"));
  }

  function cloneNode(nid) {
    const src = getNode(nid);
    if (!src) return;
    snapshot();
    const copyNode = JSON.parse(JSON.stringify(src));
    copyNode.id = uid("c");
    copyNode.x = src.x + 60;
    copyNode.y = src.y + 40;
    copyNode.name = (src.name || T("节点")) + T(" 副本");
    if (copyNode.params && copyNode.type === "transformer_block") copyNode.params.origin_layer_id = null;
    state.graph.nodes.push(copyNode);
    state.selectedNodeId = copyNode.id;
    refreshLight();
    toast(T("已克隆节点（新层 origin_layer_id 已置空，避免误继承）"));
  }

  function connectPorts(s, sp, t, tp) {
    if (s === t) { toast(T("不允许节点直接连接自身形成环"), "error"); return; }
    const tn = getNode(t);
    if (!tn) return;
    const targetSpec = (getSpec(tn.type).inputs || []).find((p) => p.id === tp);
    if (!targetSpec) { toast(T("目标端口无效"), "error"); return; }
    const sourceSpec = (getSpec(getNode(s).type).outputs || []).find((p) => p.id === sp);
    if (!sourceSpec) { toast(T("源端口无效"), "error"); return; }
    const isMulti = MULTI_PORTS.has(tn.type + ":" + tp);
    const dup = state.graph.edges.some((e) => e.source === s && e.sourcePort === sp && e.target === t && e.targetPort === tp);
    if (dup) { toast(T("这条连接已经存在，无需重复连接")); return; }
    snapshot();
    if (isMulti) {
      state.graph.edges.push({ id: uniqueEdgeId(), source: s, sourcePort: sp, target: t, targetPort: tp });
      const cnt = state.graph.edges.filter((e) => e.target === t && e.targetPort === tp).length;
      toast(cnt > 1 ? T`已添加第 ${cnt} 路输入（并联/跳连）；融合方式可在该层属性中调整` : T("已建立连接"));
    } else {
      state.graph.edges = state.graph.edges.filter((e) => !(e.target === t && e.targetPort === tp));
      state.graph.edges.push({ id: uniqueEdgeId(), source: s, sourcePort: sp, target: t, targetPort: tp });
      toast(T("已建立连接（单输入端口已替换旧连线）"));
    }
    state.selectedEdgeId = null;
    state.selectedNodeId = t;
    refreshLight();
  }

  // ==================== 右侧四个 Tab ====================
  function switchRightTab(tab) {
    if (tab === "verify") tab = "check";
    document.querySelectorAll(".rtab").forEach((b) => b.classList.toggle("active", b.dataset.rtab === tab));
    document.querySelectorAll(".rtab-body").forEach((b) => b.classList.toggle("active", b.id === "rtab-" + tab));
    if (tab === "export") renderExportTabStatic();
  }

  function renderAllRightTabs() {
    renderInspectorProps();
    renderCheckTab();
    renderVerifyTabStatic();
    renderExportTabStatic();
  }

  function nntInspectorHtml(n, anNode) {
    const p = n.params || {};
    const ex = anNode?.extra || {};
    const gr = Number(p.grid_rows || 4), gc = Number(p.grid_cols || 4);
    const N = gr * gc, ps = Number(p.passes || 8);
    const sh = p.share_weights !== false;
    const cm = p.channel_mode || "subspace";
    const kv = (k, v) => `<div class="kv-row"><span class="k">${esc(T(k))}</span><span class="v">${esc(String(v))}</span></div>`;
    let chanRows = "";
    if (cm === "subspace") {
      chanRows = kv("缩放拷贝有向边", ex.K_sc ?? "—") + kv("秩一映射有向对", (ex.K_rk ?? "—") + " (r=" + Number(p.rank || 1) + ")");
    } else if (cm === "attention") {
      chanRows = kv("通道类型", T("同位置 softmax 注意力（对照）"));
    } else {
      chanRows = kv("通道类型", T("无跨单元消息（仅自身+下层）"));
    }
    const warn = ps < gr ? `<div class="issue-item warning" style="margin-top:8px">${esc(T("提示：passes 小于网格层数时信号尚未传到顶层，建议将轮数 P 调至不小于 rows。"))}</div>` : "";
    return `<div class="card"><div class="card-title">${esc(T("NNT 单元网络与通道拓扑"))}</div>`
      + kv("网格单元总数", gr + " × " + gc + " = " + N)
      + kv("单元块权重方式", sh ? T("全部共享 1 个块") : T("每单元独立块 (共 N 个)"))
      + kv("同步迭代轮数 P", ps)
      + kv("单个单元块参数量", fmtParams(ex.cell_params || 0))
      + chanRows
      + `<div class="mono-box" style="font-size:10px;margin-top:8px;line-height:1.55">u_c^p = a_c·H_c^p + b_c·H_below^p + 1[bottom]·E(x) + m_c^p<br/>H_c^{p+1} = N_rms(F_c(u_c^p))<br/>y = RMSNorm(mean(H_top^P))</div>`
      + `<div class="hint-text">${esc(T("蓝色行=底层每轮注入嵌入 x，紫色行=顶层取平均读出。自身与下层标量初值为 1，其余缩放拷贝与秩一 U 初值为 0，因此训练初期等价于分层网格后逐步学会跨单元通信。"))}</div>`
      + warn + `</div>`;
  }

  function renderInspectorProps() {
    const box = $("rtab-props");
    const prevScroll = box.scrollTop;
    const an = state.analysis;
    if (state.selectedEdgeId) {
      const e = state.graph.edges.find((x) => x.id === state.selectedEdgeId);
      if (e) {
        const info = an?.edges?.[e.id];
        box.innerHTML = T`<div class="card">
          <div class="card-title">选中的连线 <span class="nbadge">D=${info?.dim ?? "?"}</span></div>
          <div class="kv-row"><span class="k">源节点</span><span class="v">${esc(getNode(e.source)?.name || e.source)}.${esc(e.sourcePort)}</span></div>
          <div class="kv-row"><span class="k">目标节点</span><span class="v">${esc(getNode(e.target)?.name || e.target)}.${esc(e.targetPort)}</span></div>
          <div class="kv-row"><span class="k">张量形状</span><span class="v">${esc(info?.shape || "")}</span></div>
          <div class="kv-row"><span class="k">特征维度</span><span class="v">${info?.dim ?? "?"}</span></div>
          <div class="btn-row"><button class="btn btn-danger" data-act="delete-selected-edge">删除此连线</button></div>
        </div>`;
        return;
      }
      state.selectedEdgeId = null;
    }

    const n = state.selectedNodeId ? getNode(state.selectedNodeId) : null;
    if (!n) {
      box.innerHTML = overviewHtml();
      return;
    }
    const spec = getSpec(n.type);
    const anNode = an?.nodes?.[n.id];
    const nodeIssues = (an?.issues || []).filter((i) => i.node_id === n.id);

    const PRIORITY_PARAMS = ["hidden_size", "out_dim", "inner_dim", "ffn_type", "mask_mode", "mode", "num_experts", "num_experts_per_tok", "loop_count", "share_weights", "expr", "act"];
    const priList = n.type === "nnt_block" ? ["grid_rows", "grid_cols", "passes", "share_weights", "channel_mode", "rank", "num_heads", "hidden_size"] : PRIORITY_PARAMS;
    const sortedParams = [...spec.params].sort((a, b) => {
      const ia = priList.indexOf(a.key), ib = priList.indexOf(b.key);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
    const renderPField = (f) => {
      const val = n.params?.[f.key];
      let h = `<div class="param-field">`;
      if (f.type === "boolean") {
        h += `<label style="display:flex;align-items:center;gap:8px;cursor:pointer"><input type="checkbox" data-pkey="${f.key}" ${val ? "checked" : ""} /> ${esc(f.label)}</label>`;
      } else if (f.type === "select") {
        h += `<label>${esc(f.label)}</label><select data-pkey="${f.key}">` +
          f.options.map((o) => `<option value="${esc(o.value)}" ${String(val) === String(o.value) ? "selected" : ""}>${esc(o.label)}</option>`).join("") + `</select>`;
      } else if (f.type === "number") {
        const disp = val === null || val === undefined ? "" : val;
        h += `<label>${esc(f.label)}</label><input type="number" data-pkey="${f.key}" step="${f.step || (String(f.label).includes("eps") ? 1e-6 : 1)}" value="${disp}" placeholder="${f.nullable ? T("留空 = 跟随全局/自动") : ""}" />`;
      } else if (f.key === "expr") {
        h += `<label>${esc(f.label)}</label><textarea class="expr-area" rows="3" data-pkey="${f.key}">${esc(val ?? "a")}</textarea>`;
      } else {
        h += `<label>${esc(f.label)}</label><input type="text" data-pkey="${f.key}" value="${esc(val ?? "")}" />`;
      }
      if (f.hint) h += `<div class="param-hint">${esc(f.hint)}</div>`;
      return h + `</div>`;
    };
    const primParams = sortedParams.slice(0, 5);
    const advParams = sortedParams.slice(5);
    const formHtml = primParams.map(renderPField).join("") +
      (advParams.length ? `<details class="adv-params"><summary>${esc(T("高级参数"))} (${advParams.length})</summary><div class="adv-inner-p">${advParams.map(renderPField).join("")}</div></details>` : "");

    const ioHtml = buildNodeIoHtml(n);
    const isMoE = n.type === "transformer_block" && (n.params?.ffn_type || "moe") !== "dense";
    const matrixHtml = n.type === "transformer_block" ? T`<div class="card"><div class="card-title">内部矩阵与专家结构图</div>${renderBlockMatrixSvg(n, anNode)}</div>`
      : n.type === "matrix_block" ? T`<div class="card"><div class="card-title">矩阵权重块内部尺寸</div>${renderMatrixBlockSvg(n, anNode)}</div>`
      : n.type === "nnt_block" ? nntInspectorHtml(n, anNode)
      : n.type === "loop_block" ? T`<div class="card"><div class="card-title">循环体内部结构</div>
          <div class="kv-row"><span class="k">内部节点 / 边</span><span class="v">${n.params.inner_graph?.nodes?.length || 0} / ${n.params.inner_graph?.edges?.length || 0}</span></div>
          <div class="kv-row"><span class="k">每步内部参数量</span><span class="v">${fmtParams(anNode?.extra?.inner_params || 0)}</span></div>
          <div class="hint-text">想修改循环体内部的层、宽度或连线，点击「解包编辑内部」把内部节点铺回画布，改完后再框选点「打包循环体」即可。</div>
          <div class="btn-row"><button class="btn" data-act="unpack-loop">解包编辑内部 (Unpack)</button></div>
        </div>` : "";
    const moeDemoHtml = isMoE ? renderMoeDemoCard(n) : "";

    box.innerHTML = T`
      <div class="card" style="border-left:3px solid ${spec.color}">
        <div class="kv-row"><span class="k">节点类型</span><span class="v">${esc(spec.label)}</span></div>
        <div class="kv-row"><span class="k">节点 ID</span><span class="v" style="font-size:10px">${esc(n.id)}</span></div>
        <div class="param-field" style="margin-top:8px;margin-bottom:4px"><label>显示名称</label><input type="text" id="inspector-name-input" value="${esc(n.name || "")}" /></div>
        <div class="hint-text">${esc(spec.desc || "")}</div>
        <div class="btn-row">
          <button class="btn" data-act="clone-node">克隆副本</button>
          <button class="btn" data-act="center-node">定位到画布</button>
          <button class="btn btn-danger" data-act="delete-node">删除节点</button>
        </div>
      </div>
      ${nodeIssues.length ? `<div class="card">${nodeIssues.map((i) => `<div class="issue-item ${i.level}">${i.level === "error" ? "✕ " : "⚠ "}${esc(i.message)}</div>`).join("")}</div>` : ""}
      <div class="card"><div class="card-title">参数设置</div>${formHtml || T('<div class="muted-small">此节点无可调参数</div>')}</div>
      ${matrixHtml}
      ${moeDemoHtml}
      <div class="card"><div class="card-title">连接与张量形状</div>${ioHtml}</div>
    `;
    box.scrollTop = prevScroll;
  }

  function renderMoeDemoCard(n) {
    const demo = state.moeDemo[n.id];
    const open = state.moeExpanded.has(n.id);
    let resHtml = "";
    if (demo) {
      resHtml += `<div class="hint-text" style="margin-bottom:6px">${esc(demo.note || "")}</div>`;
      const maxC = Math.max(1, ...demo.experts.map((e) => e.count || 0));
      resHtml += `<div class="exp-detail-grid">`;
      for (const ed of demo.experts) {
        const c = EXPERT_COLORS[ed.id % EXPERT_COLORS.length];
        const pct = ((ed.count / Math.max(1, demo.tokens_used?.length || 1)) * 100).toFixed(0);
        resHtml += T`<div class="exp-detail-card" style="border-left:3px solid ${c}">
          <div style="display:flex;justify-content:space-between;font-family:var(--mono)"><b style="color:${c}">专家 #${ed.id}</b><span>命中 ${ed.count} 个</span></div>
          <div class="exp-load-track" style="margin:4px 0"><div style="width:${(ed.count / maxC * 100).toFixed(0)}%;height:100%;background:${c}"></div></div>
          <div style="color:#94a3b8;font-size:10px">路由占比 ${pct}% · 平均 top-k 权重 ${(ed.mean_weight * 100).toFixed(1)}%</div>
          <div style="color:#64748b;font-size:9.5px;margin-top:2px;font-family:var(--mono)">样本 token: ${(ed.samples || []).slice(0, 5).join(", ") || "—"}</div>
        </div>`;
      }
      resHtml += `</div>`;
      if (demo.per_token?.length) {
        resHtml += T`<div class="muted-small" style="margin-top:9px;margin-bottom:3px">逐 token 专家分配（前 ${demo.per_token.length} 个）：</div>`;
        for (const row of demo.per_token.slice(0, 12)) {
          resHtml += `<div class="tok-route-row"><span style="color:#e2e8f0">token ${row.token} →</span>` +
            row.experts.map((e) => `<span class="tok-pill" style="background:${EXPERT_COLORS[e.expert % EXPERT_COLORS.length]}">#${e.expert} ${(e.weight * 100).toFixed(1)}%</span>`).join("") +
            `</div>`;
        }
      }
    } else {
      resHtml = T`<div class="muted-small" style="margin-top:6px">点上方按钮后，这里会显示每个专家分到多少 token、平均权重及具体命中的 token 编号；画布上对应的专家卡片也会同步点亮并显示负载条。</div>`;
    }
    return T`<div class="card" id="moe-demo-card">
      <div class="card-title">MoE 内部专家与路由分配实测 <button class="link-btn" data-moe-toggle-insp="${n.id}">${open ? T("在画布收起专家") : T("在画布展开专家")}</button></div>
      <div class="field-label" style="font-size:11px;color:var(--muted)">测试 token ID 列表（逗号或空格分隔，留空用内置 16 个样本）</div>
      <input id="moe-tokens-input" class="text-input mono" style="width:100%;font-size:11px" value="${esc(state.moeTokensStr)}" placeholder="例如 11, 42, 105, 233, 1024, 4097" />
      <div class="field-label" style="font-size:11px;color:var(--muted);margin-top:6px">真实权重 .pth 路径（实测时 mmap 只读 Router 和词嵌入行）</div>
      <input id="moe-ckpt-path" class="text-input mono" style="width:100%;font-size:11px" value="${esc(state.moeCkptPath || state.knownPaths.v5_sft || "")}" />
      <div class="btn-row">
        <button class="btn" data-moe-act="sim" data-nid="${n.id}">模拟路由分布</button>
        <button class="btn btn-accent" data-moe-act="real" data-nid="${n.id}">用真实权重实测</button>
      </div>
      ${resHtml}
    </div>`;
  }

  function overviewHtml() {
    const an = state.analysis;
    const s = an?.stats;
    return T`<div class="card">
      <div class="card-title">${esc(state.graph.name || T("未命名设计"))}</div>
      <div class="hint-text" style="margin-top:0">点击画布中的节点查看内部矩阵与参数；点击连线标签查看/删除连线。拖动端口圆点可创建新连接。</div>
    </div>
    <div class="stat-grid">
      <div class="stat-box"><div class="stat-val">${fmtParams(s?.total_params)}</div><div class="stat-label">总参数量</div></div>
      <div class="stat-box"><div class="stat-val">${fmtParams(s?.active_params)}</div><div class="stat-label">每 token 激活(主干)</div></div>
      <div class="stat-box"><div class="stat-val">${s?.block_count ?? 0}</div><div class="stat-label">Transformer 层数</div></div>
      <div class="stat-box"><div class="stat-val">${s ? (an.error_count ? T("有问题") : T("通过")) : "—"}</div><div class="stat-label">结构校验</div></div>
    </div>
    <div class="card">
      <div class="card-title">快速上手</div>
      <div style="font-size:11.5px;line-height:1.75;color:#cbd5e1">
        <div><b style="color:#67e8f9">① 调维度</b>：左侧改全局 D 或选中某层改中间维，连线粗细实时变化。</div>
        <div><b style="color:#67e8f9">② 换顺序</b>：节点右上角 ↑↓，或顶部「层栈排序」拖动列表。</div>
        <div><b style="color:#a78bfa">③ 加视觉/音频</b>：左侧点 ViT 或音频塔，从右侧输出拖线到主干层左侧 <code>ctx</code> 端口。</div>
        <div><b style="color:#4ade80">④ 接 VRM 动作</b>：添加「64D 层桥」连到任意中间层。</div>
      </div>
      <div class="btn-row"><button class="btn" data-act="open-help">查看完整原理指南</button></div>
    </div>`;
  }

  function buildNodeIoHtml(n) {
    const an = state.analysis;
    const edges = state.graph.edges || [];
    let html = T`<div class="muted-small" style="margin-bottom:4px">输入连接</div>`;
    const ins = (getSpec(n.type).inputs || []);
    for (const p of ins) {
      const linked = edges.filter((e) => e.target === n.id && e.targetPort === p.id);
      if (!linked.length) {
        html += `<div class="kv-row"><span class="k">${esc(p.label)}</span><span class="v" style="color:#64748b">${p.required ? T("未连接") : T("自动/空")}</span></div>`;
      } else {
        for (const e of linked) {
          const info = an?.edges?.[e.id];
          html += T`<div class="kv-row"><span class="k">${esc(p.id)} ← ${esc(getNode(e.source)?.name || e.source).slice(0, 10)}</span><span class="v" style="font-size:10px">${esc(info?.shape || "")} <button class="link-btn" data-del-edge="${e.id}" style="color:#f87171">断</button></span></div>`;
        }
      }
    }
    const outs = (getSpec(n.type).outputs || []);
    if (outs.length) html += T`<div class="muted-small" style="margin:7px 0 4px">输出分发</div>`;
    for (const p of outs) {
      const linked = edges.filter((e) => e.source === n.id && e.sourcePort === p.id);
      if (!linked.length) {
        html += T`<div class="kv-row"><span class="k">${esc(p.label)}</span><span class="v" style="color:#64748b">未分发</span></div>`;
      } else {
        for (const e of linked) {
          html += T`<div class="kv-row"><span class="k">${esc(p.id)} → ${esc(getNode(e.target)?.name || e.target).slice(0, 10)}.${esc(e.targetPort)}</span><span class="v" style="font-size:10px"><button class="link-btn" data-del-edge="${e.id}" style="color:#f87171">断开</button></span></div>`;
        }
      }
    }
    return html;
  }

  function mainChainSequence() {
    const nodes = state.graph.nodes || [];
    if (!nodes.length) return [];
    const nodeMap = new Map(nodes.map((n) => [n.id, n]));
    const an = state.analysis;
    const orderIdx = {};
    (an?.order || nodes.map((n) => n.id)).forEach((id, i) => { orderIdx[id] = i; });
    const isMainType = (t) => ["transformer_block", "delta_block", "loop_block", "nnt_block", "linear_proj", "matrix_block", "rms_norm", "layer_norm", "cross_attn_adapter", "token_concat_inject", "lm_head"].includes(t);

    const lmNodes = nodes.filter((n) => n.type === "lm_head").sort((a, b) => (orderIdx[a.id] ?? 0) - (orderIdx[b.id] ?? 0));
    if (!lmNodes.length) {
      const seq = [];
      const emb = nodes.filter((n) => n.type === "embed_tokens").sort((a, b) => a.y - b.y)[0];
      if (emb) seq.push(emb);
      for (const id of (an?.order || [])) {
        const n = nodeMap.get(id);
        if (n && isMainType(n.type) && !seq.includes(n)) seq.push(n);
      }
      return seq;
    }

    const rev = [];
    let cur = lmNodes[0].id;
    const visited = new Set();
    const preferPorts = ["hidden", "in", "main", "a"];
    while (cur && !visited.has(cur)) {
      visited.add(cur);
      const n = nodeMap.get(cur);
      if (!n) break;
      if (isMainType(n.type)) rev.unshift(n);
      const inEdges = state.graph.edges.filter((e) => e.target === cur);
      let best = null;
      for (const pp of preferPorts) {
        const cand = inEdges.filter((e) => e.targetPort === pp);
        if (cand.length) {
          cand.sort((a, b) => (orderIdx[b.source] ?? 0) - (orderIdx[a.source] ?? 0));
          best = cand[0];
          break;
        }
      }
      cur = best ? best.source : null;
    }
    const emb = nodes.filter((n) => n.type === "embed_tokens").sort((a, b) => a.y - b.y)[0];
    if (emb && !rev.includes(emb)) rev.unshift(emb);
    return rev;
  }

  function layoutClean(opts = {}) {
    if (!state.graph) return;
    const nodes = state.graph.nodes || [];
    if (!nodes.length) { applyTransform(); return; }
    measurePorts();
    const mainSeq = mainChainSequence();
    const mainSet = new Set(mainSeq.map((n) => n.id));

    const blockXs = mainSeq.filter((n) => n.type === "transformer_block" || n.type === "matrix_block").map((n) => n.x);
    const mainX = opts.mainX !== undefined ? opts.mainX : (blockXs.length ? Math.round(blockXs.sort((a, b) => a - b)[Math.floor(blockXs.length / 2)]) : 560);
    const maxMainW = Math.max(...mainSeq.map((n) => state.nodeEls.get(n.id)?.offsetWidth || 236), 236);
    const leftColX = mainX - 80 - 236;
    const rightColX = mainX + maxMainW + 80;
    const gapY = opts.gapY || 36;

    let cursorY = 80;
    for (const m of mainSeq) {
      m.x = mainX;
      m.y = cursorY;
      const el = state.nodeEls.get(m.id);
      if (el) { el.style.left = m.x + "px"; el.style.top = m.y + "px"; }
      const h = el?.offsetHeight || m._h || 200;
      cursorY += h + gapY;
    }

    const mainById = new Map(mainSeq.map((n) => [n.id, n]));
    const inEdges = {}, outEdges = {};
    for (const n of nodes) { inEdges[n.id] = []; outEdges[n.id] = []; }
    for (const e of state.graph.edges || []) {
      if (inEdges[e.target]) inEdges[e.target].push(e.source);
      if (outEdges[e.source]) outEdges[e.source].push(e.target);
    }

    const leftTypes = new Set(["vision_encoder", "audio_encoder", "src_ids", "src_image", "src_audio"]);
    const leftList = [], rightList = [];
    for (const n of nodes) {
      if (mainSet.has(n.id)) continue;
      (leftTypes.has(n.type) ? leftList : rightList).push(n);
    }

    const placeSide = (list, colX) => {
      const items = list.map((n) => {
        let refY = null;
        for (const nbId of [...(inEdges[n.id] || []), ...(outEdges[n.id] || [])]) {
          if (mainById.has(nbId)) { refY = mainById.get(nbId).y; break; }
          for (const nb2 of [...(inEdges[nbId] || []), ...(outEdges[nbId] || [])]) {
            if (mainById.has(nb2)) { refY = mainById.get(nb2).y; break; }
          }
          if (refY !== null) break;
        }
        if (refY === null) refY = 120;
        return { n, refY };
      }).sort((a, b) => a.refY - b.refY || a.n.y - b.n.y);

      let prevBottom = 0;
      for (const it of items) {
        let y = Math.max(60, it.refY);
        if (y < prevBottom + 24) y = prevBottom + 24;
        it.n.x = colX;
        it.n.y = y;
        const el = state.nodeEls.get(it.n.id);
        if (el) { el.style.left = colX + "px"; el.style.top = y + "px"; }
        prevBottom = y + (el?.offsetHeight || 140);
      }
    };
    placeSide(leftList, leftColX);
    placeSide(rightList, rightColX);

    measurePorts();
    updateAllEdgeGeometry();
    renderStackList();
    saveLocal();
  }

  function toggleMoeNode(nid, forceOpen) {
    const open = forceOpen !== undefined ? forceOpen : !state.moeExpanded.has(nid);
    if (open) state.moeExpanded.add(nid);
    else state.moeExpanded.delete(nid);
    renderNodes();
    renderEdges();
    layoutClean();
    const btnAll = $("btn-toggle-all-moe");
    if (btnAll) btnAll.textContent = state.moeExpanded.size > 0 ? T("收起全部 MoE 专家") : T("展开全部 MoE 专家");
  }

  function toggleAllMoe() {
    const moeBlocks = state.graph.nodes.filter((n) => n.type === "transformer_block" && (n.params?.ffn_type || "moe") !== "dense");
    const allOpen = moeBlocks.length > 0 && moeBlocks.every((n) => state.moeExpanded.has(n.id));
    state.moeExpanded.clear();
    if (!allOpen) for (const n of moeBlocks) state.moeExpanded.add(n.id);
    renderNodes();
    renderEdges();
    layoutClean();
    $("btn-toggle-all-moe").textContent = !allOpen ? T("收起全部 MoE 专家") : T("展开全部 MoE 专家");
    toast(!allOpen ? T`已展开全部 ${moeBlocks.length} 个 MoE 层的专家矩阵` : T("已收起全部 MoE 专家"));
  }

  async function runMoeDemo(nid, mode) {
    const n = getNode(nid);
    if (!n) return;
    state.moeCkptPath = ($("moe-ckpt-path")?.value || state.moeCkptPath || state.knownPaths.v5_sft || "").trim();
    state.moeTokensStr = ($("moe-tokens-input")?.value ?? state.moeTokensStr ?? "").trim();
    let tokens = [];
    if (state.moeTokensStr) {
      tokens = state.moeTokensStr.split(/[,\s]+/).map((x) => Number(x)).filter((x) => Number.isFinite(x)).map((x) => Math.floor(x)).slice(0, 64);
    }
    const useReal = mode === "real";
    const r = await fetch("/api/moe_router_demo", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        graph: state.graph, node_id: nid,
        checkpoint: useReal ? state.moeCkptPath : "",
        tokens: tokens.length ? tokens : null,
      }),
    }).then((x) => x.json()).catch((e) => ({ error: T("请求失败: ") + e.message }));
    if (r.error || !r.ok) { toast(r.error || T("路由演示失败"), "error"); return; }
    state.moeDemo[nid] = r;
    // 自动确保画布该层展开以展示专家负载
    if (!state.moeExpanded.has(nid)) {
      toggleMoeNode(nid, true);
    } else {
      renderNodes(); renderEdges();
    }
    renderInspectorProps();
    toast(useReal ? T`已用源权重第 ${r.layer_index} 层完成真实路由实测` : T("已生成模拟专家分配"), "success");
  }

  function renderBlockMatrixSvg(n, anNode) {
    const g = state.graph.globals;
    const p = n.params || {};
    const D = Number(anNode?.outputs?.out?.dim || effParam(n, "hidden_size", g.hidden_size));
    const H = Number(effParam(n, "num_attention_heads", 16));
    const KVH = Number(effParam(n, "num_key_value_heads", 8));
    const HD = Number(effParam(n, "head_dim", 96));
    const qDim = H * HD, kvDim = KVH * HD;
    const ft = p.ffn_type || "moe";
    const inter = Number(effParam(n, "intermediate_size", g.intermediate_size));
    const moeInter = Number(effParam(n, "moe_intermediate_size", g.moe_intermediate_size));
    const E = Number(effParam(n, "num_experts", g.num_experts));
    const K = Number(effParam(n, "num_experts_per_tok", g.num_experts_per_tok));
    const NS = Number(effParam(n, "n_shared_experts", g.n_shared_experts));
    const SI = Number(effParam(n, "shared_expert_intermediate_size", g.shared_expert_intermediate_size || moeInter) || moeInter);
    const clamp = p.swiglu_clamp === null || p.swiglu_clamp === undefined ? g.swiglu_clamp : p.swiglu_clamp;
    const ctxEdge = (state.graph.edges || []).find((e) => e.target === n.id && e.targetPort === "ctx");
    const ctxDim = ctxEdge ? (state.analysis?.edges?.[ctxEdge.id]?.dim || "?") : null;

    let parts = [];
    let y = 14;
    const text = (x, yy, str, color = "#cbd5e1", size = 10, weight = "normal") =>
      `<text x="${x}" y="${yy}" fill="${color}" font-size="${size}" font-weight="${weight}" font-family="Segoe UI, Microsoft YaHei, sans-serif">${esc(str)}</text>`;
    const bar = (label, val, maxV, dimLabel, color) => {
      const w = Math.max(3, Math.min(150, (val / Math.max(1, maxV)) * 150));
      parts.push(text(4, y + 9, label, "#cbd5e1", 10));
      parts.push(`<rect x="58" y="${y}" width="152" height="12" rx="3" fill="rgba(148,163,184,0.12)"/>`);
      parts.push(`<rect x="58" y="${y}" width="${w.toFixed(1)}" height="12" rx="3" fill="${color}" opacity="0.9"/>`);
      parts.push(text(214, y + 9.5, dimLabel, "#94a3b8", 9.5));
      y += 18;
    };

    parts.push(text(4, y, T`输入 x [B, L, ${D}] → RMSNorm`, "#67e8f9", 10, "bold")); y += 18;
    parts.push(text(4, y, T`自注意力 self_attn (GQA ${H}Q/${KVH}KV · head_dim=${HD} · ${p.rope_mode === "nope" ? "NoPE" : "RoPE"})`, "#94a3b8", 9.5)); y += 7;
    const mxA = Math.max(D, qDim);
    bar(T("Q 投影"), qDim, mxA, `${D}×${qDim}`, "#38bdf8");
    bar(T("K 投影"), kvDim, mxA, `${D}×${kvDim}`, "#818cf8");
    bar(T("V 投影"), kvDim, mxA, `${D}×${kvDim}`, "#818cf8");
    bar(T("O 输出"), qDim, mxA, `${qDim}×${D}`, "#38bdf8");
    y += 5;

    if (ctxDim !== null) {
      parts.push(`<rect x="2" y="${y}" width="322" height="38" rx="5" fill="rgba(167,139,250,0.1)" stroke="rgba(167,139,250,0.4)"/>`);
      parts.push(text(8, y + 14, T`外挂交叉注意力 cross_attn (已接 ctx)`, "#c4b5fd", 9.5, "bold"));
      parts.push(text(8, y + 29, T`Q=${D} 关注 K/V ctx dim=${ctxDim} · 门控 tanh(gate)`, "#e9d5ff", 9));
      y += 46;
    }

    if (ft === "dense") {
      parts.push(text(4, y, T`FFN 稠密 SwiGLU${clamp ? T(" (含 Clamp 截断)") : ""} · 中间维 ${inter}`, "#94a3b8", 9.5)); y += 7;
      bar("gate_proj", inter, Math.max(inter, D), `${D}×${inter}`, "#22d3ee");
      bar("up_proj", inter, Math.max(inter, D), `${D}×${inter}`, "#22d3ee");
      bar("down_proj", inter, Math.max(inter, D), `${inter}×${D}`, "#14b8a6");
      y += 4;
    } else {
      parts.push(text(4, y, T`FFN ${ft === "hash_moe" ? "Hash-MoE" : "MoE"} · 专家中间维 I=${moeInter}`, "#94a3b8", 9.5)); y += 8;
      parts.push(`<rect x="2" y="${y}" width="322" height="24" rx="5" fill="rgba(167,139,250,0.12)" stroke="rgba(167,139,250,0.38)"/>`);
      parts.push(text(8, y + 15.5, ft === "hash_moe" ? T`Hash 确定性路由: expert = token_id % ${E} (0 路由参数)` : T`路由门控 gate: Linear(${D} → ${E}) · Sqrt(Softplus)`, "#c4b5fd", 9.5));
      y += 31;

      // 专家卡片网格：E≤12 用 2 列大卡片展示完整矩阵形状，更多专家用 4 列紧凑卡
      const detailed = E <= 12;
      const cols = detailed ? 2 : 4, cw = detailed ? 157 : 78, ch = detailed ? 68 : 54, gap = 4;
      const drawExperts = [];
      for (let i = 0; i < Math.min(E, 64); i++) drawExperts.push(i);
      const demoRes = state.moeDemo[n.id];
      drawExperts.forEach((i) => {
        const col = i % cols, row = Math.floor(i / cols);
        const x0 = 2 + col * (cw + gap + 4);
        const yy = y + row * (ch + 5);
        const ec = EXPERT_COLORS[i % EXPERT_COLORS.length];
        const ed = demoRes?.experts?.find((x) => x.id === i);
        const cnt = ed ? ed.count : null;
        const lit = cnt !== null ? cnt > 0 : (i < Math.min(K, E));
        parts.push(`<rect x="${x0}" y="${yy}" width="${cw}" height="${ch}" rx="5" fill="${lit ? "rgba(34,211,238,0.09)" : "rgba(30,41,59,0.65)"}" stroke="${ec}" stroke-opacity="${lit ? 0.85 : 0.4}"/>`);
        parts.push(text(x0 + 5, yy + 12, T`专家 #${i}`, ec, 9.5, "bold"));
        if (cnt !== null) {
          parts.push(text(x0 + cw - 52, yy + 12, `×${cnt} tok`, "#67e8f9", 8.5));
        }
        if (detailed) {
          const bw = Math.max(8, Math.min(44, 12 + 32 * (moeInter / Math.max(moeInter, D))));
          parts.push(text(x0 + 5, yy + 25, "gate", "#94a3b8", 8));
          parts.push(`<rect x="${x0 + 28}" y="${yy + 19}" width="${bw.toFixed(1)}" height="7" rx="2" fill="${ec}"/>`);
          parts.push(text(x0 + 80, yy + 25.5, `${D}×${moeInter}`, "#94a3b8", 8));
          parts.push(text(x0 + 5, yy + 37, "up", "#94a3b8", 8));
          parts.push(`<rect x="${x0 + 28}" y="${yy + 31}" width="${bw.toFixed(1)}" height="7" rx="2" fill="${ec}" opacity="0.8"/>`);
          parts.push(text(x0 + 80, yy + 37.5, `${D}×${moeInter}`, "#94a3b8", 8));
          parts.push(text(x0 + 5, yy + 49, "down", "#94a3b8", 8));
          parts.push(`<rect x="${x0 + 28}" y="${yy + 43}" width="${bw.toFixed(1)}" height="7" rx="2" fill="#14b8a6"/>`);
          parts.push(text(x0 + 80, yy + 49.5, `${moeInter}×${D}`, "#94a3b8", 8));
          if (cnt !== null) {
            const maxC = Math.max(1, ...demoRes.experts.map((z) => z.count || 0));
            parts.push(`<rect x="${x0 + 6}" y="${yy + 57}" width="${((cw - 12) * cnt / maxC).toFixed(1)}" height="4" rx="2" fill="${ec}"/>`);
          } else {
            parts.push(text(x0 + 6, yy + 62, T`单专家参数 ${fmtParams(3 * D * moeInter)}`, "#64748b", 8));
          }
        } else {
          const bw = Math.min(66, 12 + 54 * (moeInter / Math.max(moeInter, D)));
          [0, 1, 2].forEach((k) => {
            parts.push(`<rect x="${x0 + 6}" y="${yy + 17 + k * 10}" width="${bw.toFixed(1)}" height="5" rx="2" fill="${k === 2 ? "#14b8a6" : ec}" opacity="${lit ? 0.95 : 0.55}"/>`);
          });
        }
      });
      const rowsUsed = Math.ceil(drawExperts.length / cols);
      y += rowsUsed * (ch + 5) + 2;
      if (E > 64) { parts.push(text(4, y, T`… 其余 ${E - 64} 个专家省略绘制`, "#94a3b8", 9)); y += 14; }
      parts.push(text(4, y, ft === "hash_moe" ? T`哈希路由：token_id % ${E}，每 token 固定 1 个专家` : T`G/U/D 三条分别对应 gate_proj / up_proj / down_proj，颜色区分不同专家`, "#94a3b8", 8.8)); y += 12;

      if (NS > 0) {
        y += 6;
        parts.push(`<rect x="2" y="${y}" width="322" height="${NS > 2 ? 68 : 48}" rx="6" fill="rgba(52,211,153,0.1)" stroke="rgba(52,211,153,0.4)"/>`);
        parts.push(text(8, y + 15, T`共享专家 shared_experts × ${NS}（始终激活，不等路由）`, "#6ee7b7", 9.5, "bold"));
        parts.push(text(8, y + 31, T`每个共享专家 SwiGLU: ${D} ↔ ${SI}`, "#a7f3d0", 9.5));
        if (NS <= 2) {
          parts.push(text(8, y + 44, T`对应权重 mlp.shared_experts.0..${NS - 1}`, "#94a3b8", 8.5));
          y += 54;
        } else {
          y += 74;
        }
      } else {
        parts.push(text(4, y + 8, T("共享专家数 = 0"), "#64748b", 9)); y += 18;
      }
    }
    parts.push(text(4, y + 8, T`本层参数 ${fmtParams(anNode?.params_total || 0)} · 激活 ${fmtParams(anNode?.active_params || 0)}`, "#67e8f9", 9.5, "bold"));
    const Hsvg = y + 18;
    return `<svg viewBox="0 0 330 ${Hsvg}" style="width:100%;height:auto;display:block;background:#0c1426;border-radius:7px;border:1px solid rgba(148,163,184,0.12)">${parts.join("")}</svg>`;
  }

  function renderCheckTab() {
    const box = $("rtab-check");
    const an = state.analysis;
    if (!an) { box.innerHTML = T("计算中..."); return; }
    const s = an.stats, v = s.vram;
    const pct = Math.min(100, v.ratio * 100);
    const cls = v.ratio > 1 ? "over" : v.ratio > 0.85 ? "warn" : "";
    const issuesHtml = an.issues.length
      ? an.issues.map((i) => `<div class="issue-item ${i.level}" data-focus-node="${i.node_id || ""}">${i.level === "error" ? T("✕ 错误：") : T("⚠ 提醒：")}${esc(i.message)}</div>`).join("")
      : T`<div class="issue-item" style="background:rgba(52,211,153,.1);border-color:rgba(52,211,153,.3);color:#a7f3d0;cursor:default">✓ 所有连接、维度与参数约束校验通过</div>`;

    box.innerHTML = T`
      <div class="card"><div class="card-title">图结构与维度检查</div>${issuesHtml}</div>
      <div class="stat-grid">
        <div class="stat-box"><div class="stat-val">${fmtParams(s.total_params)}</div><div class="stat-label">总参数量</div></div>
        <div class="stat-box"><div class="stat-val">${fmtParams(s.trainable_params)}</div><div class="stat-label">可训练参数 (冻结 ${fmtParams(s.frozen_params)})</div></div>
        <div class="stat-box"><div class="stat-val">${fmtParams(s.active_params)}</div><div class="stat-label">每 token 激活 (主干+适配器)</div></div>
        <div class="stat-box"><div class="stat-val">${s.weight_bf16_gb.toFixed(2)} GB</div><div class="stat-label">纯权重体积 (BF16/FP16)</div></div>
      </div>
      <div class="card">
        <div class="card-title">RTX 5080 训练显存预算估算 <span class="nbadge">预算 ${v.budget_gb} GB</span></div>
        <div class="progress-track"><div class="progress-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="kv-row"><span class="k">估算总显存</span><span class="v" style="color:${v.ratio > 1 ? "#fca5a5" : v.ratio > 0.85 ? "#fcd34d" : "#6ee7b7"}">${v.total_gb.toFixed(2)} GB (${(v.ratio * 100).toFixed(0)}%)</span></div>
        <div class="kv-row"><span class="k">权重 (BF16)</span><span class="v">${v.weight_bf16_gb.toFixed(2)} GB</span></div>
        <div class="kv-row"><span class="k">可训练参数梯度</span><span class="v">${v.grad_gb.toFixed(2)} GB</span></div>
        <div class="kv-row"><span class="k">优化器状态 (占显存)</span><span class="v">${v.optimizer_gpu_gb.toFixed(2)} GB</span></div>
        <div class="kv-row"><span class="k">激活 + 词表 logits 缓冲</span><span class="v">${v.activation_gb.toFixed(2)} GB</span></div>
        <div class="kv-row"><span class="k">另占 CPU 内存 (优化器动量)</span><span class="v">${v.optimizer_cpu_ram_gb.toFixed(2)} GB</span></div>
        <div class="hint-text">${esc(v.note)}</div>
      </div>
      <div class="card">
        <div class="card-title">调整估算条件（同步到全局超参）</div>
        <div class="kv-row"><span class="k">微批大小 micro_bs</span><input type="number" data-check-g="micro_batch_size" value="${state.graph.globals.micro_batch_size}" style="width:90px;padding:3px 6px" /></div>
        <div class="kv-row"><span class="k">训练序列长度 seq_len</span><input type="number" data-check-g="seq_len" value="${state.graph.globals.seq_len}" style="width:90px;padding:3px 6px" /></div>
        <div class="kv-row"><span class="k">GPU 显存预算 GB</span><input type="number" data-check-g="gpu_mem_gb" value="${state.graph.globals.gpu_mem_gb}" style="width:90px;padding:3px 6px" /></div>
      </div>
      <div class="card">
        <div class="card-title">PyTorch 真实实例化验证</div>
        <div class="hint-text" style="margin-top:0">两层检查：</div>
        <div style="font-size:11px;color:#cbd5e1;line-height:1.6;margin:6px 0">
          1. <b>meta 设备</b>实例化全尺寸模型：0 内存核对真实参数量与 canonical 权重键名；<br/>
          2. <b>等拓扑缩尺</b>在 CPU 实例化真实模块：跑通「多模态前向 + 反向梯度」与「纯文本前向」两条路径。
        </div>
        <label class="field-label" style="font-size:11px;color:var(--muted)">可选：对比本地 .pth 权重的键名与形状匹配率</label>
        <input id="ver-checkpoint" class="text-input mono" type="text" value="${esc(state.verCheckpoint)}" placeholder="留空则不对比权重文件" style="width:100%;font-size:11px" />
        <div class="chip-row">
          ${state.knownPaths.v5_sft ? '<button class="chip-btn" data-ver-ckpt="sft">V5 SFT</button>' : ""}
          ${state.knownPaths.v5_pre ? T('<button class="chip-btn" data-ver-ckpt="pre">V5 预训练</button>') : ""}
          <button class="chip-btn" data-ver-ckpt="">不对比</button>
        </div>
        <button id="btn-run-verify" class="btn btn-accent full-width">运行 PyTorch 前向 + 反向验证</button>
        <button id="btn-run-sampler" class="btn" style="margin-top:6px;width:100%;font-size:11.5px" title="针对掩码扩散模型跑迭代解掩码循环、针对潜变量去噪模型跑 DDIM 去噪循环">跑扩散/去噪采样循环实测</button>
        <div id="sampler-result-box"></div>
      </div>
      <div id="verify-result-box"></div>
    `;
    renderVerifyResult();
  }

  function renderVerifyTabStatic() {}

  function renderVerifyResult() {
    const box = $("verify-result-box");
    if (!box) return;
    if (state.verifyRunning) {
      box.innerHTML = T`<div class="card">正在构建模型并运行 PyTorch 前向/反向测试，请稍候…</div>`;
      return;
    }
    const r = state.lastVerify;
    if (!r) {
      box.innerHTML = T`<div class="card muted-small">尚未运行。验证不占用你的训练 GPU，CPU 上数秒即可完成。</div>`;
      return;
    }
    if (!r.ok) {
      const issues = r.issues || [];
      box.innerHTML = T`<div class="card"><span class="fail-badge">未通过</span><p style="font-size:12px;color:#fecaca">${esc(r.message || T("验证失败"))}</p>
        ${issues.slice(0, 8).map((i) => `<div class="issue-item error">${esc(i.message)}</div>`).join("")}</div>`;
      return;
    }
    const fm = r.full_model || {}, sm = r.scaled_smoke || {}, wp = r.weight_preview;
    box.innerHTML = T`
      <div class="card">
        <div class="card-title">验证结果 <span class="pass-badge">全部通过</span></div>
        <div class="kv-row"><span class="k">耗时</span><span class="v">${r.elapsed_sec}s</span></div>
        <div class="kv-row"><span class="k">meta 全尺寸参数核对</span><span class="v">${fm.param_count_meta?.toLocaleString() || "—"} ${fm.param_estimate_matches_meta ? "✓" : T("(差异)")}</span></div>
        <div class="kv-row"><span class="k">canonical 权重键数</span><span class="v">${fm.canonical_key_count}</span></div>
        <div class="kv-row"><span class="k">logits 输出形状</span><span class="v">${JSON.stringify(sm.logits_shape)}</span></div>
        <div class="kv-row"><span class="k">文本长度自动对齐</span><span class="v">${sm.logits_shape && sm.logits_shape[1] === sm.expected_text_seq ? T`✓ 序列裁回 ${sm.logits_shape[1]} tokens` : T("见输出")}</span></div>
        <div class="kv-row"><span class="k">主 CE Loss</span><span class="v">${sm.ce_loss != null ? Number(sm.ce_loss).toFixed(4) : T("无 lm_head")}</span></div>
        <div class="kv-row"><span class="k">MoE 辅助 Loss</span><span class="v">${sm.aux_loss != null ? Number(sm.aux_loss).toFixed(5) : "0"}</span></div>
        ${sm.mtp_loss != null ? T`<div class="kv-row"><span class="k">MTP 辅助 Loss</span><span class="v">${Number(sm.mtp_loss).toFixed(4)}</span></div>` : ""}
        <div class="kv-row"><span class="k">反向梯度参数数</span><span class="v">${sm.grad_params} (${sm.bwd_ok ? T("非零有限梯度 ✓") : "—"})</span></div>
        <div class="kv-row"><span class="k">纯文本模式前向</span><span class="v">${sm.text_only_ok ? T("通过 ✓ ") + JSON.stringify(sm.text_only_logits_shape) : T("失败: ") + esc(sm.text_only_error || "")}</span></div>
      </div>
      ${wp ? T`<div class="card"><div class="card-title">与权重文件键名形状匹配</div>
        <div class="kv-row"><span class="k">源权重键数</span><span class="v">${wp.source_keys ?? "—"}</span></div>
        <div class="kv-row"><span class="k">模型 canonical 键数</span><span class="v">${wp.target_canonical_keys ?? "—"}</span></div>
        <div class="kv-row"><span class="k">精确匹配键数</span><span class="v" style="color:#6ee7b7">${wp.exact_key_and_shape_matches ?? 0} (${((wp.match_ratio_of_model || 0) * 100).toFixed(1)}% 模型键)</span></div>
        <div class="hint-text">${wp.error ? T("读取错误: ") + esc(wp.error) : T("提示：未匹配的新增外挂层参数会保持随机初始化，继承权重时可安全合并。")}</div>
      </div>` : ""}
      <div class="card"><div class="card-title">测试口径说明</div><div class="hint-text" style="margin-top:0">${esc(sm.note || "")}</div></div>
    `;
  }

  async function runVerify() {
    state.verCheckpoint = ($("ver-checkpoint")?.value || "").trim();
    state.verifyRunning = true;
    switchRightTab("verify");
    renderVerifyResult();
    try {
      const r = await fetch("/api/verify", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ graph: state.graph, checkpoint: state.verCheckpoint }),
      }).then((res) => res.json());
      state.lastVerify = r;
      if (r.ok) toast(T`PyTorch 验证通过（耗时 ${r.elapsed_sec}s）`, "success");
      else toast(T("验证未通过，详情见右侧面板"), "error");
    } catch (e) {
      state.lastVerify = { ok: false, message: T("请求异常: ") + e.message };
      toast(T("验证请求失败: ") + e.message, "error");
    } finally {
      state.verifyRunning = false;
      renderVerifyResult();
    }
  }

  // ==================== 权重继承与导出 Tab ====================
  function renderExportTabStatic() {
    const box = $("rtab-export");
    if (box.dataset.built === "1") return;
    box.dataset.built = "1";
    box.innerHTML = T`
      <div class="card">
        <div class="card-title">从预训练权重继承生成初始模型</div>
        <label class="field-label" style="font-size:11px;color:var(--muted)">源权重 .pth（只读，绝不覆盖）</label>
        <input id="mig-source" class="text-input mono" style="width:100%;font-size:11px" value="${esc(state.mig.source)}" />
        <div class="chip-row">
          ${state.knownPaths.v5_sft ? '<button class="chip-btn" data-mig-src="v5_sft">V5 SFT</button>' : ""}
          ${state.knownPaths.v5_pre ? T('<button class="chip-btn" data-mig-src="v5_pre">V5 预训练</button>') : ""}
        </div>
        <div class="field-label" style="font-size:11px;color:var(--muted);margin-top:4px">层权重对应规则</div>
        <div class="radio-row">
          <label><input type="radio" name="mig-mode" value="origin" ${state.mig.mode === "origin" ? "checked" : ""}/><span><b>按层身份 origin_layer_id</b>（推荐：拖动重排层序后，每层仍继承自己原来的训练权重）</span></label>
          <label><input type="radio" name="mig-mode" value="position" ${state.mig.mode === "position" ? "checked" : ""}/><span><b>按执行位置 position</b>（新第 i 层直接取源第 i 层权重）</span></label>
        </div>
        <label class="field-label" style="font-size:11px;color:var(--muted)">新初始权重保存路径 (.pth)</label>
        <input id="mig-out" class="text-input mono" style="width:100%;font-size:11px" value="${esc(state.mig.out)}" />
        <div class="chip-row"><button class="chip-btn" id="btn-mig-rename">自动换一个新文件名</button></div>
        <label style="font-size:11px;color:#cbd5e1;display:flex;align-items:center;gap:6px;margin-top:4px">
          <input type="checkbox" id="mig-overwrite" ${state.mig.overwrite ? "checked" : ""}/> 允许覆盖目标输出文件（源文件仍受保护绝不覆盖）
        </label>
        <button id="btn-run-mig" class="btn btn-accent full-width">开始继承权重并生成新 .pth</button>
        <div id="mig-status-box"></div>
      </div>

      ${renderGenCardHtml()}

      <div class="card">
        <div class="card-title">导出可独立运行的 PyTorch 工程</div>
        <div class="hint-text" style="margin-top:0">包含：<code>model_custom.py</code>（纯 torch 模型定义）、<code>model_graph.json</code>、<code>migrate_weights.py</code>、<code>train_custom.py</code>（含 Muon CPU 动量实现）、说明文档。导出后自动用子进程脱离工坊环境验证模型可加载。</div>
        <label class="field-label" style="font-size:11px;color:var(--muted);margin-top:8px">导出目录（留空自动建到 exports/ 下带时间戳新目录）</label>
        <input id="exp-dir" class="text-input mono" style="width:100%;font-size:11px" placeholder="留空 = 自动新建目录，绝不覆盖旧导出" value="${esc(state.exp.target_dir)}" />
        <button id="btn-run-export" class="btn btn-green full-width">导出完整工程并自动验证</button>
        <div class="btn-row">
          <button class="btn" id="btn-dl-json" style="font-size:11px">下载 graph.json</button>
          <button class="btn" id="btn-dl-py" style="font-size:11px">下载 model_custom.py</button>
          <button class="btn" id="btn-dl-design" style="font-size:11px">下载设计备份</button>
        </div>
        <div id="export-result-box"></div>
      </div>
    `;
    renderMigStatus();
    renderExportResult();
  }

  function renderMigStatus(job) {
    const box = $("mig-status-box");
    if (!box) return;
    if (job) {
      if (job.status === "running") {
        box.innerHTML = T`<div style="margin-top:10px">
          <div class="kv-row"><span class="k">后台任务执行中</span><span class="v">${job.progress}%</span></div>
          <div class="progress-track"><div class="progress-fill" style="width:${job.progress}%"></div></div>
          <div class="muted-small">${esc(job.stage)}</div>
        </div>`;
        return;
      }
      if (job.status === "error") {
        box.innerHTML = T`<div class="issue-item error" style="margin-top:10px">继承失败：${esc(job.error || "")}</div>`;
        return;
      }
      if (job.status === "done" && job.result) {
        const r = job.result;
        box.innerHTML = T`<div class="card" style="margin-top:10px;margin-bottom:0;background:rgba(52,211,153,0.06);border-color:rgba(52,211,153,0.35)">
          <div class="kv-row"><span class="k">结果</span><span class="v"><span class="pass-badge">继承完成</span></span></div>
          <div class="kv-row"><span class="k">源权重被继承比例</span><span class="v" style="color:#6ee7b7">${(r.matched_params_in_source_ratio * 100).toFixed(2)}%</span></div>
          <div class="kv-row"><span class="k">新模型继承参数占比</span><span class="v">${(r.matched_param_ratio * 100).toFixed(2)}%</span></div>
          <div class="kv-row"><span class="k">匹配张量 / 新初始化张量</span><span class="v">${r.matched_tensors} / ${r.new_tensors}</span></div>
          <div class="kv-row"><span class="k">源中未使用张量</span><span class="v">${r.skipped_source_tensors}</span></div>
          <div class="kv-row"><span class="k">文件大小</span><span class="v">${r.output_size_gb} GB</span></div>
          <div style="font-size:10px;color:#94a3b8;margin-top:6px">SHA-256:</div>
          <div class="mono-box" style="font-size:9.5px">${esc(r.sha256)}</div>
          <div style="font-size:10px;color:#94a3b8;margin-top:4px;word-break:break-all">${esc(r.output)}</div>
          <div class="hint-text">已同时保存配套拓扑文件 <code>${esc(r.sidecar_graph || "")}</code>（下次导入此 .pth 可完整还原自定义连线）。</div>
          ${downloadLinkHtml(r)}
        </div>`;
        return;
      }
    }
  }

  function renderExportResult() {
    const box = $("export-result-box");
    if (!box) return;
    const r = state.lastExport;
    if (!r) { box.innerHTML = ""; return; }
    if (r.error) {
      box.innerHTML = `<div class="issue-item error" style="margin-top:10px">${esc(r.error)}</div>`;
      return;
    }
    box.innerHTML = T`<div class="card" style="margin-top:10px;margin-bottom:0;background:rgba(52,211,153,0.06);border-color:rgba(52,211,153,0.3)">
      <div class="kv-row"><span class="k">子进程独立验证</span><span class="v"><span class="${r.verify_ok ? "pass-badge" : "fail-badge"}">${r.verify_ok ? T("通过 ✓") : T("未通过")}</span></span></div>
      <div style="font-size:10.5px;color:#cbd5e1;margin:6px 0;word-break:break-all">${esc(r.dir)}</div>
      <div class="chip-row">${(r.files || []).map((f) => `<span class="nbadge">${esc(f)}</span>`).join("")}</div>
      ${!r.verify_ok ? `<pre class="code-block">${esc(r.verify_msg || "")}</pre>` : ""}
    </div>`;
  }

  async function runMigrate() {
    const payload = {
      graph: state.graph,
      source: ($("mig-source")?.value || "").trim(),
      out: ($("mig-out")?.value || "").trim(),
      mode: state.mig.mode,
      dtype: state.mig.dtype,
      overwrite: $("mig-overwrite")?.checked || false,
      post_check: false,
    };
    if (payload.source === payload.out) { toast(T("输出路径不能与源权重相同"), "error"); return; }
    const r = await fetch("/api/migrate_weights", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((res) => res.json());
    if (r.error || !r.job_id) {
      toast(r.error || T("启动任务失败"), "error");
      renderMigStatus({ status: "error", error: r.error || T("启动失败") });
      return;
    }
    toast(T("已在后台开始继承全尺寸权重（约需 1~2 分钟，不占用 GPU）"));
    clearInterval(state.migPolling);
    state.migPolling = setInterval(async () => {
      try {
        const job = await fetch("/api/job/" + r.job_id).then((x) => x.json());
        renderMigStatus(job);
        if (job.status === "done" || job.status === "error") {
          clearInterval(state.migPolling);
          toast(job.status === "done" ? T("新初始权重已生成并写入 SHA-256") : (T("权重继承失败: ") + (job.error || "")), job.status === "done" ? "success" : "error");
        }
      } catch (e) {}
    }, 1200);
  }

  async function runExport() {
    const target_dir = ($("exp-dir")?.value || "").trim();
    state.exp.target_dir = target_dir;
    toast(T("正在导出工程并在子进程中验证…"));
    const r = await fetch("/api/export", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ graph: state.graph, target_dir }),
    }).then((res) => res.json());
    state.lastExport = r;
    renderExportResult();
    if (r.error) toast(T("导出失败: ") + r.error, "error");
    else toast(r.verify_ok ? T("导出成功且子进程独立验证通过！") : T("已导出，但子进程验证失败，请查看详情"), r.verify_ok ? "success" : "error");
  }

  function defaultCkptOutPath() {
    const base = (state.knownPaths.export_root || "exports").replace(/[\\/]+$/, "");
    const slug = (state.graph.name || "custom_model").replace(/[^0-9a-zA-Z_一-龥-]+/g, "_").slice(0, 24);
    const ts = new Date().toISOString().slice(11, 19).replace(/:/g, "");
    return `${base}\\checkpoints\\${slug}_ckpt_${ts}.pth`;
  }

  function downloadLinkHtml(r) {
    const root = state.knownPaths.export_root || "";
    if (root && r.output && r.output.startsWith(root)) {
      const url = "/api/download_export?path=" + encodeURIComponent(r.output);
      return T`<div class="btn-row" style="margin-top:8px">
        <a class="btn btn-gold" href="${url}" style="font-size:11px">浏览器下载此 .pth</a>
        <button class="btn" style="font-size:11px" onclick="navigator.clipboard && navigator.clipboard.writeText('${esc(r.output).replace(/\\/g, "\\\\")}').then(()=>alert('已复制路径'))">复制路径</button>
      </div><div class="hint-text">提示：文件已经直接写入你本机上面的路径；「浏览器下载」适合另存一份或下载到别的盘符，大模型（3GB+）直接复制原路径使用更省空间。</div>`;
    }
    return T`<div class="btn-row" style="margin-top:8px"><button class="btn" style="font-size:11px" onclick="navigator.clipboard && navigator.clipboard.writeText('${esc(r.output).replace(/\\/g, "\\\\")}').then(()=>alert('已复制路径'))">复制文件路径</button></div>`;
  }

  function openCkptModal() {
    if (!state.ckpt.source) state.ckpt.source = state.knownPaths.v5_sft || "";
    if (!state.ckpt.out) state.ckpt.out = defaultCkptOutPath();
    $("ckpt-source").value = state.ckpt.source;
    $("ckpt-out").value = state.ckpt.out;
    $("ckpt-mode").value = state.ckpt.layerMode;
    $("ckpt-dtype").value = state.ckpt.dtype;
    $("ckpt-overwrite").checked = state.ckpt.overwrite;
    document.querySelectorAll('input[name="ckpt-srcmode"]').forEach((r) => { r.checked = r.value === state.ckpt.srcMode; });
    $("ckpt-inherit-fields").classList.toggle("hidden", state.ckpt.srcMode === "fresh");
    renderCkptJobResult();
    $("modal-ckpt").classList.remove("hidden");
  }

  function renderCkptJobResult(job) {
    const box = $("ckpt-result");
    if (!box) return;
    if (job) {
      if (job.status === "running") {
        box.innerHTML = T`<div style="margin-top:10px">
          <div class="kv-row"><span class="k">正在生成权重文件</span><span class="v">${job.progress}%</span></div>
          <div class="progress-track"><div class="progress-fill" style="width:${job.progress}%"></div></div>
          <div class="muted-small">${esc(job.stage)}</div>
        </div>`;
        return;
      }
      if (job.status === "error") {
        box.innerHTML = `<div class="issue-item error" style="margin-top:10px">${esc(job.error || T("任务失败"))}</div>`;
        return;
      }
    }
    if (state.lastCkptResult) {
      const r = state.lastCkptResult;
      box.innerHTML = T`<div class="card" style="margin-top:10px;background:rgba(52,211,153,0.06);border-color:rgba(52,211,153,0.35)">
        <div class="card-title">Checkpoint 已写出 <span class="pass-badge">完成</span></div>
        <div class="kv-row"><span class="k">模式</span><span class="v">${r.mode === "fresh_init" ? T("纯新初始化 (fresh_init)") : T("继承源权重")}</span></div>
        ${r.mode !== "fresh_init" ? T`<div class="kv-row"><span class="k">源权重继承比例</span><span class="v" style="color:#6ee7b7">${(r.matched_params_in_source_ratio * 100).toFixed(2)}%</span></div>` : ""}
        <div class="kv-row"><span class="k">文件大小</span><span class="v">${r.output_size_gb} GB</span></div>
        <div style="font-size:10px;color:#94a3b8;margin-top:5px">SHA-256:</div>
        <div class="mono-box" style="font-size:9px">${esc(r.sha256)}</div>
        <div style="font-size:10px;color:#cbd5e1;margin-top:5px;word-break:break-all">${esc(r.output)}</div>
        ${downloadLinkHtml(r)}
      </div>`;
    }
  }

  async function runCkptExport() {
    const srcMode = document.querySelector('input[name="ckpt-srcmode"]:checked')?.value || "inherit";
    const source = $("ckpt-source").value.trim();
    const out = $("ckpt-out").value.trim();
    state.ckpt = {
      srcMode, source, out,
      layerMode: $("ckpt-mode").value,
      dtype: $("ckpt-dtype").value,
      overwrite: $("ckpt-overwrite").checked,
    };
    const an = state.analysis;
    if (an && an.error_count > 0) { toast(T("图中有连接/结构错误，请先修复后再导出权重"), "error"); return; }
    const r = await fetch("/api/export_checkpoint", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        graph: state.graph, source, out, mode: state.ckpt.layerMode, dtype: state.ckpt.dtype,
        overwrite: state.ckpt.overwrite, fresh_only: srcMode === "fresh", post_check: false,
      }),
    }).then((res) => res.json());
    if (r.error || !r.job_id) {
      $("ckpt-result").innerHTML = `<div class="issue-item error" style="margin-top:10px">${esc(r.error || T("启动导出失败"))}</div>`;
      return;
    }
    const jid = r.job_id;
    const btn = $("btn-ckpt-run");
    btn.disabled = true;
    btn.textContent = T("正在后台生成权重…");
    const timer = setInterval(async () => {
      try {
        const job = await fetch("/api/job/" + jid).then((x) => x.json());
        renderCkptJobResult(job);
        if (job.status === "done" || job.status === "error") {
          clearInterval(timer);
          btn.disabled = false;
          btn.textContent = T("生成并写出权重 Checkpoint");
          if (job.status === "done") {
            state.lastCkptResult = job.result;
            renderCkptJobResult();
            toast(T("新的权重 Checkpoint 已生成，拓扑文件已一并保存"), "success");
          } else toast(T("权重生成失败: ") + (job.error || ""), "error");
        }
      } catch (e) {}
    }, 1000);
  }

  function downloadText(filename, text, mime = "application/octet-stream") {
    const blob = new Blob([text], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }

  // ==================== 权重导入模态框 ====================
  async function runInspectCheckpoint() {
    const path = $("import-path").value.trim();
    const box = $("import-result");
    box.innerHTML = T`<div class="hint-text">正在 mmap 读取权重头与张量元数据…</div>`;
    const r = await fetch("/api/inspect_checkpoint", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, build_graph: true }),
    }).then((x) => x.json());
    if (r.error) {
      box.innerHTML = `<div class="issue-item error" style="margin-top:10px">${esc(r.error)}</div>`;
      return;
    }
    state.importPreview = r;
    const sg = r.suggested_graph;
    const an = sg ? await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ graph: sg }) }).then((x) => x.json()) : null;
    box.innerHTML = T`<div class="card" style="margin-top:10px">
      <div class="kv-row"><span class="k">文件大小</span><span class="v">${r.size_gb} GB</span></div>
      <div class="kv-row"><span class="k">张量数 / 总参数</span><span class="v">${r.num_tensors} / ${fmtParams(r.total_params)}</span></div>
      <div class="kv-row"><span class="k">数据类型</span><span class="v">${esc(r.dtypes.join(", "))}</span></div>
      <div class="kv-row"><span class="k">读取耗时</span><span class="v">${r.elapsed_sec}s</span></div>
      ${r.restored_full_graph ? T`<div class="issue-item" style="background:rgba(52,211,153,.1);border-color:rgba(52,211,153,.35);color:#a7f3d0">✓ 检测到配套 .graph.json 拓扑文件：已 100% 还原自定义跨层跳连、多路并联与外挂结构（非近似推断）</div>` : ""}
      ${sg ? T`<div class="kv-row"><span class="k">识别重建</span><span class="v" style="font-size:11px">${esc(sg.name)} (${an?.block_order?.length || 0} 层)</span></div>` : T`<div class="issue-item warning">未自动重建结构: ${esc(r.graph_error || "")}</div>`}
      ${sg ? T`<div class="btn-row">
        <button class="btn btn-accent" id="btn-apply-import-graph">${r.restored_full_graph ? T("完整恢复原自定义设计到画布") : T("用重建结构替换画布")}</button>
        <button class="btn" id="btn-import-as-source">仅设为继承源权重</button>
      </div>` : T`<div class="btn-row"><button class="btn" id="btn-import-as-source">仅设为继承源权重</button></div>`}
    </div>`;
  }

  // ==================== 从零新建、导入与快照 ====================
  function createMinimalLMGraph() {
    const g = Object.assign({}, state.defaultGlobals, {
      hidden_size: 512, vocab_size: 32000, seq_len: 1024,
      num_attention_heads: 8, num_key_value_heads: 2, head_dim: 64,
      n_shared_experts: 0, swiglu_clamp: false, intermediate_size: 1024,
    });
    const nodes = [
      { id: "src_ids", type: "src_ids", name: T("Token 输入 input_ids"), x: 120, y: 40, params: {} },
      { id: "emb", type: "embed_tokens", name: T("词嵌入 Embedding"), x: 460, y: 40, params: { hidden_size: null, vocab_size: null } },
      { id: "lm", type: "lm_head", name: T("LM 输出头"), x: 460, y: 240, params: { vocab_size: null, tie_embeddings: true, strip_injected: true } },
    ];
    const edges = [
      { id: "e_ids", source: "src_ids", sourcePort: "out", target: "emb", targetPort: "ids" },
      { id: "e_emb_lm", source: "emb", sourcePort: "out", target: "lm", targetPort: "hidden" },
    ];
    return { name: T("从零起步 · 最小可运行语言骨架"), globals: g, nodes, edges };
  }

  function createAtomBlockGraph() {
    const g = Object.assign({}, state.defaultGlobals, {
      hidden_size: 256, vocab_size: 32000, seq_len: 1024, swiglu_clamp: false,
      num_attention_heads: 8, num_key_value_heads: 2, head_dim: 32,
    });
    const nodes = [
      { id: "src_ids", type: "src_ids", name: T("Token 输入"), x: 120, y: 20, params: {} },
      { id: "emb", type: "embed_tokens", name: T("词嵌入表 D=256"), x: 440, y: 20, params: { hidden_size: 256, vocab_size: 32000 } },
      { id: "ln", type: "layer_norm", name: T("块前 LayerNorm"), x: 440, y: 170, params: { dim: null, eps: null } },
      { id: "v_lin", type: "linear_proj", name: T("值投影 Linear"), x: 200, y: 320, params: { out_dim: 256, bias: false } },
      { id: "g_lin", type: "linear_proj", name: T("门控分支 Linear"), x: 640, y: 320, params: { out_dim: 256, bias: false } },
      { id: "conv", type: "conv1d_seq", name: T("时序卷积 k=5"), x: 200, y: 480, params: { out_dim: 256, kernel_size: 5, stride: 1, dilation: 1, bias: true, activation: "silu" } },
      { id: "gsig", type: "activation", name: T("Sigmoid 门控"), x: 640, y: 480, params: { act: "sigmoid", softmax_dim: -1 } },
      { id: "mul", type: "binary_op", name: T("门控相乘"), x: 420, y: 640, params: { op: "mul", transpose_b: true } },
      { id: "res", type: "expr_node", name: T("残差融合 x+0.5·y"), x: 440, y: 790, params: { expr: "a + p0 * b", p0: 0.5, p1: 0, p2: 0 } },
      { id: "ln_out", type: "layer_norm", name: T("输出 LayerNorm"), x: 440, y: 940, params: { dim: null, eps: null } },
      { id: "lm", type: "lm_head", name: T("LM 输出头"), x: 440, y: 1080, params: { vocab_size: 32000, tie_embeddings: false, strip_injected: true } },
    ];
    const E = (s, sp, t, tp, i) => ({ id: "e_" + i, source: s, sourcePort: sp, target: t, targetPort: tp });
    const edges = [
      E("src_ids", "out", "emb", "ids", 1), E("emb", "out", "ln", "in", 2),
      E("ln", "out", "v_lin", "in", 3), E("ln", "out", "g_lin", "in", 4),
      E("v_lin", "out", "conv", "in", 5), E("g_lin", "out", "gsig", "in", 6),
      E("conv", "out", "mul", "a", 7), E("gsig", "out", "mul", "b", 8),
      E("emb", "out", "res", "a", 9), E("mul", "out", "res", "b", 10),
      E("res", "out", "ln_out", "in", 11), E("ln_out", "out", "lm", "hidden", 12),
    ];
    // 残差输入直接取 ln 前主干（emb），对应自定义非标准块
    return { name: T("从零纯积木 · 门控卷积混合块骨架"), globals: g, nodes, edges };
  }

  async function loadNewGraph(g, label) {
    if (!g || !Array.isArray(g.nodes)) { toast(T("设计文件格式不正确（缺少 nodes 数组）"), "error"); return; }
    snapshot();
    const clean = JSON.parse(JSON.stringify(g));
    clean.globals = Object.assign({}, state.defaultGlobals, clean.globals || {});
    clean.edges = Array.isArray(clean.edges) ? clean.edges : [];
    clean.nodes.forEach((n, i) => {
      n.params = Object.assign({}, n.params || {});
      n.x = Number(n.x ?? 400); n.y = Number(n.y ?? 100);
      n.name = n.name || getSpec(n.type).label;
      n.id = n.id || uid("imp");
    });
    state.graph = clean;
    state.selectedNodeId = null; state.selectedEdgeId = null;
    state.selectedIds.clear();
    state.moeExpanded.clear(); state.moeDemo = {};
    renderGlobalForm();
    await refreshAll(true);
    layoutClean();
    fitReadable();
    toast(T`已载入「${label || clean.name || T("新设计")}」（按 Ctrl+Z 可撤销返回原图）`, "success");
  }

  async function importJsonFile(file) {
    try {
      const txt = await file.text();
      const data = JSON.parse(txt);
      const g = data && Array.isArray(data.nodes) ? data : (data && data.graph && Array.isArray(data.graph.nodes) ? data.graph : null);
      if (!g) { toast(T("该 JSON 不是 Matrix Studio 图设计文件（找不到 nodes 字段）"), "error"); return; }
      await loadNewGraph(g, g.name || file.name);
    } catch (e) {
      toast(T("读取设计 JSON 失败: ") + e.message, "error");
    }
  }

  function loadSnapshots() {
    try { state.snapshots = JSON.parse(localStorage.getItem("matrix_studio_snaps_v1") || "[]"); } catch (e) { state.snapshots = []; }
  }

  function persistSnapshots() {
    try { localStorage.setItem("matrix_studio_snaps_v1", JSON.stringify(state.snapshots.slice(0, 40))); } catch (e) { toast(T("localStorage 空间不足，请先下载备份"), "error"); }
  }

  function renderSnapList() {
    loadSnapshots();
    const box = $("snap-list");
    if (!box) return;
    if (!state.snapshots.length) {
      box.innerHTML = T`<div class="hint-text">还没有保存过快照。给当前设计起个名字点「保存快照」，之后改乱了可以一键切回对比。</div>`;
      return;
    }
    box.innerHTML = state.snapshots.map((s) => T`<div class="snap-row">
      <div class="snap-head">
        <span class="snap-title">${esc(s.name)}</span>
        <div style="display:flex;gap:6px">
          <button class="mini-btn primary-mini" data-snap-act="load" data-sid="${s.id}">恢复</button>
          <button class="mini-btn" data-snap-act="dl" data-sid="${s.id}">下载</button>
          <button class="mini-btn danger-mini" data-snap-act="del" data-sid="${s.id}">删除</button>
        </div>
      </div>
      <div class="snap-meta">${esc(s.ts)} · ${s.nodeCount} 个节点 · 参数量 ${esc(s.paramsText)}</div>
    </div>`).join("");
  }

  // ==================== 多选、框选与批量串联 ====================
  function syncSelectionVisuals() {
    state.nodeEls.forEach((el, id) => {
      el.classList.toggle("multi-selected", state.selectedIds.has(id));
      el.classList.toggle("selected", id === state.selectedNodeId && !state.selectedIds.has(id));
    });
    updateSelBar();
  }

  function updateSelBar() {
    const bar = $("sel-bar");
    if (!bar) return;
    const n = state.selectedIds ? state.selectedIds.size : 0;
    bar.classList.toggle("hidden", n === 0);
    $("sel-count").textContent = T`已选 ${n} 项`;
  }

  function updateEmptyHint() {
    const el = $("empty-canvas-hint");
    if (!el) return;
    el.classList.toggle("hidden", !(state.graph && state.graph.nodes.length === 0));
  }

  function mainInputPort(n) {
    const spec = getSpec(n.type);
    for (const k of ["hidden", "in", "main", "a", "ids", "pixels", "mel"]) {
      if ((spec.inputs || []).some((p) => p.id === k)) return k;
    }
    return (spec.inputs || [])[0]?.id || null;
  }

  function mainOutputPort(n) {
    const spec = getSpec(n.type);
    for (const k of ["out", "logits"]) {
      if ((spec.outputs || []).some((p) => p.id === k)) return k;
    }
    return (spec.outputs || [])[0]?.id || null;
  }

  function selectedNodesSorted() {
    const orderIdx = {};
    (state.analysis?.order || []).forEach((id, i) => { orderIdx[id] = i; });
    return Array.from(state.selectedIds || []).map(getNode).filter(Boolean)
      .sort((a, b) => ((orderIdx[a.id] ?? 9999) - (orderIdx[b.id] ?? 9999)) || (a.y - b.y));
  }

  function rawWireLink(s, sp, t, tp, replaceSingle) {
    if (s === t || !s || !t || !sp || !tp) return;
    if (replaceSingle) {
      state.graph.edges = state.graph.edges.filter((e) => !(e.target === t && e.targetPort === tp));
    }
    state.graph.edges.push({ id: uniqueEdgeId(), source: s, sourcePort: sp, target: t, targetPort: tp });
  }

  function wireSelectedInSequence() {
    const list = selectedNodesSorted().filter((n) => mainOutputPort(n));
    if (list.length < 2) { toast(T("请至少选择 2 个有输出端口的节点"), "error"); return; }
    snapshot();
    for (let i = 0; i < list.length - 1; i++) {
      const a = list[i], b = list[i + 1];
      const ip = mainInputPort(b);
      if (ip) rawWireLink(a.id, mainOutputPort(a), b.id, ip, !MULTI_PORTS.has(b.type + ":" + ip));
    }
    refreshLight();
    toast(T`已按拓扑顺序串联选中的 ${list.length} 个节点`, "success");
  }

  function duplicateAndChainSelected(totalOverride) {
    const total = Math.max(1, Math.min(64, Number(totalOverride ?? $("rep-total")?.value ?? 2) || 2));
    const list = selectedNodesSorted();
    if (!list.length) { toast(T("请先框选或 Ctrl+点击选中节点"), "error"); return; }
    if (total < 2) { toast(T("总份数至少为 2（设为 2 表示原段 + 1 份拷贝）；只想串联请点「串联选中」")); return; }
    snapshot();

    const S = new Set(list.map((n) => n.id));
    const internalEdges = state.graph.edges.filter((e) => S.has(e.source) && S.has(e.target));
    const minY = Math.min(...list.map((n) => n.y));
    const maxBottom = Math.max(...list.map((n) => n.y + (n._h || 140)));
    const bandH = Math.max(160, maxBottom - minY + 60);

    const entryTargets = []; // 原节点对象列表：作为下一段主链输入入口
    for (const n of list) {
      const mp = mainInputPort(n);
      if (!mp) continue;
      const hasInOnMp = state.graph.edges.some((e) => e.target === n.id && e.targetPort === mp);
      const hasExtIn = state.graph.edges.some((e) => e.target === n.id && e.targetPort === mp && !S.has(e.source));
      if (!hasInOnMp || hasExtIn) entryTargets.push({ node: n, port: mp });
    }
    const exitNode = [...list].reverse().find((n) => mainOutputPort(n)) || list[list.length - 1];
    const exitPort = mainOutputPort(exitNode);

    const idMaps = [];
    idMaps[0] = {};
    for (const n of list) idMaps[0][n.id] = n.id;

    // 外部输出边（除旁路抽头 motion_bridge 外）改接到最后一份拷贝
    const extOutEdges = total > 1 ? state.graph.edges.filter((e) => S.has(e.source) && !S.has(e.target) && getNode(e.target)?.type !== "motion_bridge") : [];
    const extOutIds = new Set(extOutEdges.map((e) => e.id));
    state.graph.edges = state.graph.edges.filter((e) => !extOutIds.has(e.id));

    const allIds = new Set(state.graph.nodes.map((n) => n.id));
    for (let k = 1; k < total; k++) {
      idMaps[k] = {};
      for (const orig of list) {
        let nid = uid("cp");
        while (allIds.has(nid)) nid = uid("cp");
        allIds.add(nid);
        idMaps[k][orig.id] = nid;
        const cp = JSON.parse(JSON.stringify(orig));
        cp.id = nid;
        cp.name = T`${orig.name || orig.id} · 份${k + 1}`;
        cp.x = orig.x;
        cp.y = orig.y + k * bandH;
        if (cp.type === "transformer_block") cp.params.origin_layer_id = null;
        state.graph.nodes.push(cp);
      }
      for (const ie of internalEdges) {
        state.graph.edges.push({
          id: uniqueEdgeId(), source: idMaps[k][ie.source], sourcePort: ie.sourcePort,
          target: idMaps[k][ie.target], targetPort: ie.targetPort,
        });
      }
    }

    // 段与段首尾串联
    for (let k = 1; k < total; k++) {
      const prevExitId = idMaps[k - 1][exitNode.id];
      const entryMap = entryTargets.length ? entryTargets : (mainInputPort(list[0]) ? [{ node: list[0], port: mainInputPort(list[0]) }] : []);
      for (const et of entryMap) {
        const tId = idMaps[k][et.node.id];
        const single = !MULTI_PORTS.has(et.node.type + ":" + et.port);
        rawWireLink(prevExitId, exitPort, tId, et.port, single);
      }
    }

    // 外部输出重接到最后一份拷贝的对应节点
    for (const eo of extOutEdges) {
      const newSrc = idMaps[total - 1][eo.source] || eo.source;
      rawWireLink(newSrc, eo.sourcePort, eo.target, eo.targetPort, false);
    }

    state.selectedIds = new Set(list.map((n) => n.id));
    refreshLight().then(() => {
      // 把整段（含新拷贝）纳入选中高亮
      const allNew = new Set();
      for (let k = 0; k < total; k++) for (const id of Object.values(idMaps[k])) allNew.add(id);
      state.selectedIds = allNew;
      syncSelectionVisuals();
    });
    toast(T`已把选中的 ${list.length} 个节点复制串联为 ${total} 份（内部拓扑完整保留，新拷贝已接入原外部出线）`, "success");
  }

  function deleteSelectedNodes() {
    const ids = new Set(state.selectedIds || []);
    if (ids.size === 0 && state.selectedNodeId) ids.add(state.selectedNodeId);
    if (!ids.size) return;
    snapshot();
    state.graph.nodes = state.graph.nodes.filter((n) => !ids.has(n.id));
    state.graph.edges = state.graph.edges.filter((e) => !ids.has(e.source) && !ids.has(e.target));
    state.selectedIds.clear();
    if (state.selectedNodeId && ids.has(state.selectedNodeId)) state.selectedNodeId = null;
    refreshLight();
    toast(T`已删除 ${ids.size} 个选中节点`);
  }

  // ==================== 加载权重直接生成实测 UI ====================
  function renderGenCardHtml() {
    const f = state.genForm;
    if (!f.ckpt) f.ckpt = state.mig.source || state.knownPaths.v5_sft || "";
    return T`<div class="card">
      <div class="card-title">加载权重并真实生成一句话</div>
      <div class="hint-text" style="margin-top:0">直接把当前画布模型实例化到 GPU（不足时自动用 CPU）并做自回归生成，用来检验「改结构/换层序/继承权重」后模型是否依然会说人话。生成完自动释放显存。</div>
      <div class="field-label" style="font-size:11px;color:var(--muted);margin-top:8px">提示词 (prompt)</div>
      <input id="gen-prompt" class="text-input" style="width:100%" value="${esc(f.prompt)}" />
      <div class="field-label" style="font-size:11px;color:var(--muted);margin-top:6px">加载的权重路径（.pth / .safetensors / HF 目录；留空则用纯随机初始化测试）</div>
      <input id="gen-ckpt" class="text-input mono" style="width:100%;font-size:11px" value="${esc(f.ckpt)}" placeholder="例如 .pth 或导出的自定义 checkpoint" />
      <div class="chip-row">
        ${state.knownPaths.v5_sft ? T('<button class="chip-btn" data-gen-fill="v5">填 V5 SFT</button>') : ""}
        <button class="chip-btn" data-gen-fill="last">填刚导出的权重</button>
        <button class="chip-btn" data-gen-fill="">清空（测随机初始化）</button>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px">
        <label class="rep-label">新 token 数 <input id="gen-maxnew" type="number" value="${f.maxNew}" min="1" max="128" style="width:56px" /></label>
        <label class="rep-label">温度 (0=贪婪) <input id="gen-temp" type="number" step="0.1" value="${f.temp}" min="0" max="5" style="width:56px" /></label>
        <label style="font-size:11px;color:#cbd5e1;display:flex;align-items:center;gap:4px"><input type="checkbox" id="gen-wrap" ${f.wrap ? "checked" : ""} /> ChatML 包装</label>
      </div>
      <input id="gen-tok" class="text-input mono" style="width:100%;font-size:11px;margin-top:6px" value="${esc(f.tok)}" placeholder="Tokenizer 路径（留空自动检测；非本机默认模型时请指定）" />
      <button id="btn-run-gen" class="btn btn-accent full-width">加载模型并生成</button>
      <div id="gen-result-box"></div>
    </div>`;
  }

  function renderGenResult(job) {
    const box = $("gen-result-box");
    if (!box) return;
    if (job) {
      if (job.status === "running") {
        box.innerHTML = T`<div style="margin-top:10px">
          <div class="kv-row"><span class="k">后台任务运行中</span><span class="v">${job.progress}%</span></div>
          <div class="progress-track"><div class="progress-fill" style="width:${job.progress}%"></div></div>
          <div class="muted-small">${esc(job.stage)}</div>
        </div>`;
        return;
      }
      if (job.status === "error") {
        box.innerHTML = `<div class="issue-item error" style="margin-top:10px">${esc(job.error || T("生成失败"))}</div>`;
        return;
      }
    }
    if (state.lastGenResult) {
      const r = state.lastGenResult;
      box.innerHTML = T`<div class="card" style="margin-top:10px;margin-bottom:0;background:rgba(34,211,238,0.05);border-color:rgba(34,211,238,.3)">
        <div class="kv-row"><span class="k">运行环境</span><span class="v">${esc(r.device)} · ${esc(r.dtype)} · ${r.new_token_count} tokens</span></div>
        <div class="kv-row"><span class="k">生成耗时 / 速度</span><span class="v">${r.gen_seconds}s (${r.tok_per_sec} tok/s)</span></div>
        ${r.matched_param_ratio !== null && r.matched_param_ratio !== undefined ? T`<div class="kv-row"><span class="k">源权重继承比例</span><span class="v">${(r.matched_params_in_source_ratio * 100).toFixed(1)}%</span></div>` : ""}
        <div style="font-size:11px;color:#67e8f9;margin-top:6px">模型生成的回复：</div>
        <div class="mono-box" style="color:#f8fafc;font-size:13px;line-height:1.6;background:#0b1528">${esc(r.generated_text || T("(生成结束（可能立即遇到 EOS）"))}</div>
        <div class="hint-text">${esc(r.note || "")}${r.stopped_on_eos ? T(" 已正常命中结束符停止。") : ""}</div>
      </div>`;
    }
  }

  function runGenTask() {
    state.genForm = {
      prompt: $("gen-prompt")?.value || "", ckpt: ($("gen-ckpt")?.value || "").trim(),
      maxNew: Number($("gen-maxnew")?.value || 24), temp: Number($("gen-temp")?.value || 0),
      wrap: $("gen-wrap")?.checked !== false, tok: ($("gen-tok")?.value || "").trim(),
    };
    fetch("/api/generate_text", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        graph: state.graph, checkpoint: state.genForm.ckpt, prompt: state.genForm.prompt,
        max_new_tokens: state.genForm.maxNew, temperature: state.genForm.temp,
        chat_wrap: state.genForm.wrap, tokenizer: state.genForm.tok, mode: state.mig.mode,
      }),
    }).then((r) => r.json()).then((r) => {
      if (r.error || !r.job_id) {
        renderGenResult({ status: "error", error: r.error || T("启动生成失败") });
        return;
      }
      const btn = $("btn-run-gen");
      if (btn) { btn.disabled = true; btn.textContent = T("正在加载与生成…"); }
      clearInterval(state.genTimer);
      state.genTimer = setInterval(async () => {
        try {
          const job = await fetch("/api/job/" + r.job_id).then((x) => x.json());
          renderGenResult(job);
          if (job.status === "done" || job.status === "error") {
            clearInterval(state.genTimer);
            if (btn) { btn.disabled = false; btn.textContent = T("加载模型并生成"); }
            if (job.status === "done") { state.lastGenResult = job.result; renderGenResult(); toast(T("生成完成，模型显存已释放"), "success"); }
          }
        } catch (e) {}
      }, 1200);
    });
  }

  // ==================== 中层块生成、模板、批量宽度、循环打包 ====================
  function renderMatrixBlockSvg(n, anNode) {
    const ex = anNode?.extra || {};
    const di = ex.d_in || 512, dm = ex.d_mid || 1024, do_ = ex.d_out || di;
    const mx = Math.max(di, dm, do_, 1);
    const mode = n.params?.mode || "mlp";
    const res = n.params?.residual !== false;
    const pn = n.params?.pre_norm !== false;
    const bar = (y, label, val, sub, col) => {
      const w = Math.max(4, Math.min(150, val / mx * 150));
      return `<text x="4" y="${y + 9}" fill="#cbd5e1" font-size="10">${label}</text>
        <rect x="52" y="${y}" width="150" height="12" rx="3" fill="rgba(148,163,184,.12)"/>
        <rect x="52" y="${y}" width="${w}" height="12" rx="3" fill="${col}"/>
        <text x="208" y="${y + 9}" fill="#94a3b8" font-size="9">${sub}</text>`;
    };
    let rows = `<text x="4" y="14" fill="#67e8f9" font-size="10">${pn ? T("输入 x → RMSNorm → ") : T("输入 x → ")}${mode === "gated" ? T("SwiGLU 门控三矩阵") : T("两层 MLP 矩阵")}</text>`;
    rows += bar(24, "W_in", di, `${di}`, "#64748b");
    if (mode === "gated") {
      rows += bar(42, "gate", dm, `${di}×${dm}`, "#60a5fa");
      rows += bar(60, "up", dm, `${di}×${dm}`, "#818cf8");
      rows += bar(78, "down", dm, `${dm}×${do_}`, "#34d399");
    } else {
      rows += bar(42, "W1", dm, `${di}×${dm}`, "#60a5fa");
      rows += bar(60, "W2", dm, `${dm}×${do_}`, "#34d399");
    }
    let extraY = 100;
    if (res) {
      rows += bar(98, "skip", di, di === do_ ? T("恒等残差") : T`${di}×${do_} (自动投影)`, "#fbbf24");
      extraY = 118;
    }
    rows += T`<text x="4" y="${extraY}" fill="#67e8f9" font-size="9.5">本块参数 ${fmtParams(anNode?.params_total || 0)}</text>`;
    return `<svg viewBox="0 0 330 ${extraY + 12}" style="width:100%;height:auto;background:#0c1426;border-radius:7px;border:1px solid rgba(148,163,184,.12)">${rows}</svg>`;
  }

  function loadTemplates() {
    try { return JSON.parse(localStorage.getItem("matrix_studio_tpls_v1") || "[]"); } catch (e) { return []; }
  }

  function persistTemplates(tpls) {
    try { localStorage.setItem("matrix_studio_tpls_v1", JSON.stringify(tpls.slice(0, 50))); } catch (e) {}
  }

  function saveSelectionAsTemplate() {
    const list = selectedNodesSorted();
    if (list.length < 2) { toast(T("请框选至少 2 个节点再存为模板"), "error"); return; }
    const S = new Set(list.map((n) => n.id));
    const minX = Math.min(...list.map((n) => n.x)), minY = Math.min(...list.map((n) => n.y));
    const baseName = ($("snap-name")?.value || state.graph.name || T("自定义块")).slice(0, 16);
    const tplName = promptNameFallback(T`块模板 (${list.length} 节点)`);
    const nodesCopy = list.map((n) => ({
      id: n.id, type: n.type, name: n.name, params: JSON.parse(JSON.stringify(n.params || {})),
      dx: Math.round(n.x - minX), dy: Math.round(n.y - minY),
    }));
    const edgesCopy = state.graph.edges.filter((e) => S.has(e.source) && S.has(e.target)).map((e) => ({ ...e }));
    const tpls = loadTemplates();
    tpls.unshift({ id: uid("tpl"), name: tplName || baseName, nodes: nodesCopy, edges: edgesCopy, ts: new Date().toLocaleString() });
    persistTemplates(tpls);
    renderPalette();
    toast(T`已保存自定义块模板「${tplName || baseName}」，左侧可点击反复实例化`, "success");
  }

  function promptNameFallback(defName) {
    // 不弹原生 prompt，使用一个编号友好的默认名，用户可在模板标题自定义前重命名
    return defName;
  }

  function applyBatchWidth(w) {
    const ids = Array.from(state.selectedIds || []);
    if (!ids.length && state.selectedNodeId) ids.push(state.selectedNodeId);
    snapshot();
    let cnt = 0;
    for (const id of ids) {
      const n = getNode(id);
      if (!n) continue;
      if (n.type === "transformer_block") { n.params.hidden_size = w; cnt++; }
      else if (n.type === "matrix_block" || n.type === "linear_proj" || n.type === "conv1d_seq") { n.params.out_dim = w; cnt++; }
    }
    refreshLight().then(() => { layoutClean(); });
    toast(T`已把 ${cnt} 个选中块的宽度统一设为 ${w}（输入宽度不同处已自动投影）`, "success");
  }

  function insertNodesIntoMainChain(newBlockNodes) {
    // 把一组新节点串成一条链，再插入当前主干末端（final_norm/lm_head 之前）
    if (!newBlockNodes.length) return;
    for (let i = 0; i < newBlockNodes.length - 1; i++) {
      const a = newBlockNodes[i], b = newBlockNodes[i + 1];
      rawWireLink(a.id, mainOutputPort(a) || "out", b.id, mainInputPort(b) || "hidden", !MULTI_PORTS.has(b.type + ":" + (mainInputPort(b) || "hidden")));
    }
    const ms = mainChainSequence().filter((n) => n.type !== "lm_head" && !(n.type === "rms_norm" && state.analysis?.nodes?.[n.id]?.is_final_norm));
    if (ms.length) {
      const lastOld = ms[ms.length - 1];
      const lastOldOut = mainOutputPort(lastOld) || "out";
      const firstNew = newBlockNodes[0], lastNew = newBlockNodes[newBlockNodes.length - 1];
      const entryTargets = state.graph.edges.filter((e) => e.source === lastOld.id && e.target !== firstNew.id && e.targetPort !== "ctx" && !["motion_bridge", "cross_attn_adapter"].includes(getNode(e.target)?.type));
      const targets = entryTargets.map((e) => ({ target: e.target, targetPort: e.targetPort }));
      const dropIds = new Set(entryTargets.map((e) => e.id));
      state.graph.edges = state.graph.edges.filter((e) => !dropIds.has(e.id));
      rawWireLink(lastOld.id, lastOldOut, firstNew.id, mainInputPort(firstNew) || "hidden", !MULTI_PORTS.has(firstNew.type + ":" + (mainInputPort(firstNew) || "hidden")));
      for (const t of targets) {
        rawWireLink(lastNew.id, mainOutputPort(lastNew) || "out", t.target, t.targetPort, false);
      }
    }
  }

  function runBlockBuilder() {
    snapshot();
    const arch = $("bd-arch").value;
    const D = Math.max(16, Number($("bd-hidden").value) || 512);
    const innerD = Math.max(16, Number($("bd-inner").value) || D * 2);
    const ffn = $("bd-ffn").value;
    const E = Math.max(2, Number($("bd-e").value) || 8);
    const K = Math.max(1, Number($("bd-k").value) || 2);
    const heads = Math.max(1, Number($("bd-heads").value) || 8);
    const kvh = Math.max(1, Math.min(heads, Number($("bd-kvh").value) || heads));
    const maskMode = $("bd-mask").value;
    const bstyle = $("bd-bstyle").value;
    const npos = $("bd-norm").value;
    const count = Math.max(1, Math.min(64, Number($("bd-count").value) || 1));
    const originRaw = $("bd-origin").value;
    const originStart = originRaw !== "" ? Number(originRaw) : null;
    const placeMode = $("bd-place").value;

    if (arch === "diffusion_latent") {
      // 生成完整潜变量去噪链（独立放在现有画布右侧或下方）
      const baseY = state.graph.nodes.length ? Math.max(...state.graph.nodes.map((n) => n.y + 160)) + 200 : 80;
      const baseX = 560;
      const newNodes = [];
      const addN = (t, id, x, y, params, name) => {
        const n = createNodeDataClient(t, id, x, y, params, name);
        newNodes.push(n); state.graph.nodes.push(n); return n;
      };
      const zin = addN("input_latent", uid("zin"), baseX, baseY, { latent_channels: 64 }, T`z_t 输入 (${D} 通道投影)`);
      const proj = addN("linear_proj", uid("lp"), baseX, baseY + 170, { out_dim: D, activation: "silu" }, T`输入投影 → ${D}`);
      const te = addN("timestep_embed", uid("te"), baseX - 380, baseY + 330, { out_dim: D, mlp_hidden: D }, T("时间步 t 嵌入"));
      const ca = addN("merge_add", uid("ca"), baseX, baseY + 330, { auto_project: true, scale_a: 1, scale_b: 1 }, T("+ 时间条件"));
      rawWireLink(zin.id, "out", proj.id, "in", true);
      rawWireLink(proj.id, "out", ca.id, "a", true);
      rawWireLink(te.id, "out", ca.id, "b", true);
      let prev = ca;
      for (let i = 0; i < count; i++) {
        const b = addN("transformer_block", uid("dit"), baseX, baseY + 480 + i * 20, {
          hidden_size: D, ffn_type: ffn === "hash_moe" ? "dense" : ffn, intermediate_size: innerD, moe_intermediate_size: innerD,
          num_experts: E, num_experts_per_tok: K, n_shared_experts: 0, num_attention_heads: heads, num_key_value_heads: kvh,
          head_dim: Math.max(8, Math.floor(D / heads)), mask_mode: "bidirectional", block_style: bstyle, norm_pos: npos,
          use_qk_norm: false, swiglu_clamp: false, origin_layer_id: null,
        }, T`DiT 去噪层 ${i + 1}`);
        b.y = prev.y + 170;
        rawWireLink(prev.id, "out", b.id, "hidden", true);
        prev = b;
      }
      const fn = addN("rms_norm", uid("fn"), baseX, prev.y + 170, { dim: null }, T("输出 RMSNorm"));
      const nh = addN("noise_pred_head", uid("np"), baseX, fn.y + 170, { out_channels: 64 }, T("噪声预测头 (64 通道)"));
      rawWireLink(prev.id, "out", fn.id, "in", true);
      rawWireLink(fn.id, "out", nh.id, "hidden", true);
      state.selectedIds = new Set(newNodes.map((n) => n.id));
      state.selectedNodeId = nh.id;
      $("modal-builder").classList.add("hidden");
      refreshLight().then(() => { layoutClean(); centerOnNode(nh.id); });
      toast(T("已生成潜变量扩散去噪链（可在「检查·显存」或「PyTorch验证」里点采样循环实测）"), "success");
      return;
    }

    const newBlocks = [];
    for (let i = 0; i < count; i++) {
      const type = arch === "matrix" ? "matrix_block" : arch === "nnt" ? "nnt_block" : "transformer_block";
      let params = {};
      const origin = originStart !== null ? originStart + i : null;
      if (type === "matrix_block") {
        params = { mode: $("bd-mmode").value, out_dim: D, inner_dim: innerD, expand_ratio: innerD / D, residual: true, pre_norm: npos === "pre", act: "silu", dropout: 0, fusion_mode: "sum" };
      } else if (type === "nnt_block") {
        params = { hidden_size: D, grid_rows: 4, grid_cols: 4, passes: Math.max(6, Number($("bd-loops").value) || 6),
          num_heads: heads, head_dim: null, cell_inter_dim: null, share_weights: true, channel_mode: "subspace", rank: 1, origin_layer_id: origin };
      } else {
        params = {
          ffn_type: arch === "attention" ? "none" : ffn,
          mask_mode: maskMode, block_style: bstyle, norm_pos: npos,
          hidden_size: D, num_attention_heads: heads, num_key_value_heads: kvh,
          head_dim: Math.max(8, Math.floor(D / heads)), ctx_heads: Math.min(8, heads),
          num_experts: E, num_experts_per_tok: K, moe_intermediate_size: innerD, n_shared_experts: 0,
          intermediate_size: innerD, fusion_mode: "sum", origin_layer_id: origin,
          use_qk_norm: true, swiglu_clamp: state.graph.globals?.swiglu_clamp !== false,
        };
      }
      const n = createNodeDataClient(type, uid("b"), 620, 200 + i * 10, params, `${arch === "matrix" ? T("矩阵块") : arch === "loop" ? T("循环块") : arch === "nnt" ? T("NNT 网格块") : T("层")} #${i + 1} (D=${D})`);
      if (type === "transformer_block" && arch === "loop") {
        // 循环块内部封装一个同样配置的 Transformer 层
        n.type = "loop_block";
        n.params = {
          loop_count: Math.max(1, Number($("bd-loops").value) || 4),
          share_weights: $("bd-share").checked, add_step_embed: true,
          inner_graph: {
            name: T("内部循环体"), globals: Object.assign({}, state.graph.globals, { hidden_size: D }),
            nodes: [
              { id: "__in", type: "loop_in", name: T("循环输入"), x: 480, y: 0, params: { dim: D } },
              { id: "__blk", type: "transformer_block", name: T("循环内层"), x: 480, y: 150, params: { ...JSON.parse(JSON.stringify(params)), origin_layer_id: origin } },
              { id: "__out", type: "loop_out", name: T("循环输出"), x: 480, y: 320, params: {} },
            ],
            edges: [
              { id: uid("ie"), source: "__in", sourcePort: "out", target: "__blk", targetPort: "hidden" },
              { id: uid("ie"), source: "__blk", sourcePort: "out", target: "__out", targetPort: "hidden" },
            ],
          },
        };
      }
      state.graph.nodes.push(n);
      newBlocks.push(n);
    }
    if (placeMode === "chain") insertNodesIntoMainChain(newBlocks);
    state.selectedIds = new Set(newBlocks.map((n) => n.id));
    state.selectedNodeId = newBlocks[0].id;
    $("modal-builder").classList.add("hidden");
    refreshLight().then(() => { layoutClean(); fitReadable(); });
    toast(T`已生成 ${newBlocks.length} 个中层块 (D=${D})${placeMode === "chain" ? T(" 并接入主干") : ""}`, "success");
  }

  function createNodeDataClient(type, id, x, y, params, name) {
    const spec = getSpec(type);
    const full = {};
    for (const f of (spec.params || [])) full[f.key] = f.default;
    Object.assign(full, params || {});
    return { id, type, name: name || spec.label, x, y, params: full };
  }

  function instantiateTemplate(tplId) {
    const tp = loadTemplates().find((x) => x.id === tplId);
    if (!tp) return;
    snapshot();
    // 复用 duplicateAndChain 的思路：映射内部节点为全新 ID 插入并可选串接主干
    const idMap = {};
    const newNodes = [];
    for (const nd of tp.nodes) {
      const nid = uid("ti");
      idMap[nd.id] = nid;
      const cp = createNodeDataClient(nd.type, nid, 500 + nd.dx, 200 + nd.dy, JSON.parse(JSON.stringify(nd.params || {})), nd.name);
      if (cp.type === "transformer_block") cp.params.origin_layer_id = null;
      state.graph.nodes.push(cp);
      newNodes.push(cp);
    }
    for (const ed of tp.edges) {
      if (idMap[ed.source] && idMap[ed.target]) {
        state.graph.edges.push({ id: uniqueEdgeId(), source: idMap[ed.source], sourcePort: ed.sourcePort, target: idMap[ed.target], targetPort: ed.targetPort });
      }
    }
    // 模板内部若已是一串有序节点则按拓扑序接入主干
    const orderIdx = {};
    newNodes.forEach((n, i) => { orderIdx[n.id] = i; });
    // 找模板内部入度为 0 的入口与链尾
    const inCnt = {};
    newNodes.forEach((n) => { inCnt[n.id] = 0; });
    state.graph.edges.forEach((e) => { if (inCnt[e.target] !== undefined) inCnt[e.target]++; });
    // 只串接“有外部无入度”的单链顶层节点：直接把最后一个新增块插入主干末端前先简单处理成链尾
    const tailCandidates = newNodes.filter((n) => !state.graph.edges.some((e) => e.source === n.id && newNodes.some((x) => x.id === e.target)));
    state.selectedIds = new Set(newNodes.map((n) => n.id));
    state.selectedNodeId = newNodes[0].id;
    refreshLight().then(() => {
      layoutClean();
      toast(T`已实例化块模板「${tp.name}」(${newNodes.length} 个节点)，可框选后点「串联」或手动连线`, "success");
    });
  }

  function packSelectionAsLoop() {
    const list = selectedNodesSorted();
    if (list.length < 1) { toast(T("请先框选要放进循环体的节点"), "error"); return; }
    const S = new Set(list.map((n) => n.id));
    snapshot();
    const minX = Math.min(...list.map((n) => n.x)), minY = Math.min(...list.map((n) => n.y));
    const maxX = Math.max(...list.map((n) => n.x)), maxY = Math.max(...list.map((n) => n.y + (n._h || 150)));

    // 深拷贝内部节点（重命名防与外部冲突用原 id 也可，内部独立命名空间，但加前缀更稳）
    const innerNodes = [];
    const iMap = {};
    for (const n of list) {
      const iid = "in_" + n.id;
      iMap[n.id] = iid;
      innerNodes.push({ id: iid, type: n.type, name: n.name, x: 420 + (n.x - minX), y: 120 + (n.y - minY), params: JSON.parse(JSON.stringify(n.params || {})) });
    }
    const innerEdges = state.graph.edges.filter((e) => S.has(e.source) && S.has(e.target)).map((e) => ({
      id: uid("ie"), source: iMap[e.source], sourcePort: e.sourcePort, target: iMap[e.target], targetPort: e.targetPort,
    }));

    const loopInNode = { id: "__loop_in", type: "loop_in", name: T("循环输入接口"), x: 420, y: 0, params: { dim: null } };
    const loopOutNode = { id: "__loop_out", type: "loop_out", name: T("循环输出接口"), x: 420, y: 260 + (maxY - minY), params: {} };
    innerNodes.unshift(loopInNode);
    innerNodes.push(loopOutNode);

    // 外部入线映射：进入循环块 hidden 的外部源 -> 在循环体内部从 __loop_in 扇出到这些入口
    const extIn = state.graph.edges.filter((e) => S.has(e.target) && !S.has(e.source));
    const entryPairs = [];
    for (const e of extIn) {
      const key = iMap[e.target] + "|" + e.targetPort;
      if (!entryPairs.some((p) => p.key === key)) entryPairs.push({ key, tid: iMap[e.target], tp: e.targetPort });
    }
    if (!entryPairs.length) {
      const first = innerNodes[1];
      const mp = mainInputPort(first);
      if (mp) entryPairs.push({ key: first.id + mp, tid: first.id, tp: mp });
    }
    for (const ep of entryPairs) {
      innerEdges.push({ id: uid("ie"), source: "__loop_in", sourcePort: "out", target: ep.tid, targetPort: ep.tp });
    }

    // 外部出线来源节点 -> 全部通过 __loop_out 传出，再在循环块外分发
    const extOut = state.graph.edges.filter((e) => S.has(e.source) && !S.has(e.target) && getNode(e.target)?.type !== "motion_bridge");
    // 选最后一个主输出作为循环输出
    const exitN = [...list].reverse().find((n) => mainOutputPort(n)) || list[list.length - 1];
    innerEdges.push({ id: uid("ie"), source: iMap[exitN.id], sourcePort: mainOutputPort(exitN) || "out", target: "__loop_out", targetPort: "hidden" });

    const outerInEdges = extIn.map((e) => ({ ...e }));
    const outerOutEdges = state.graph.edges.filter((e) => S.has(e.source) && !S.has(e.target)).map((e) => ({ ...e }));

    // 移除 S 及其相连边
    state.graph.nodes = state.graph.nodes.filter((n) => !S.has(n.id));
    state.graph.edges = state.graph.edges.filter((e) => !S.has(e.source) && !S.has(e.target));

    const lbId = uid("loop");
    const dGuess = state.analysis?.nodes?.[exitN.id]?.outputs?.out?.dim || Number(state.graph.globals?.hidden_size || 512);
    loopInNode.params.dim = dGuess;
    const lbNode = {
      id: lbId, type: "loop_block", name: T`循环块 (内部 ${list.length} 节点 × T 次)`,
      x: Math.round((minX + maxX) / 2), y: Math.round(minY), params: {
        loop_count: 4, share_weights: true, add_step_embed: true,
        inner_graph: { name: T("循环体子图"), globals: JSON.parse(JSON.stringify(state.graph.globals)), nodes: innerNodes, edges: innerEdges },
      },
    };
    state.graph.nodes.push(lbNode);

    // 外部入线汇聚到 lb.hidden（取所有外部入口对应的第一条外部入线）
    if (outerInEdges.length) {
      const e0 = outerInEdges[0];
      rawWireLink(e0.source, e0.sourcePort, lbId, "hidden", true);
    }
    // 外部出线全部从 lb.out 分发到原目标
    const seenT = new Set();
    for (const eo of outerOutEdges) {
      const k = eo.target + "|" + eo.targetPort;
      if (seenT.has(k)) continue;
      seenT.add(k);
      rawWireLink(lbId, "out", eo.target, eo.targetPort, !MULTI_PORTS.has(getNode(eo.target)?.type + ":" + eo.targetPort));
    }
    state.selectedIds = new Set([lbId]);
    state.selectedNodeId = lbId;
    refreshLight().then(() => {
      layoutClean();
      toast(T`已把 ${list.length} 个节点打包成循环块（默认 T=4 共享权重，可在右侧改次数或解包编辑）`, "success");
    });
  }

  function unpackLoopBlock(nid) {
    const lb = getNode(nid);
    if (!lb || lb.type !== "loop_block" || !lb.params?.inner_graph) return;
    snapshot();
    const ig = lb.params.inner_graph;
    const inNode = (ig.nodes || []).find((n) => n.type === "loop_in");
    const outNode = (ig.nodes || []).find((n) => n.type === "loop_out");
    const bodyNodes = (ig.nodes || []).filter((n) => n.type !== "loop_in" && n.type !== "loop_out");
    const existingIds = new Set(state.graph.nodes.filter((n) => n.id !== nid).map((n) => n.id));
    const idMap = {};
    for (const bn of bodyNodes) {
      let nid2 = "u_" + bn.id;
      while (existingIds.has(nid2)) nid2 = uid("u");
      existingIds.add(nid2);
      idMap[bn.id] = nid2;
    }
    const newOuterNodes = bodyNodes.map((bn) => {
      const cp = JSON.parse(JSON.stringify(bn));
      cp.id = idMap[bn.id];
      cp.x = lb.x + (bn.x - 420);
      cp.y = lb.y + (bn.y - 120);
      return cp;
    });
    // 内部 loop_in 直连的下层入口（解包后接外层 hidden 入边）
    const inTargets = [];
    if (inNode) {
      for (const e of (ig.edges || [])) {
        if (e.source === inNode.id && idMap[e.target]) inTargets.push({ nid: idMap[e.target], tp: e.targetPort });
      }
    }
    // 内部 loop_out 上游来源（接外层 out 出边）
    let outSrc = null;
    if (outNode) {
      const up = (ig.edges || []).find((e) => e.target === outNode.id);
      if (up && idMap[up.source]) outSrc = { nid: idMap[up.source], port: up.sourcePort };
    }

    const extIn = state.graph.edges.filter((e) => e.target === nid).map((e) => ({ ...e }));
    const extOut = state.graph.edges.filter((e) => e.source === nid).map((e) => ({ ...e }));
    state.graph.nodes = state.graph.nodes.filter((n) => n.id !== nid);
    state.graph.edges = state.graph.edges.filter((e) => e.source !== nid && e.target !== nid);
    for (const n of newOuterNodes) state.graph.nodes.push(n);
    for (const e of (ig.edges || [])) {
      if (idMap[e.source] && idMap[e.target]) {
        state.graph.edges.push({ id: uniqueEdgeId(), source: idMap[e.source], sourcePort: e.sourcePort, target: idMap[e.target], targetPort: e.targetPort });
      }
    }
    const eList = inTargets.length ? inTargets : (newOuterNodes[0] && mainInputPort(newOuterNodes[0]) ? [{ nid: newOuterNodes[0].id, tp: mainInputPort(newOuterNodes[0]) }] : []);
    for (const ei of extIn) {
      for (const tg of eList) rawWireLink(ei.source, ei.sourcePort, tg.nid, tg.tp, !MULTI_PORTS.has(getNode(tg.nid)?.type + ":" + tg.tp));
    }
    if (outSrc) {
      for (const eo of extOut) rawWireLink(outSrc.nid, outSrc.port, eo.target, eo.targetPort, false);
    }
    state.selectedIds = new Set(newOuterNodes.map((n) => n.id));
    state.selectedNodeId = newOuterNodes[0]?.id || null;
    refreshLight().then(() => {
      layoutClean();
      toast(T`已解包循环块：内部 ${newOuterNodes.length} 个节点已铺回画布，改完可重新框选「打包循环体」`, "success");
    });
  }

  // ==================== 事件绑定 ====================
  function bindEvents() {
    // 顶栏
    $("btn-load-preset").onclick = () => loadPresetById($("preset-select").value);
    if ($("btn-lang-toggle")) $("btn-lang-toggle").onclick = () => applyLanguage(state.lang === "en" ? "zh" : "en");
    $("btn-undo").onclick = undo;
    $("btn-help").onclick = () => $("modal-help").classList.remove("hidden");
    $("btn-import-pth").onclick = () => {
      $("import-path").value = state.mig.source || state.knownPaths.v5_sft || "";
      $("modal-import").classList.remove("hidden");
    };
    $("btn-toggle-left").onclick = () => {
      $("main-layout").classList.toggle("hide-left");
      applyTransform();
    };
    $("btn-toggle-right").onclick = () => {
      $("main-layout").classList.toggle("hide-right");
      applyTransform();
    };
    $("btn-toggle-stack").onclick = () => {
      state.stackOpen = !state.stackOpen;
      $("stack-panel").classList.toggle("hidden", !state.stackOpen);
    };
    $("btn-auto-layout").onclick = () => {
      snapshot();
      layoutClean();
      fitReadable();
      toast(T("已按实测卡片高度整理无重叠布局"));
    };
    $("btn-verify-top").onclick = runVerify;
    $("btn-ckpt-top").onclick = openCkptModal;
    $("btn-new-from-scratch").onclick = () => $("modal-new").classList.remove("hidden");
    document.querySelectorAll("[data-new-mode]").forEach((b) => {
      b.onclick = async () => {
        const mode = b.dataset.newMode;
        $("modal-new").classList.add("hidden");
        if (mode === "blank") {
          const g = { name: T("从零新建的空白模型"), globals: Object.assign({}, state.defaultGlobals), nodes: [], edges: [] };
          await loadNewGraph(g, T("完全空白画布"));
        } else if (mode === "minimal_lm") {
          await loadNewGraph(createMinimalLMGraph(), T("最小可运行语言骨架"));
        } else {
          await loadNewGraph(createAtomBlockGraph(), T("纯原子积木自定义块骨架"));
        }
      };
    });
    $("btn-import-json-design").onclick = () => $("json-file-input").click();
    $("json-file-input").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) importJsonFile(f);
      e.target.value = "";
    });
    $("btn-snapshots").onclick = () => { renderSnapList(); $("modal-snap").classList.remove("hidden"); };
    $("btn-save-snap").onclick = () => {
      loadSnapshots();
      const name = ($("snap-name").value || "").trim() || (state.graph.name || T("设计")) + " " + new Date().toLocaleTimeString();
      state.snapshots.unshift({
        id: uid("snap"), name, ts: new Date().toLocaleString(),
        nodeCount: state.graph.nodes.length,
        paramsText: fmtParams(state.analysis?.stats?.total_params || 0),
        json: JSON.stringify(state.graph),
      });
      persistSnapshots();
      renderSnapList();
      $("snap-name").value = "";
      toast(T("已保存设计快照：") + name, "success");
    };
    $("snap-list").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-snap-act]");
      if (!btn) return;
      loadSnapshots();
      const idx = state.snapshots.findIndex((s) => s.id === btn.dataset.sid);
      if (idx < 0) return;
      const s = state.snapshots[idx];
      if (btn.dataset.snapAct === "load") {
        $("modal-snap").classList.add("hidden");
        loadNewGraph(JSON.parse(s.json), s.name);
      } else if (btn.dataset.snapAct === "dl") {
        downloadText(`${s.name.slice(0, 30)}.graph.json`, s.json, "application/json");
      } else if (btn.dataset.snapAct === "del") {
        state.snapshots.splice(idx, 1);
        persistSnapshots();
        renderSnapList();
      }
    });
    $("empty-canvas-hint").addEventListener("click", (e) => {
      const b = e.target.closest("[data-qa-type]");
      if (!b) return;
      const w = screenToWorld(viewport.getBoundingClientRect().left + viewport.clientWidth / 2, viewport.getBoundingClientRect().top + viewport.clientHeight / 2);
      addNodeOfType(b.dataset.qaType, w.x - NODE_W / 2, w.y - 50);
    });
    $("btn-sel-chain").onclick = wireSelectedInSequence;
    $("btn-sel-width").onclick = () => {
      const val = Number($("batch-width").value);
      if (!val || val < 1) { toast(T("请先输入目标宽度数值"), "error"); return; }
      applyBatchWidth(val);
    };
    $("btn-sel-tpl").onclick = saveSelectionAsTemplate;
    $("btn-sel-loop").onclick = packSelectionAsLoop;
    $("btn-block-builder").onclick = () => {
      $("bd-hidden").value = state.graph.globals?.hidden_size || 512;
      $("bd-inner").value = Math.round((state.graph.globals?.hidden_size || 512) * 2);
      $("modal-builder").classList.add("hidden"); // 先确保重置后切换
      $("modal-builder").classList.remove("hidden");
    };
    $("bd-arch").onchange = (e) => { $("bd-loop-row").style.display = e.target.value === "loop" ? "block" : "none"; };
    $("btn-bd-run").onclick = runBlockBuilder;
    $("btn-sel-dup").onclick = () => duplicateAndChainSelected(Number($("rep-total").value));
    $("btn-sel-del").onclick = deleteSelectedNodes;
    $("btn-sel-clear").onclick = () => { state.selectedIds.clear(); syncSelectionVisuals(); };
    const btnAllMoe = $("btn-toggle-all-moe");
    if (btnAllMoe) btnAllMoe.onclick = toggleAllMoe;
    $("ckpt-quick-sft").onclick = () => { $("ckpt-source").value = state.knownPaths.v5_sft || ""; state.ckpt.source = $("ckpt-source").value; };
    $("ckpt-quick-pre").onclick = () => { $("ckpt-source").value = state.knownPaths.v5_pre || ""; state.ckpt.source = $("ckpt-source").value; };
    $("btn-ckpt-rename").onclick = () => { $("ckpt-out").value = defaultCkptOutPath(); };
    const fmtBtn = $("btn-ckpt-toggle-fmt");
    if (fmtBtn) fmtBtn.onclick = () => {
      const el = $("ckpt-out");
      el.value = el.value.toLowerCase().endsWith(".safetensors") ? el.value.replace(/\.safetensors$/i, ".pth") : el.value.replace(/\.pth$/i, "") + ".safetensors";
    };
    $("btn-ckpt-run").onclick = runCkptExport;
    document.querySelectorAll('input[name="ckpt-srcmode"]').forEach((r) => {
      r.onchange = () => {
        state.ckpt.srcMode = document.querySelector('input[name="ckpt-srcmode"]:checked').value;
        $("ckpt-inherit-fields").classList.toggle("hidden", state.ckpt.srcMode === "fresh");
      };
    });
    $("ckpt-result").addEventListener("click", (e) => {
      const cp = e.target.closest("[data-copy-text]");
      if (cp) {
        const txt = cp.dataset.copyText;
        if (navigator.clipboard?.writeText) navigator.clipboard.writeText(txt).then(() => toast(T("已复制到剪贴板"), "success")).catch(() => toast(txt));
        else toast(txt);
      }
    });
    $("btn-export-top").onclick = () => { switchRightTab("export"); renderExportTabStatic(); };
    $("vram-pill").onclick = () => switchRightTab("check");

    document.querySelectorAll("[data-close-modal]").forEach((b) => {
      b.onclick = () => $(b.dataset.closeModal).classList.add("hidden");
    });
    document.querySelectorAll(".modal-mask").forEach((m) => {
      m.addEventListener("pointerdown", (e) => { if (e.target === m) m.classList.add("hidden"); });
    });

    // 右侧 Tab 切换
    document.querySelectorAll(".rtab").forEach((b) => {
      b.onclick = () => switchRightTab(b.dataset.rtab);
    });

    // 全局表单事件（委托）
    $("global-form").addEventListener("change", (e) => {
      const el = e.target;
      const k = el.dataset.gkey, ck = el.dataset.gcheck;
      if (k) {
        snapshot();
        const v = el.type === "number" ? Number(el.value) : el.value;
        state.graph.globals[k] = v;
        refreshLight();
      } else if (ck) {
        state.graph.globals[ck] = el.checked;
        runAnalyze().then(() => { renderVramPill(); renderCheckTab(); });
      }
    });
    $("btn-sync-globals").onclick = () => {
      snapshot();
      const g = state.graph.globals;
      for (const n of state.graph.nodes) {
        if (n.type !== "transformer_block") continue;
        n.params.hidden_size = g.hidden_size;
        n.params.num_attention_heads = g.num_attention_heads;
        n.params.num_key_value_heads = g.num_key_value_heads;
        n.params.head_dim = g.head_dim;
        if (n.params.ffn_type === "dense") n.params.intermediate_size = g.intermediate_size;
        else {
          n.params.num_experts = g.num_experts;
          n.params.num_experts_per_tok = g.num_experts_per_tok;
          n.params.moe_intermediate_size = g.moe_intermediate_size;
          n.params.n_shared_experts = g.n_shared_experts;
          n.params.shared_expert_intermediate_size = g.shared_expert_intermediate_size;
        }
      }
      refreshLight();
      toast(T("已将全局维度与专家配置同步写入所有主干层"));
    };

    // 组件库：点击添加 & HTML5 拖入画布
    $("palette").addEventListener("click", (e) => {
      const tpItem = e.target.closest("[data-tpl-inst]");
      if (tpItem) { instantiateTemplate(tpItem.dataset.tplInst); return; }
      const item = e.target.closest("[data-palette-type]");
      if (!item) return;
      const w = screenToWorld(viewport.getBoundingClientRect().left + viewport.clientWidth / 2, viewport.getBoundingClientRect().top + viewport.clientHeight / 2);
      addNodeOfType(item.dataset.paletteType, w.x - NODE_W / 2 + (Math.random() * 40 - 20), w.y - 50 + (Math.random() * 40 - 20));
    });
    $("palette").addEventListener("dragstart", (e) => {
      const item = e.target.closest("[data-palette-type]");
      if (!item) return;
      e.dataTransfer.setData("text/plain", item.dataset.paletteType);
      e.dataTransfer.effectAllowed = "copy";
    });
    viewport.addEventListener("dragover", (e) => {
      if (e.dataTransfer.types.includes("text/plain") && !e.target.closest(".stack-panel")) {
        e.preventDefault();
        e.dataTransfer.dropEffect = "copy";
      }
    });
    viewport.addEventListener("drop", (e) => {
      if (e.target.closest(".stack-panel")) return;
      const files = e.dataTransfer.files;
      if (files && files.length && files[0].name.toLowerCase().endsWith(".json")) {
        e.preventDefault();
        importJsonFile(files[0]);
        return;
      }
      const type = e.dataTransfer.getData("text/plain");
      if (type && state.specs[type]) {
        e.preventDefault();
        const w = screenToWorld(e.clientX, e.clientY);
        addNodeOfType(type, w.x - NODE_W / 2, w.y - 30);
      }
    });

    // 画布工具条
    $("btn-zoom-in").onclick = () => zoomAtCenter(1.18);
    $("btn-zoom-out").onclick = () => zoomAtCenter(1 / 1.18);
    $("btn-zoom-reset").onclick = () => { state.zoom = 1; fitReadable(); };
    $("btn-fit").onclick = fitView;
    $("chk-edge-labels").onchange = (e) => { state.showEdgeLabels = e.target.checked; renderEdges(); };

    // 层栈面板
    $("btn-close-stack").onclick = () => { state.stackOpen = false; $("stack-panel").classList.add("hidden"); };
    $("btn-wire-chain").onclick = wireSequentialChain;
    $("btn-relayout-stack").onclick = () => {
      snapshot();
      const ids = state.analysis.block_order.slice();
      reorderBlocksTo(ids, true);
      refreshLight().then(() => layoutClean());
      toast(T("已按当前执行顺序对齐主干竖列"));
    };
    let stackDragId = null;
    $("stack-list").addEventListener("dragstart", (e) => {
      const row = e.target.closest("[data-stack-id]");
      if (!row) return;
      stackDragId = row.dataset.stackId;
      row.classList.add("dragging");
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/x-stack-id", stackDragId);
    });
    $("stack-list").addEventListener("dragend", (e) => {
      document.querySelectorAll(".stack-row").forEach((r) => r.classList.remove("dragging", "drag-over"));
    });
    $("stack-list").addEventListener("dragover", (e) => {
      const row = e.target.closest("[data-stack-id]");
      if (!row || !stackDragId) return;
      e.preventDefault();
      document.querySelectorAll(".stack-row").forEach((r) => { if (r !== row) r.classList.remove("drag-over"); });
      row.classList.add("drag-over");
    });
    $("stack-list").addEventListener("drop", (e) => {
      const row = e.target.closest("[data-stack-id]");
      if (!row || !stackDragId) return;
      e.preventDefault();
      e.stopPropagation();
      const targetId = row.dataset.stackId;
      if (targetId !== stackDragId) {
        snapshot();
        const order = state.analysis.block_order.slice();
        const fromIdx = order.indexOf(stackDragId);
        const toIdx = order.indexOf(targetId);
        if (fromIdx >= 0 && toIdx >= 0) {
          order.splice(fromIdx, 1);
          order.splice(toIdx, 0, stackDragId);
          reorderBlocksTo(order, true);
          refreshLight().then(() => layoutClean());
          toast(T`已把该层从 #${fromIdx + 1} 拖动到 #${toIdx + 1} 执行位置`, "success");
        }
      }
      stackDragId = null;
      document.querySelectorAll(".stack-row").forEach((r) => r.classList.remove("dragging", "drag-over"));
    });
    $("stack-list").addEventListener("click", (e) => {
      const sel = e.target.closest("[data-select-node]");
      if (sel) {
        state.selectedNodeId = sel.dataset.selectNode;
        state.selectedEdgeId = null;
        renderNodes(); renderEdges();
        renderInspectorProps();
        switchRightTab("props");
      }
    });
    $("stack-list").addEventListener("change", (e) => {
      const nid = e.target.dataset.stackFfn;
      if (!nid) return;
      snapshot();
      const n = getNode(nid);
      if (n) { n.params.ffn_type = e.target.value; refreshLight(); }
    });

    // 右侧面板委托事件（属性 tab）
    $("rtab-props").addEventListener("click", (e) => {
      const mBtn = e.target.closest("[data-moe-act]");
      if (mBtn) { runMoeDemo(mBtn.dataset.nid, mBtn.dataset.moeAct); return; }
      const mtBtn = e.target.closest("[data-moe-toggle-insp]");
      if (mtBtn) { toggleMoeNode(mtBtn.dataset.moeToggleInsp); renderInspectorProps(); return; }
      const btn = e.target.closest("[data-act]");
      if (btn) {
        const act = btn.dataset.act;
        if (act === "delete-selected-edge" && state.selectedEdgeId) {
          snapshot();
          state.graph.edges = state.graph.edges.filter((x) => x.id !== state.selectedEdgeId);
          state.selectedEdgeId = null;
          refreshLight();
        } else if (act === "clone-node" && state.selectedNodeId) cloneNode(state.selectedNodeId);
        else if (act === "delete-node" && state.selectedNodeId) deleteNode(state.selectedNodeId);
        else if (act === "center-node" && state.selectedNodeId) centerOnNode(state.selectedNodeId);
        else if (act === "unpack-loop" && state.selectedNodeId) unpackLoopBlock(state.selectedNodeId);
        else if (act === "open-help") $("modal-help").classList.remove("hidden");
      }
      const delEdge = e.target.closest("[data-del-edge]");
      if (delEdge) {
        snapshot();
        const eid = delEdge.dataset.delEdge;
        state.graph.edges = state.graph.edges.filter((x) => x.id !== eid);
        refreshLight();
      }
    });
    $("rtab-props").addEventListener("input", (e) => {
      if (e.target.id === "moe-ckpt-path") { state.moeCkptPath = e.target.value; return; }
      if (e.target.id === "moe-tokens-input") { state.moeTokensStr = e.target.value; return; }
      if (e.target.id === "inspector-name-input" && state.selectedNodeId) {
        getNode(state.selectedNodeId).name = e.target.value;
        const card = state.nodeEls.get(state.selectedNodeId);
        const ti = card?.querySelector(".node-title");
        if (ti) ti.value = e.target.value;
        saveLocal();
        clearTimeout(renderInspectorProps._stackT);
        renderInspectorProps._stackT = setTimeout(renderStackList, 300);
      }
    });
    $("rtab-props").addEventListener("focusin", (e) => {
      if (e.target.dataset.pkey) snapshot();
    });
    let pInputTimer = null;
    const commitParamInput = (e) => {
      if (!state.selectedNodeId) return;
      const key = e.target.dataset.pkey;
      if (!key) return;
      const n = getNode(state.selectedNodeId);
      const specField = (getSpec(n.type).params || []).find((f) => f.key === key);
      if (!specField) return;
      let val;
      if (specField.type === "boolean") val = e.target.checked;
      else if (specField.type === "number") {
        if (e.target.value === "") val = specField.nullable ? null : 0;
        else val = Number(e.target.value);
      } else val = e.target.value;
      n.params[key] = val;
      refreshLight();
    };
    $("rtab-props").addEventListener("change", (e) => { if (e.target.dataset.pkey) commitParamInput(e); });
    $("rtab-props").addEventListener("input", (e) => {
      if (e.target.dataset.pkey && e.target.type === "number") {
        clearTimeout(pInputTimer);
        pInputTimer = setTimeout(() => commitParamInput(e), 380);
      }
    });

    // 检查 tab 内估算输入
    $("rtab-check").addEventListener("change", (e) => {
      const gk = e.target.dataset.checkG;
      if (gk) {
        state.graph.globals[gk] = Number(e.target.value);
        runAnalyze().then(() => { renderVramPill(); renderCheckTab(); renderGlobalForm(); });
      }
    });
    $("rtab-check").addEventListener("click", (e) => {
      const fn = e.target.closest("[data-focus-node]");
      if (fn && fn.dataset.focusNode) {
        const nid = fn.dataset.focusNode;
        state.selectedNodeId = nid;
        state.selectedEdgeId = null;
        switchRightTab("props");
        renderNodes(); renderEdges(); renderInspectorProps();
        centerOnNode(nid);
      }
    });

    // Verify tab 事件
    $("rtab-check").addEventListener("click", (e) => {
      if (e.target.id === "btn-run-verify") runVerify();
      if (e.target.id === "btn-run-sampler") {
        fetch("/api/run_sampler", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ graph: state.graph }) })
          .then(r => r.json()).then(r => {
            const b = $("sampler-result-box");
            if (!b) return;
            if (r.error) { b.innerHTML = `<div class="issue-item error" style="margin-top:8px">${esc(r.error)}</div>`; return; }
            const trace = r.mask_count_trace ? T`剩余 mask 数轨迹: ${r.mask_count_trace.join(" → ")}` : T`每步潜变量范数轨迹: ${r.norm_trajectory.join(" → ")}`;
            b.innerHTML = T`<div class="card" style="margin-top:8px;background:rgba(167,139,250,.08)">
              <div class="kv-row"><span class="k">采样器</span><span class="v" style="font-size:10.5px">${esc(r.sampler)}</span></div>
              <div style="font-size:11px;color:#e2e8f0;margin-top:5px">${esc(trace)}</div>
              <div class="hint-text">${esc(r.note || "")}</div>
            </div>`;
          });
      }
      const chip = e.target.closest("[data-ver-ckpt]");
      if (chip) {
        const k = chip.dataset.verCkpt;
        const val = k === "sft" ? (state.knownPaths.v5_sft || "") : k === "pre" ? (state.knownPaths.v5_pre || "") : "";
        $("ver-checkpoint").value = val;
        state.verCheckpoint = val;
      }
    });
    $("rtab-check").addEventListener("input", (e) => {
      if (e.target.id === "ver-checkpoint") state.verCheckpoint = e.target.value;
    });

    // Export / 权重继承 tab 事件
    $("rtab-export").addEventListener("click", (e) => {
      if (e.target.id === "btn-run-gen") { runGenTask(); return; }
      const gf = e.target.closest("[data-gen-fill]");
      if (gf) {
        const k = gf.dataset.genFill;
        const val = k === "v5" ? (state.knownPaths.v5_sft || "") : k === "last" ? (state.lastCkptResult?.output || "") : "";
        $("gen-ckpt").value = val;
        state.genForm.ckpt = val;
        return;
      }
      const srcChip = e.target.closest("[data-mig-src]");
      if (srcChip) {
        const p = srcChip.dataset.migSrc === "v5_pre" ? state.knownPaths.v5_pre : state.knownPaths.v5_sft;
        $("mig-source").value = p || ""; state.mig.source = p || "";
      }
      if (e.target.id === "btn-mig-rename") {
        state.mig.out = defaultMigOutPath();
        $("mig-out").value = state.mig.out;
      }
      if (e.target.id === "btn-run-mig") runMigrate();
      if (e.target.id === "btn-run-export") runExport();
      if (e.target.id === "btn-dl-json") downloadText("model_graph.json", JSON.stringify(state.graph, null, 2), "application/json");
      if (e.target.id === "btn-dl-design") downloadText(`${(state.graph.name || "design").slice(0, 20)}_design.json`, JSON.stringify(state.graph, null, 2), "application/json");
      if (e.target.id === "btn-dl-py") {
        fetch("/api/model_py_preview", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ graph: state.graph }),
        }).then((r) => r.json()).then((r) => {
          if (r.source) { downloadText("model_custom.py", r.source, "text/x-python"); toast(T("已开始下载 model_custom.py"), "success"); }
        });
      }
    });
    $("rtab-export").addEventListener("change", (e) => {
      if (e.target.name === "mig-mode") state.mig.mode = e.target.value;
      if (e.target.id === "mig-overwrite") state.mig.overwrite = e.target.checked;
    });
    $("rtab-export").addEventListener("input", (e) => {
      if (e.target.id === "mig-source") state.mig.source = e.target.value;
      if (e.target.id === "mig-out") state.mig.out = e.target.value;
      if (e.target.id === "exp-dir") state.exp.target_dir = e.target.value;
    });

    // 导入模态框按钮
    $("import-quick-sft").onclick = () => { $("import-path").value = state.knownPaths.v5_sft || ""; };
    $("import-quick-pre").onclick = () => { $("import-path").value = state.knownPaths.v5_pre || ""; };
    $("import-quick-out").onclick = () => {
      const base = (state.knownPaths.export_root || "").replace(/[\\/]+$/, "");
      $("import-path").value = base ? base + "\\checkpoints\\" : "";
      toast(T("请输入导出目录中具体 .pth 或 .safetensors 文件的完整路径"));
    };
    $("btn-parse-cfg").onclick = async () => {
      const txt = $("cfg-json-input").value.trim();
      if (!txt) { toast(T("请先粘贴 config.json 内容"), "error"); return; }
      const r = await fetch("/api/config_to_graph", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config: txt }),
      }).then((x) => x.json());
      if (r.error || !r.graph) { toast(r.error || T("config 解析失败"), "error"); return; }
      snapshot();
      state.graph = r.graph;
      state.selectedNodeId = null; state.selectedEdgeId = null;
      $("modal-import").classList.add("hidden");
      renderGlobalForm();
      await refreshAll(true);
      fitReadable();
      toast(T("已从 config.json 生成图结构（可用 Ctrl+Z 撤销）"), "success");
    };
    $("import-run").onclick = runInspectCheckpoint;
    $("import-result").addEventListener("click", (e) => {
      if (e.target.id === "btn-apply-import-graph" && state.importPreview?.suggested_graph) {
        snapshot();
        state.graph = state.importPreview.suggested_graph;
        state.selectedNodeId = null; state.selectedEdgeId = null;
        $("modal-import").classList.add("hidden");
        renderGlobalForm();
        refreshAll(true).then(() => { layoutClean(); fitReadable(); });
        toast(state.importPreview.restored_full_graph ? T("已完整恢复导出的自定义拓扑设计") : T("已从权重反向重建图结构并载入画布"), "success");
      }
      if (e.target.id === "btn-import-as-source" && state.importPreview?.path) {
        state.mig.source = state.importPreview.path;
        const ms = $("mig-source"); if (ms) ms.value = state.mig.source;
        $("modal-import").classList.add("hidden");
        switchRightTab("export");
        toast(T("已将源权重路径填入权重继承面板"));
      }
    });

    bindCanvasInteractions();
  }

  function zoomAtCenter(factor) {
    const rect = viewport.getBoundingClientRect();
    const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2;
    zoomAtPoint(cx, cy, factor);
  }

  function zoomAtPoint(clientX, clientY, factor) {
    const rect = viewport.getBoundingClientRect();
    const mx = clientX - rect.left, my = clientY - rect.top;
    const nz = Math.max(0.1, Math.min(2.5, state.zoom * factor));
    const k = nz / state.zoom;
    state.pan.x = mx - (mx - state.pan.x) * k;
    state.pan.y = my - (my - state.pan.y) * k;
    state.zoom = nz;
    applyTransform();
  }

  function bindCanvasInteractions() {
    // 缩放滚轮（非 passive 阻止页面滚动）
    viewport.addEventListener("wheel", (e) => {
      if (e.target.closest(".stack-panel")) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.09 : 1 / 1.09;
      zoomAtPoint(e.clientX, e.clientY, factor);
    }, { passive: false });

    let dragMode = null; // 'pan' | 'node' | 'wire' | 'marquee'
    let dragInfo = null;

    viewport.addEventListener("pointerdown", (e) => {
      if (e.target.closest(".stack-panel") || e.target.closest(".canvas-toolbar") || e.target.closest(".zoom-bar") || e.target.closest(".sel-bar") || e.target.closest(".empty-hint")) return;

      if (e.shiftKey && e.button === 0) {
        dragMode = "marquee";
        dragInfo = { sx: e.clientX, sy: e.clientY };
        const vrect = viewport.getBoundingClientRect();
        const mb = $("marquee-box");
        mb.classList.remove("hidden");
        mb.style.left = (e.clientX - vrect.left) + "px";
        mb.style.top = (e.clientY - vrect.top) + "px";
        mb.style.width = "0px"; mb.style.height = "0px";
        e.preventDefault();
        return;
      }

      // 端口拖线
      const handle = e.target.closest(".port-handle");
      if (handle) {
        e.preventDefault(); e.stopPropagation();
        const nid = handle.dataset.portNode, pid = handle.dataset.portId, dir = handle.dataset.portDir;
        dragMode = "wire";
        dragInfo = { fromNode: nid, fromPort: pid, fromDir: dir };
        tempWire.style.display = "";
        return;
      }

      // 节点按钮/标题输入不触发拖拽
      if (e.target.closest("[data-act]") || e.target.closest(".node-title") || e.target.closest("button") || e.target.closest(".moe-panel")) return;

      // 节点拖动
      const card = e.target.closest(".node-card");
      if (card && (e.button === 0)) {
        const nid = card.dataset.nid;
        const n = getNode(nid);
        if (!n) return;
        if (e.ctrlKey || e.metaKey) {
          if (state.selectedIds.has(nid)) state.selectedIds.delete(nid);
          else state.selectedIds.add(nid);
          state.selectedNodeId = nid;
          state.selectedEdgeId = null;
          syncSelectionVisuals();
          renderEdges();
          renderInspectorProps();
          switchRightTab("props");
          e.preventDefault();
          return;
        }
        if (!state.selectedIds.has(nid)) state.selectedIds = new Set([nid]);
        state.selectedNodeId = nid;
        state.selectedEdgeId = null;
        syncSelectionVisuals();
        renderEdges();
        renderInspectorProps();
        switchRightTab("props");
        const allStart = {};
        state.selectedIds.forEach((id) => { const m = getNode(id); if (m) allStart[id] = { ox: m.x, oy: m.y }; });
        if (!allStart[nid]) allStart[nid] = { ox: n.x, oy: n.y };
        dragMode = "node";
        dragInfo = { nid, sx: e.clientX, sy: e.clientY, ox: n.x, oy: n.y, allStart, moved: false };
        e.preventDefault();
        return;
      }

      // 点空白处平移 & 取消选中
      if (e.button === 0 || e.button === 1) {
        dragMode = "pan";
        dragInfo = { sx: e.clientX, sy: e.clientY, px: state.pan.x, py: state.pan.y, moved: false };
        if (e.button === 0) {
          state.selectedNodeId = null;
          state.selectedEdgeId = null;
          state.selectedIds.clear();
          state.nodeEls.forEach((el) => el.classList.remove("selected", "multi-selected"));
          updateSelBar();
          renderEdges();
          renderInspectorProps();
        }
      }
    });

    window.addEventListener("pointermove", (e) => {
      if (!dragMode || !dragInfo) return;
      if (dragMode === "marquee") {
        const vrect = viewport.getBoundingClientRect();
        const mb = $("marquee-box");
        const x0 = Math.min(dragInfo.sx, e.clientX) - vrect.left;
        const y0 = Math.min(dragInfo.sy, e.clientY) - vrect.top;
        mb.style.left = x0 + "px";
        mb.style.top = y0 + "px";
        mb.style.width = Math.abs(e.clientX - dragInfo.sx) + "px";
        mb.style.height = Math.abs(e.clientY - dragInfo.sy) + "px";
        return;
      }
      if (dragMode === "pan") {
        const dx = e.clientX - dragInfo.sx, dy = e.clientY - dragInfo.sy;
        if (Math.abs(dx) + Math.abs(dy) > 3) { dragInfo.moved = true; state.userMovedPan = true; }
        state.pan.x = dragInfo.px + dx;
        state.pan.y = dragInfo.py + dy;
        applyTransform();
      } else if (dragMode === "node") {
        const dx = (e.clientX - dragInfo.sx) / state.zoom;
        const dy = (e.clientY - dragInfo.sy) / state.zoom;
        if (!dragInfo.moved && Math.hypot(dx, dy) > 2) { snapshot(); dragInfo.moved = true; }
        if (!dragInfo.moved) return;
        const ddx = dx - (dragInfo.lastDx || 0), ddy = dy - (dragInfo.lastDy || 0);
        for (const [id, st0] of Object.entries(dragInfo.allStart || { [dragInfo.nid]: { ox: dragInfo.ox, oy: dragInfo.oy } })) {
          const m = getNode(id);
          const card = state.nodeEls.get(id);
          if (!m || !card) continue;
          m.x = st0.ox + dx; m.y = st0.oy + dy;
          card.style.left = m.x + "px"; card.style.top = m.y + "px";
          updateNodePortOffsetPositions(nidSafe(id), ddx, ddy);
        }
        dragInfo.lastDx = dx; dragInfo.lastDy = dy;
        updateAllEdgeGeometry();
      } else if (dragMode === "wire") {
        const w = screenToWorld(e.clientX, e.clientY);
        const anchor = dragInfo.fromDir === "out"
          ? getPortPos(dragInfo.fromNode, dragInfo.fromPort, "out")
          : getPortPos(dragInfo.fromNode, dragInfo.fromPort, "in");
        let p1, p2;
        if (dragInfo.fromDir === "out") {
          p1 = anchor;
          p2 = { x: w.x, y: w.y, nx: -anchor.nx, ny: -anchor.ny };
        } else {
          p2 = anchor;
          p1 = { x: w.x, y: w.y, nx: -anchor.nx, ny: -anchor.ny };
        }
        tempWire.setAttribute("d", bezierGeom(p1, p2).d);
        const under = document.elementFromPoint(e.clientX, e.clientY)?.closest(".port-handle");
        document.querySelectorAll(".port-handle.hover-target").forEach((h) => h.classList.remove("hover-target"));
        if (under) under.classList.add("hover-target");
      }
    });

    function nidSafe(id) { return id; }

    function updateNodePortOffsetPositions(nid, dxStep, dyStep) {
      if (Math.abs(dxStep) < 1e-9 && Math.abs(dyStep) < 1e-9) return;
      const offs = state.portOffsets[nid];
      if (!offs) return;
      for (const k of Object.keys(offs)) {
        offs[k].x += dxStep;
        offs[k].y += dyStep;
      }
    }

    window.addEventListener("pointerup", (e) => {
      if (!dragMode || !dragInfo) return;
      if (dragMode === "marquee") {
        $("marquee-box").classList.add("hidden");
        const w1 = screenToWorld(dragInfo.sx, dragInfo.sy);
        const w2 = screenToWorld(e.clientX, e.clientY);
        const minX = Math.min(w1.x, w2.x), maxX = Math.max(w1.x, w2.x);
        const minY = Math.min(w1.y, w2.y), maxY = Math.max(w1.y, w2.y);
        const hitIds = [];
        for (const n of state.graph.nodes) {
          const w = state.nodeEls.get(n.id)?.offsetWidth || NODE_W;
          const h = state.nodeEls.get(n.id)?.offsetHeight || 120;
          if (n.x < maxX && n.x + w > minX && n.y < maxY && n.y + h > minY) hitIds.push(n.id);
        }
        state.selectedIds = new Set(hitIds);
        state.selectedNodeId = hitIds[0] || null;
        state.selectedEdgeId = null;
        syncSelectionVisuals();
        if (hitIds.length) { renderInspectorProps(); switchRightTab("props"); }
      } else if (dragMode === "wire") {
        tempWire.style.display = "none";
        document.querySelectorAll(".port-handle.hover-target").forEach((h) => h.classList.remove("hover-target"));
        const under = document.elementFromPoint(e.clientX, e.clientY)?.closest(".port-handle");
        if (under) {
          const tN = under.dataset.portNode, tP = under.dataset.portId, tDir = under.dataset.portDir;
          if (dragInfo.fromDir === "out" && tDir === "in") connectPorts(dragInfo.fromNode, dragInfo.fromPort, tN, tP);
          else if (dragInfo.fromDir === "in" && tDir === "out") connectPorts(tN, tP, dragInfo.fromNode, dragInfo.fromPort);
          else toast(T("请从「输出端口」连到「输入端口」"), "error");
        }
      } else if (dragMode === "node" && dragInfo.moved) {
        saveLocal();
        renderStackList();
      }
      dragMode = null;
      dragInfo = null;
    });

    // 连线与节点内按钮点击（SVG hit 与 pill 用 click，节点 action 按钮）
    edgesGroup.addEventListener("click", (e) => {
      const hit = e.target.closest(".edge-hit");
      if (!hit) return;
      e.stopPropagation();
      state.selectedEdgeId = hit.dataset.eid;
      state.selectedNodeId = null;
      renderEdges();
      renderInspectorProps();
      switchRightTab("props");
    });
    edgeLabelsLayer.addEventListener("click", (e) => {
      const pill = e.target.closest(".edge-pill");
      if (!pill) return;
      e.stopPropagation();
      state.selectedEdgeId = pill.dataset.eid;
      state.selectedNodeId = null;
      renderEdges();
      renderInspectorProps();
      switchRightTab("props");
    });
    nodesLayer.addEventListener("click", (e) => {
      const mt = e.target.closest("[data-moe-toggle]");
      if (mt) { toggleMoeNode(mt.dataset.moeToggle); return; }
      const md = e.target.closest("[data-moe-demo]");
      if (md) { runMoeDemo(md.dataset.nid, md.dataset.moeDemo); return; }
      const mdet = e.target.closest("[data-moe-detail]");
      if (mdet) {
        state.selectedNodeId = mdet.dataset.moeDetail;
        state.selectedEdgeId = null;
        state.nodeEls.forEach((el, id) => el.classList.toggle("selected", id === state.selectedNodeId));
        switchRightTab("props");
        renderInspectorProps();
        return;
      }
      const btn = e.target.closest("[data-act]");
      if (btn) {
        const card = btn.closest(".node-card");
        const nid = card?.dataset.nid;
        if (!nid) return;
        if (btn.dataset.act === "up") moveBlockBy(nid, -1);
        else if (btn.dataset.act === "down") moveBlockBy(nid, 1);
        else if (btn.dataset.act === "del") deleteNode(nid);
      }
    });
    nodesLayer.addEventListener("change", (e) => {
      if (e.target.dataset.titleNode) {
        const n = getNode(e.target.dataset.titleNode);
        if (n) { n.name = e.target.value; renderStackList(); saveLocal(); if (state.selectedNodeId === n.id) renderInspectorProps(); }
      }
    });

    // 顶栏下拉菜单：点击菜单项后收起，点击外部收起其他菜单
    document.querySelectorAll(".menu-dd").forEach((dd) => {
      dd.addEventListener("toggle", () => {
        if (dd.open) document.querySelectorAll(".menu-dd").forEach((o) => { if (o !== dd) o.open = false; });
      });
      dd.querySelectorAll(".menu-item").forEach((it) => {
        it.addEventListener("click", () => { dd.open = false; });
      });
    });
    document.addEventListener("pointerdown", (e) => {
      if (!e.target.closest(".menu-dd")) document.querySelectorAll(".menu-dd[open]").forEach((d) => { d.open = false; });
    });

    // 键盘快捷键
    window.addEventListener("keydown", (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      const inInput = tag === "input" || tag === "textarea" || tag === "select" || e.target.isContentEditable;
      if (e.key === "Escape") {
        if (!inInput) {
          state.selectedIds.clear();
          state.selectedNodeId = null; state.selectedEdgeId = null;
          renderNodes(); renderEdges(); renderInspectorProps();
        }
        return;
      }
      if (inInput) return;
      if (e.key === "Delete" || e.key === "Backspace") {
        if (state.selectedIds && state.selectedIds.size > 1) { e.preventDefault(); deleteSelectedNodes(); }
        else if (state.selectedNodeId) { e.preventDefault(); deleteNode(state.selectedNodeId); }
        else if (state.selectedEdgeId) {
          e.preventDefault();
          snapshot();
          state.graph.edges = state.graph.edges.filter((x) => x.id !== state.selectedEdgeId);
          state.selectedEdgeId = null;
          refreshLight();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault(); undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d" && state.selectedNodeId) {
        e.preventDefault(); cloneNode(state.selectedNodeId);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        downloadText("model_graph.json", JSON.stringify(state.graph, null, 2), "application/json");
        toast(T("已导出当前图设计 JSON"), "success");
      }
    });
  }

  window.MatrixStudio = { applyLanguage, state, runVerify, switchRightTab, renderOnboardBar, renderInspectorProps, renderCheckTab, renderEdges, renderNodes, duplicateAndChainSelected, wireSelectedInSequence, createAtomBlockGraph, createMinimalLMGraph, loadNewGraph, layoutClean, fitView, toggleAllMoe, runBlockBuilder, packSelectionAsLoop, unpackLoopBlock, applyBatchWidth, saveSelectionAsTemplate, instantiateTemplate };

  init().catch((e) => {
    console.error(e);
    toast(T("初始化失败: ") + e.message, "error");
  });
})();
