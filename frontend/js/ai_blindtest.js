/** AI Anonymous A/B Blind-Test, Synchronized Diff View & Failure-ROI Case-Pack Workbench. */

import { api } from "./api.js";
import { showToast, store } from "./store.js";

const VIEW_MODES = ["side", "split", "blink", "diff_lr", "diff_l_src", "diff_r_src", "source"];

export function initAiBlindTestModal() {
  const modal = document.getElementById("ai-blindtest-modal");
  const openBtn = document.getElementById("btn-open-ai-blindtest");
  const closeBtn = document.getElementById("btn-close-ai-blindtest");
  if (!modal) return;

  // Sidebar setup elements
  const srcSelect = document.getElementById("bt-source-doc");
  const taskSelect = document.getElementById("bt-task");
  const candASelect = document.getElementById("bt-cand-a");
  const candBSelect = document.getElementById("bt-cand-b");
  const candALabelInput = document.getElementById("bt-cand-a-label");
  const candBLabelInput = document.getElementById("bt-cand-b-label");
  const importRefInput = document.getElementById("bt-import-ref-input");
  const blindToggle = document.getElementById("bt-blind-mode");
  const rigScopeInput = document.getElementById("bt-rig-telescope");
  const rigCamInput = document.getElementById("bt-rig-camera");
  const rigFilterInput = document.getElementById("bt-rig-filter");
  const rigExpInput = document.getElementById("bt-rig-exposure");
  const startBtn = document.getElementById("btn-bt-start");

  // Voting & export elements
  const voteSection = document.getElementById("bt-vote-section");
  const tagGrid = document.getElementById("bt-failure-tags");
  const notesInput = document.getElementById("bt-notes");
  const roiListEl = document.getElementById("bt-roi-list");
  const clearRoisBtn = document.getElementById("btn-bt-clear-rois");
  const revealBox = document.getElementById("bt-reveal-box");
  const consentCheckbox = document.getElementById("bt-export-consent");
  const fullFramesCheckbox = document.getElementById("bt-export-full");
  const exportBtn = document.getElementById("btn-bt-export-case");
  const summaryBox = document.getElementById("bt-summary-box");

  // Stage elements
  const viewModeBtns = modal.querySelectorAll("[data-bt-view]");
  const stretchSelect = document.getElementById("bt-stretch-mode");
  const diffGainWrap = document.getElementById("bt-diff-gain-wrap");
  const diffGainInput = document.getElementById("bt-diff-gain");
  const diffGainVal = document.getElementById("bt-diff-gain-val");
  const splitSliderWrap = document.getElementById("bt-split-wrap");
  const splitSlider = document.getElementById("bt-split-pos");
  const zoomBtns = modal.querySelectorAll("[data-bt-zoom]");
  const roiModeBtn = document.getElementById("btn-bt-roi-mode");
  const blinkToggleBtn = document.getElementById("btn-bt-blink-swap");
  const stageStatus = document.getElementById("bt-stage-status");

  const emptyEl = document.getElementById("bt-stage-empty");
  const sideGrid = document.getElementById("bt-side-grid");
  const singleStage = document.getElementById("bt-single-stage");
  const leftPane = document.getElementById("bt-pane-left");
  const rightPane = document.getElementById("bt-pane-right");
  const leftTitle = document.getElementById("bt-left-title");
  const rightTitle = document.getElementById("bt-right-title");
  const leftImg = document.getElementById("bt-img-left");
  const rightImg = document.getElementById("bt-img-right");
  const leftOverlay = document.getElementById("bt-overlay-left");
  const rightOverlay = document.getElementById("bt-overlay-right");

  const singleImgBase = document.getElementById("bt-single-img-base");
  const singleImgTop = document.getElementById("bt-single-img-top");
  const singleSplitDivider = document.getElementById("bt-split-divider");
  const singleOverlay = document.getElementById("bt-overlay-single");
  const singleLabel = document.getElementById("bt-single-label");

  let catalog = { profiles: [], failure_tags: [], summary: null };
  let session = null;
  let viewMode = "side";
  let stretchMode = "shared_stf";
  let diffGain = 8;
  let splitPct = 50;
  let blinkSide = "left";
  let zoom = 1.0;
  let panX = 0;
  let panY = 0;
  let roiDrawMode = false;
  let rois = []; // [{ x, y, w, h, label }]
  let selectedTags = new Set();

  // Pointer interaction state
  let dragState = null;

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function populateDocAndProfileSelects() {
    const docs = store.documents || [];
    const activeId = store.activeDocId || (docs[0] ? docs[0].id : "");
    const prevSrc = srcSelect.value || activeId;
    const prevA = candASelect.value;
    const prevB = candBSelect.value;

    srcSelect.innerHTML = docs.length
      ? docs.map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)} (${d.width}×${d.height})</option>`).join("")
      : `<option value="">请先在工作区打开线性图像</option>`;
    if (prevSrc && docs.some((d) => d.id === prevSrc)) {
      srcSelect.value = prevSrc;
    } else if (activeId && docs.some((d) => d.id === activeId)) {
      srcSelect.value = activeId;
    }

    const profOpts = (catalog.profiles || [])
      .map((p) => `<option value="profile:${escapeHtml(p.id)}">[运行模型] ${escapeHtml(p.label)}</option>`)
      .join("");
    const docOpts = docs
      .map((d) => `<option value="doc:${escapeHtml(d.id)}">[工作区图] ${escapeHtml(d.name)}</option>`)
      .join("");

    candASelect.innerHTML = `<optgroup label="OpenAstroAI 实时推理">${profOpts}</optgroup><optgroup label="工作区已有图像">${docOpts}</optgroup>`;
    candBSelect.innerHTML = `<optgroup label="工作区已有图像 (含导入 BXT/SXT/NXT)">${docOpts}</optgroup><optgroup label="OpenAstroAI 实时推理">${profOpts}</optgroup>`;

    if (prevA && [...candASelect.options].some((o) => o.value === prevA)) {
      candASelect.value = prevA;
    } else if (catalog.profiles?.length) {
      const pref = catalog.profiles.find((p) => p.id === "openastroai_deconv_rgb") || catalog.profiles[0];
      candASelect.value = `profile:${pref.id}`;
    }

    if (prevB && [...candBSelect.options].some((o) => o.value === prevB)) {
      candBSelect.value = prevB;
    } else {
      const altDoc = docs.find((d) => d.id !== srcSelect.value);
      if (altDoc) {
        candBSelect.value = `doc:${altDoc.id}`;
      } else if (catalog.profiles?.length > 1) {
        const prefB = catalog.profiles.find((p) => p.id === "openastroai_deconv") || catalog.profiles[1];
        candBSelect.value = `profile:${prefB.id}`;
      }
    }
  }

  function renderFailureTags() {
    if (!tagGrid) return;
    tagGrid.innerHTML = (catalog.failure_tags || [])
      .map(
        (t) =>
          `<button type="button" class="bt-tag-pill ${selectedTags.has(t.id) ? "active" : ""}" data-tag="${escapeHtml(t.id)}">${escapeHtml(t.label)}</button>`
      )
      .join("");
    tagGrid.querySelectorAll(".bt-tag-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tid = btn.dataset.tag;
        if (selectedTags.has(tid)) selectedTags.delete(tid);
        else selectedTags.add(tid);
        btn.classList.toggle("active", selectedTags.has(tid));
      });
    });
  }

  function renderSummary(summary) {
    if (!summaryBox || !summary) return;
    const lb = (summary.leaderboard || [])
      .slice(0, 6)
      .map(
        (r) =>
          `<div class="bt-stat-row"><span class="bt-ellipsis">${escapeHtml(r.label)}</span><span class="mono">${r.wins}胜/${r.losses}负/${r.both_bad}双输 (${r.win_rate_pct}%)</span></div>`
      )
      .join("");
    const ready = (summary.retrain_ready_tags || []).length
      ? `<div class="bt-retrain-alert">触发开训红线 (≥${summary.retrain_threshold_rigs} 套独立器材复现)：${summary.retrain_ready_tags.map(escapeHtml).join("、")}</div>`
      : `<div class="muted" style="font-size:11px;">开训红线：同类失败需在 ≥${summary.retrain_threshold_rigs || 3} 套独立器材复现（当前已记录 ${summary.distinct_rigs || 0} 套独立器材，${summary.total_votes || 0} 次盲测）。</div>`;
    summaryBox.innerHTML = `${ready}${lb ? `<div class="bt-lb-list">${lb}</div>` : ""}`;
  }

  function renderRoiList() {
    if (!roiListEl) return;
    if (!rois.length) {
      roiListEl.innerHTML = `<div class="muted" style="font-size:11px;">尚未框选失败区域（点击右侧“框选 ROI”并在图上拖拽）</div>`;
    } else {
      roiListEl.innerHTML = rois
        .map(
          (r, i) =>
            `<div class="bt-roi-chip mono"><span>#${i + 1} [${r.x},${r.y} ${r.w}×${r.h}]</span><button type="button" class="mini-btn" data-rm-roi="${i}">✕</button></div>`
        )
        .join("");
      roiListEl.querySelectorAll("[data-rm-roi]").forEach((btn) => {
        btn.addEventListener("click", () => {
          rois.splice(parseInt(btn.dataset.rmRoi, 10), 1);
          renderRoiList();
          drawAllOverlays();
        });
      });
    }
  }

  function updateTransform() {
    const tf = `translate(${panX}px, ${panY}px) scale(${zoom})`;
    for (const el of [leftImg, rightImg, singleImgBase, singleImgTop]) {
      if (el) el.style.transform = tf;
    }
    drawAllOverlays();
    if (stageStatus && session) {
      stageStatus.textContent = `${session.source_name} (${session.width}×${session.height}) · 缩放 ${Math.round(zoom * 100)}% · ${
        roiDrawMode ? "ROI 框选模式（拖拽画框）" : "拖拽平移 / 滚轮缩放"
      }`;
    }
  }

  function drawOverlayBoxes(canvas, imgEl, draftBox = null) {
    if (!canvas || !imgEl || !session) return;
    const parent = canvas.parentElement;
    if (!parent) return;
    const cw = parent.clientWidth;
    const ch = parent.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);

    const rect = imgEl.getBoundingClientRect();
    const pRect = parent.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) return;

    const sx = rect.width / session.width;
    const sy = rect.height / session.height;
    const ox = rect.left - pRect.left;
    const oy = rect.top - pRect.top;

    const drawBox = (b, color, label) => {
      const bx = ox + b.x * sx;
      const by = oy + b.y * sy;
      const bw = b.w * sx;
      const bh = b.h * sy;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = "rgba(18, 22, 32, 0.78)";
      ctx.fillRect(bx, Math.max(0, by - 16), Math.max(46, label.length * 7 + 8), 16);
      ctx.fillStyle = color;
      ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
      ctx.fillText(label, bx + 4, Math.max(12, by - 4));
    };

    rois.forEach((r, idx) => drawBox(r, "#f87171", `ROI #${idx + 1}`));
    if (draftBox) drawBox(draftBox, "#fbbf24", "NEW ROI");
  }

  function drawAllOverlays(draftBox = null) {
    if (viewMode === "side") {
      drawOverlayBoxes(leftOverlay, leftImg, draftBox);
      drawOverlayBoxes(rightOverlay, rightImg, draftBox);
    } else {
      drawOverlayBoxes(singleOverlay, singleImgBase, draftBox);
    }
  }

  function applySplitClip() {
    if (!singleImgTop || !singleSplitDivider) return;
    if (viewMode === "split") {
      singleImgTop.classList.remove("hidden");
      singleSplitDivider.classList.remove("hidden");
      singleImgTop.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
      singleSplitDivider.style.left = `${splitPct}%`;
    } else {
      singleImgTop.classList.add("hidden");
      singleSplitDivider.classList.add("hidden");
      singleImgTop.style.clipPath = "";
    }
  }

  function refreshImages() {
    if (!session) {
      emptyEl?.classList.remove("hidden");
      sideGrid?.classList.add("hidden");
      singleStage?.classList.add("hidden");
      return;
    }
    emptyEl?.classList.add("hidden");
    const ts = Date.now();
    const q = { stretch: stretchMode, diff_gain: diffGain, t: ts };
    const leftUrl = api.aiBlindTestImageUrl(session.session_id, "left", q);
    const rightUrl = api.aiBlindTestImageUrl(session.session_id, "right", q);

    const lTitle = session.unblinded && session.reveal ? `方案 L · ${session.reveal.left_label}` : "方案 L（匿名）";
    const rTitle = session.unblinded && session.reveal ? `方案 R · ${session.reveal.right_label}` : "方案 R（匿名）";
    if (leftTitle) leftTitle.textContent = lTitle;
    if (rightTitle) rightTitle.textContent = rTitle;

    diffGainWrap?.classList.toggle("hidden", !viewMode.startsWith("diff_"));
    splitSliderWrap?.classList.toggle("hidden", viewMode !== "split");
    blinkToggleBtn?.classList.toggle("hidden", viewMode !== "blink");

    if (viewMode === "side") {
      sideGrid?.classList.remove("hidden");
      singleStage?.classList.add("hidden");
      leftImg.src = leftUrl;
      rightImg.src = rightUrl;
    } else {
      sideGrid?.classList.add("hidden");
      singleStage?.classList.remove("hidden");
      if (viewMode === "split") {
        singleImgBase.src = rightUrl;
        singleImgTop.src = leftUrl;
        singleLabel.textContent = `卷帘对比：左 ${lTitle} (${splitPct}%) | 右 ${rTitle}`;
      } else if (viewMode === "blink") {
        singleImgBase.src = blinkSide === "left" ? leftUrl : rightUrl;
        singleLabel.textContent = `闪烁视图 (Space 切换)：当前显示 ${blinkSide === "left" ? lTitle : rTitle}`;
      } else if (viewMode === "diff_lr") {
        singleImgBase.src = api.aiBlindTestImageUrl(session.session_id, "diff_lr", q);
        singleLabel.textContent = `差分 (L - R) ×${diffGain} · 青色 = L 更亮，琥珀色 = R 更亮`;
      } else if (viewMode === "diff_l_src") {
        singleImgBase.src = api.aiBlindTestImageUrl(session.session_id, "diff_l_src", q);
        singleLabel.textContent = `残差 (${lTitle} - 原图) ×${diffGain}`;
      } else if (viewMode === "diff_r_src") {
        singleImgBase.src = api.aiBlindTestImageUrl(session.session_id, "diff_r_src", q);
        singleLabel.textContent = `残差 (${rTitle} - 原图) ×${diffGain}`;
      } else {
        singleImgBase.src = api.aiBlindTestImageUrl(session.session_id, "source", q);
        singleLabel.textContent = `原图 (${session.source_name})`;
      }
      applySplitClip();
    }
    updateTransform();
  }

  function renderReveal() {
    if (!revealBox) return;
    if (!session || !session.unblinded || !session.reveal) {
      revealBox.classList.add("hidden");
      return;
    }
    const rev = session.reveal;
    const fmtM = (m, meta) => {
      if (!m) return "—";
      const parts = [];
      if (m.median_fwhm_px != null) parts.push(`FWHM ${m.median_fwhm_px}px`);
      if (m.median_ellipticity != null) parts.push(`e=${m.median_ellipticity}`);
      if (m.corner_ellipticity != null) parts.push(`边角e=${m.corner_ellipticity}`);
      if (m.sky_sigma != null) parts.push(`σ=${m.sky_sigma}`);
      if (meta?.elapsed_ms != null) parts.push(`${meta.elapsed_ms}ms`);
      return parts.join(" · ") || "—";
    };
    const vText = session.vote
      ? `已投票：<strong>${escapeHtml(session.vote.winner_side.toUpperCase())}</strong>（对应 ${escapeHtml(session.vote.winner_label)}）`
      : "非盲模式（已揭盲）";
    revealBox.classList.remove("hidden");
    revealBox.innerHTML = `
      <div class="bt-reveal-head">${vText}</div>
      <div class="bt-reveal-row"><span><strong>L：</strong>${escapeHtml(rev.left_label)}</span><span class="mono muted">${fmtM(rev.metrics_left, rev.meta_left)}</span></div>
      <div class="bt-reveal-row"><span><strong>R：</strong>${escapeHtml(rev.right_label)}</span><span class="mono muted">${fmtM(rev.metrics_right, rev.meta_right)}</span></div>
    `;
  }

  function clientToImageCoords(paneEl, imgEl, clientX, clientY) {
    if (!session || !imgEl) return null;
    const rect = imgEl.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) return null;
    const ix = Math.round(((clientX - rect.left) / rect.width) * session.width);
    const iy = Math.round(((clientY - rect.top) / rect.height) * session.height);
    return {
      x: Math.max(0, Math.min(session.width - 1, ix)),
      y: Math.max(0, Math.min(session.height - 1, iy)),
    };
  }

  function bindPaneInteraction(paneEl, imgEl) {
    if (!paneEl) return;
    paneEl.addEventListener("wheel", (e) => {
      if (!session) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      zoom = Math.max(0.5, Math.min(8.0, zoom * factor));
      updateTransform();
    }, { passive: false });

    paneEl.addEventListener("pointerdown", (e) => {
      if (!session || e.button !== 0) return;
      paneEl.setPointerCapture(e.pointerId);
      if (roiDrawMode) {
        const pt = clientToImageCoords(paneEl, imgEl, e.clientX, e.clientY);
        if (pt) dragState = { mode: "roi", paneEl, imgEl, startPt: pt, draft: { x: pt.x, y: pt.y, w: 1, h: 1 } };
      } else {
        dragState = { mode: "pan", startX: e.clientX, startY: e.clientY, origPanX: panX, origPanY: panY };
      }
    });

    paneEl.addEventListener("pointermove", (e) => {
      if (!dragState) return;
      if (dragState.mode === "pan") {
        panX = dragState.origPanX + (e.clientX - dragState.startX);
        panY = dragState.origPanY + (e.clientY - dragState.startY);
        updateTransform();
      } else if (dragState.mode === "roi") {
        const pt = clientToImageCoords(dragState.paneEl, dragState.imgEl, e.clientX, e.clientY);
        if (!pt) return;
        const x = Math.min(dragState.startPt.x, pt.x);
        const y = Math.min(dragState.startPt.y, pt.y);
        const w = Math.max(8, Math.abs(pt.x - dragState.startPt.x));
        const h = Math.max(8, Math.abs(pt.y - dragState.startPt.y));
        dragState.draft = { x, y, w, h };
        drawAllOverlays(dragState.draft);
      }
    });

    const finishDrag = () => {
      if (!dragState) return;
      if (dragState.mode === "roi" && dragState.draft && dragState.draft.w >= 12 && dragState.draft.h >= 12) {
        rois.push({ ...dragState.draft, label: `ROI #${rois.length + 1}` });
        renderRoiList();
      }
      dragState = null;
      drawAllOverlays();
    };
    paneEl.addEventListener("pointerup", finishDrag);
    paneEl.addEventListener("pointercancel", finishDrag);
  }

  bindPaneInteraction(leftPane, leftImg);
  bindPaneInteraction(rightPane, rightImg);
  bindPaneInteraction(singleStage, singleImgBase);

  for (const img of [leftImg, rightImg, singleImgBase]) {
    img?.addEventListener("load", () => drawAllOverlays());
  }

  async function openModal() {
    modal.classList.remove("hidden");
    try {
      catalog = await api.aiBlindTestCatalog();
    } catch (err) {
      showToast(`加载盲测配置失败: ${err.message}`, "error");
    }
    populateDocAndProfileSelects();
    renderFailureTags();
    renderRoiList();
    renderSummary(catalog.summary);
    refreshImages();
  }

  openBtn?.addEventListener("click", () => {
    document.getElementById("more-menu-popover")?.classList.add("hidden");
    openModal();
  });
  closeBtn?.addEventListener("click", () => modal.classList.add("hidden"));
  window.addEventListener("astrolab:modal-close", (e) => {
    if (!e.detail?.id || e.detail.id === "ai-blindtest-modal") {
      modal.classList.add("hidden");
    }
  });

  // External reference import (BXT / SXT / NXT FITS/TIFF/PNG)
  importRefInput?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const customLabel = candBLabelInput?.value?.trim() || "";
      const res = await api.aiBlindTestImportRef(file, customLabel, srcSelect.value || "");
      if (res.warning) showToast(res.warning, "warn");
      else showToast(`已导入外部参考图：${res.label} (${res.width}×${res.height})`);
      // Refresh workspace document list in store so it appears in dropdowns immediately
      const listRes = await api.listDocuments();
      store.documents = listRes.documents || store.documents;
      populateDocAndProfileSelects();
      candBSelect.value = `doc:${res.document.id}`;
      if (!customLabel && candBLabelInput) candBLabelInput.value = res.label;
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  // Start anonymous A/B session
  startBtn?.addEventListener("click", async () => {
    const srcId = srcSelect.value;
    if (!srcId) return showToast("请先在工作区打开一张线性深空图像作为基准原图", "warn");
    const parseChoice = (val) => {
      if (!val) return {};
      if (val.startsWith("profile:")) return { profile: val.slice(8) };
      if (val.startsWith("doc:")) return { doc_id: val.slice(4) };
      return {};
    };
    const chA = parseChoice(candASelect.value);
    const chB = parseChoice(candBSelect.value);
    startBtn.disabled = true;
    const origText = startBtn.textContent;
    startBtn.textContent = "正在生成并匿名配对...";
    try {
      const payload = {
        source_doc_id: srcId,
        task: taskSelect.value || "deconv",
        candidate_a_doc_id: chA.doc_id || null,
        candidate_a_profile: chA.profile || null,
        candidate_a_label: candALabelInput?.value?.trim() || null,
        candidate_b_doc_id: chB.doc_id || null,
        candidate_b_profile: chB.profile || null,
        candidate_b_label: candBLabelInput?.value?.trim() || null,
        blind: Boolean(blindToggle?.checked ?? true),
        rig_meta: {
          telescope: rigScopeInput?.value?.trim() || "",
          camera: rigCamInput?.value?.trim() || "",
          filter: rigFilterInput?.value?.trim() || "",
          exposure: rigExpInput?.value?.trim() || "",
        },
      };
      const res = await api.aiBlindTestCreate(payload);
      session = res.session;
      rois = [];
      selectedTags.clear();
      zoom = 1.0;
      panX = 0;
      panY = 0;
      voteSection?.classList.remove("hidden");
      renderFailureTags();
      renderRoiList();
      renderReveal();
      refreshImages();
      showToast(session.blind ? "匿名 A/B 会话已就绪（L/R 已随机打乱）" : "对比会话已就绪");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      startBtn.disabled = false;
      startBtn.textContent = origText;
    }
  });

  // View controls
  viewModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.dataset.btView;
      if (!VIEW_MODES.includes(m)) return;
      viewMode = m;
      viewModeBtns.forEach((b) => b.classList.toggle("active", b === btn));
      refreshImages();
    });
  });

  stretchSelect?.addEventListener("change", () => {
    stretchMode = stretchSelect.value || "shared_stf";
    refreshImages();
  });

  diffGainInput?.addEventListener("input", () => {
    diffGain = parseFloat(diffGainInput.value) || 8;
    if (diffGainVal) diffGainVal.textContent = `${diffGain}×`;
  });
  diffGainInput?.addEventListener("change", () => refreshImages());

  splitSlider?.addEventListener("input", () => {
    splitPct = parseInt(splitSlider.value, 10) || 50;
    applySplitClip();
    if (singleLabel && session && viewMode === "split") {
      singleLabel.textContent = `卷帘对比：左 L (${splitPct}%) | 右 R (${100 - splitPct}%)`;
    }
  });

  blinkToggleBtn?.addEventListener("click", () => {
    blinkSide = blinkSide === "left" ? "right" : "left";
    refreshImages();
  });

  zoomBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = btn.dataset.btZoom;
      if (val === "fit") {
        zoom = 1.0;
        panX = 0;
        panY = 0;
      } else {
        zoom = parseFloat(val) || 1.0;
      }
      updateTransform();
    });
  });

  roiModeBtn?.addEventListener("click", () => {
    roiDrawMode = !roiDrawMode;
    roiModeBtn.classList.toggle("active", roiDrawMode);
    updateTransform();
  });

  clearRoisBtn?.addEventListener("click", () => {
    rois = [];
    renderRoiList();
    drawAllOverlays();
  });

  // Vote submission (left / right / tie / both_bad)
  modal.querySelectorAll("[data-bt-vote]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!session) return showToast("请先启动盲测会话", "warn");
      const winner = btn.dataset.btVote;
      try {
        const res = await api.aiBlindTestVote(session.session_id, {
          winner,
          failure_tags: [...selectedTags],
          rois,
          rig_meta: {
            telescope: rigScopeInput?.value?.trim() || "",
            camera: rigCamInput?.value?.trim() || "",
            filter: rigFilterInput?.value?.trim() || "",
            exposure: rigExpInput?.value?.trim() || "",
          },
          notes: notesInput?.value?.trim() || "",
        });
        session = res.session;
        renderReveal();
        renderSummary(res.summary);
        refreshImages();
        showToast("投票已记录并揭盲");
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });

  // Authorized Failure-ROI Case-Pack export
  exportBtn?.addEventListener("click", async () => {
    if (!session) return showToast("请先启动盲测会话", "warn");
    if (!consentCheckbox?.checked) {
      return showToast("请先勾选导出授权确认框（仅在本地生成 .zip，不会自动上传）", "warn");
    }
    exportBtn.disabled = true;
    try {
      const res = await api.aiBlindTestExportCase(session.session_id, {
        user_consent: true,
        rois,
        include_full_frames: Boolean(fullFramesCheckbox?.checked),
      });
      showToast(`案例包已生成 (${res.n_rois} ROI, ${(res.size_bytes / 1024).toFixed(1)} KB)`);
      window.open(res.download_url, "_blank");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      exportBtn.disabled = false;
    }
  });

  // Spacebar toggles blink when modal is open and in blink mode
  window.addEventListener("keydown", (e) => {
    if (modal.classList.contains("hidden") || !session) return;
    if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
    if (e.code === "Space" && viewMode === "blink") {
      e.preventDefault();
      blinkSide = blinkSide === "left" ? "right" : "left";
      refreshImages();
    }
  });
}
