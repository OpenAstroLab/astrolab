/** AI Anonymous A/B Blind-Test, Synchronized Diff View & Failure-ROI Case-Pack Workbench. */

import { api } from "./api.js";
import { showToast, store } from "./store.js";

const VIEW_MODES = ["side", "split", "blink", "diff_lr", "diff_l_src", "diff_r_src", "source"];
const PREVIEW_MAX_DIM = 1600;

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
  const voteBtns = modal.querySelectorAll("[data-bt-vote]");
  const tagGrid = document.getElementById("bt-failure-tags");
  const notesInput = document.getElementById("bt-notes");
  const roiListEl = document.getElementById("bt-roi-list");
  const clearRoisBtn = document.getElementById("btn-bt-clear-rois");
  const revealBox = document.getElementById("bt-reveal-box");
  const consentCheckbox = document.getElementById("bt-export-consent");
  const fullFramesCheckbox = document.getElementById("bt-export-full");
  const exportBtn = document.getElementById("btn-bt-export-case");
  const exportHintEl = document.getElementById("bt-export-hint");
  const exportLinkWrap = document.getElementById("bt-export-link-wrap");
  const summaryBox = document.getElementById("bt-summary-box");

  // Stage elements
  const viewModeBtns = modal.querySelectorAll("[data-bt-view]");
  const stretchSelect = document.getElementById("bt-stretch-mode");
  const diffGainWrap = document.getElementById("bt-diff-gain-wrap");
  const diffModeSelect = document.getElementById("bt-diff-mode");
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
  const splitClipWrap = document.getElementById("bt-split-clip");
  const singleImgTop = document.getElementById("bt-single-img-top");
  const singleSplitDivider = document.getElementById("bt-split-divider");
  const singleOverlay = document.getElementById("bt-overlay-single");
  const singleLabel = document.getElementById("bt-single-label");

  let catalog = { profiles: [], failure_tags: [], summary: null };
  let session = null;
  let viewMode = "side";
  let stretchMode = "shared_stf";
  let diffMode = "luminance";
  let diffGain = 8;
  let splitPct = 50;
  let blinkSide = "left";
  let zoom = 1.0;
  let panX = 0;
  let panY = 0;
  let roiDrawMode = false;
  let rois = []; // [{ x, y, w, h, label }]
  let selectedTags = new Set();

  // Concurrency & async generation guards
  let createGen = 0;
  let voteGen = 0;
  let imageLoadGen = 0;
  let importGen = 0;
  let exportGen = 0;
  let imagesReady = false;
  let seenLeft = false;
  let seenRight = false;
  let creatingInFlight = false;
  let votingInFlight = false;
  let exportInFlight = false;

  // Per-candidate manual label overrides so switching candidates never leaks stale labels
  const labelOverridesA = new Map();
  const labelOverridesB = new Map();

  // Pointer interaction state
  let dragState = null;

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function currentSideTitles() {
    const lTitle = session?.unblinded && session?.reveal ? `方案 L · ${session.reveal.left_label}` : "方案 L（匿名）";
    const rTitle = session?.unblinded && session?.reveal ? `方案 R · ${session.reveal.right_label}` : "方案 R（匿名）";
    return { lTitle, rTitle };
  }

  function syncViewModeButtons() {
    viewModeBtns.forEach((b) => b.classList.toggle("active", b.dataset.btView === viewMode));
  }

  function updateStartEligibility() {
    if (!startBtn) return;
    const srcVal = srcSelect?.value || "";
    const aOpt = candASelect?.selectedOptions?.[0];
    const bOpt = candBSelect?.selectedOptions?.[0];
    const aVal = aOpt && !aOpt.disabled ? aOpt.value : "";
    const bVal = bOpt && !bOpt.disabled ? bOpt.value : "";
    const distinct = Boolean(aVal && bVal && aVal !== bVal);
    startBtn.disabled = Boolean(creatingInFlight || votingInFlight || !srcVal || !distinct);
    if (!session && stageStatus) {
      if (!srcVal) {
        stageStatus.textContent = "请先在工作区打开一张线性深空图像作为基准原图";
      } else if (!aVal || !bVal) {
        stageStatus.textContent = "请为方案 A 与方案 B 分别选择可用模型或工作区图像";
      } else if (!distinct) {
        stageStatus.textContent = "方案 A 与方案 B 不能完全相同：请安装至少 1 个模型权重或导入外部参考图以启用盲测";
      } else {
        stageStatus.textContent = "选择基准原图与两个不同方案后点击“开始匿名 A/B 盲测”";
      }
    }
  }

  function updateVoteAndExportControls() {
    const canVote = Boolean(session && imagesReady && seenLeft && seenRight && !creatingInFlight && !votingInFlight && !session.voted);
    voteBtns.forEach((btn) => {
      btn.disabled = !canVote;
    });

    const canExportByBlind = Boolean(session && (!session.blind || session.voted));
    const consented = Boolean(consentCheckbox?.checked);
    if (exportBtn) {
      exportBtn.disabled = !(canExportByBlind && consented && !creatingInFlight && !votingInFlight && !exportInFlight);
    }
    if (exportHintEl) {
      if (!session) {
        exportHintEl.textContent = "请先启动对比会话";
      } else if (exportInFlight) {
        exportHintEl.textContent = "正在打包导出失败案例包...";
      } else if (session.blind && !session.voted) {
        exportHintEl.textContent = "匿名盲测需先完成投票揭盲，才可导出含模型身份的案例包";
      } else if (!consented) {
        exportHintEl.textContent = "请勾选上方本地导出授权确认框";
      } else {
        const roiDesc = rois.length
          ? `将导出 ${rois.length} 个框选 ROI (+64px 上下文)`
          : "未框选 ROI，将导出中心 512×512 区域";
        exportHintEl.textContent = `${roiDesc}${fullFramesCheckbox?.checked ? " + 完整 32-bit FITS" : ""}`;
      }
    }
    updateStartEligibility();
  }

  function populateDocAndProfileSelects({ taskChanged = false } = {}) {
    const docs = store.documents || [];
    const activeId = store.activeDocId || (docs[0] ? docs[0].id : "");
    const selectedTask = (taskSelect?.value || "deconv").trim().toLowerCase();
    const prevSrc = srcSelect.value || activeId;
    const prevA = taskChanged ? "" : candASelect.value;
    const prevB = taskChanged ? "" : candBSelect.value;

    srcSelect.innerHTML = docs.length
      ? docs.map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)} (${d.width}×${d.height})</option>`).join("")
      : `<option value="">请先在工作区打开线性图像</option>`;
    if (prevSrc && docs.some((d) => d.id === prevSrc)) {
      srcSelect.value = prevSrc;
    } else if (activeId && docs.some((d) => d.id === activeId)) {
      srcSelect.value = activeId;
    }

    const matchingProfiles = (catalog.profiles || []).filter(
      (p) => !p.task || p.task === "custom" || p.task === selectedTask
    );
    const profOpts = matchingProfiles
      .map((p) => {
        const suffix = p.installed ? (p.outdated ? " [旧权重]" : "") : " [未安装]";
        const disabledAttr = p.installed ? "" : " disabled";
        return `<option value="profile:${escapeHtml(p.id)}"${disabledAttr}>[运行模型] ${escapeHtml(p.label)}${suffix}</option>`;
      })
      .join("");
    const docOpts = docs
      .map((d) => `<option value="doc:${escapeHtml(d.id)}">[工作区图] ${escapeHtml(d.name)}</option>`)
      .join("");

    candASelect.innerHTML = `<optgroup label="OpenAstroAI 实时推理 (${escapeHtml(selectedTask)})">${profOpts}</optgroup><optgroup label="工作区已有图像">${docOpts}</optgroup>`;
    candBSelect.innerHTML = `<optgroup label="工作区已有图像 (含导入 BXT/SXT/NXT)">${docOpts}</optgroup><optgroup label="OpenAstroAI 实时推理 (${escapeHtml(selectedTask)})">${profOpts}</optgroup>`;

    const installedProfiles = matchingProfiles.filter((p) => p.installed);
    const isSelectable = (sel, val) => [...sel.options].some((o) => o.value === val && !o.disabled);

    if (prevA && isSelectable(candASelect, prevA)) {
      candASelect.value = prevA;
    } else if (installedProfiles.length) {
      candASelect.value = `profile:${installedProfiles[0].id}`;
    } else if (docs.length) {
      candASelect.value = `doc:${docs[0].id}`;
    }

    if (prevB && isSelectable(candBSelect, prevB)) {
      candBSelect.value = prevB;
    } else {
      const altDoc = docs.find((d) => `doc:${d.id}` !== candASelect.value && d.id !== srcSelect.value)
        || docs.find((d) => `doc:${d.id}` !== candASelect.value);
      if (altDoc) {
        candBSelect.value = `doc:${altDoc.id}`;
      } else if (installedProfiles.length > 1) {
        const altProf = installedProfiles.find((p) => `profile:${p.id}` !== candASelect.value) || installedProfiles[1];
        candBSelect.value = `profile:${altProf.id}`;
      } else if (docs.length) {
        candBSelect.value = `doc:${docs[0].id}`;
      }
    }
    if (candALabelInput) {
      candALabelInput.value = labelOverridesA.get(candASelect.value) || "";
    }
    if (candBLabelInput) {
      candBLabelInput.value = labelOverridesB.get(candBSelect.value) || "";
    }
    updateStartEligibility();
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
          `<div class="bt-stat-row"><span class="bt-ellipsis" title="${escapeHtml(r.candidate_id || r.label)}">${escapeHtml(r.label)}</span><span class="mono">${r.wins}胜/${r.losses}负/${r.both_bad}双输 (${r.win_rate_pct}%)</span></div>`
      )
      .join("");
    const nonBlindNote = summary.non_blind_votes ? ` · 另含 ${summary.non_blind_votes} 次非盲对比(不计入红线)` : "";
    const ready = (summary.retrain_ready_tags || []).length
      ? `<div class="bt-retrain-alert">触发开训红线 (≥${summary.retrain_threshold_rigs} 套独立器材复现)：${summary.retrain_ready_tags.map(escapeHtml).join("、")}</div>`
      : `<div class="muted" style="font-size:11px;">开训红线：同类失败需在 ≥${summary.retrain_threshold_rigs || 3} 套独立硬件器材复现（当前 ${summary.distinct_rigs || 0} 套器材，${summary.total_votes || 0} 次盲测${nonBlindNote}）。</div>`;
    summaryBox.innerHTML = `${ready}${lb ? `<div class="bt-lb-list">${lb}</div>` : ""}`;
  }

  function renderRoiList() {
    if (!roiListEl) return;
    if (!rois.length) {
      roiListEl.innerHTML = `<div class="muted" style="font-size:11px;">尚未框选失败区域（点击右侧“框选失败 ROI”并在图上拖拽）</div>`;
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
          updateVoteAndExportControls();
        });
      });
    }
    updateVoteAndExportControls();
  }

  function updateTransform() {
    const tf = `translate(${panX}px, ${panY}px) scale(${zoom})`;
    for (const el of [leftImg, rightImg, singleImgBase, singleImgTop]) {
      if (el) el.style.transform = tf;
    }
    drawAllOverlays();
    if (stageStatus && session) {
      const previewDim = Math.min(PREVIEW_MAX_DIM, Math.max(session.width, session.height));
      stageStatus.textContent = `${session.source_name} (${session.width}×${session.height}) · 预览缩放 ${Math.round(zoom * 100)}% (预览边长 ${previewDim}px) · ${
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
    if (!splitClipWrap || !singleSplitDivider) return;
    if (viewMode === "split") {
      // Clip the stationary full-pane wrapper so divider and clip stay pixel-locked under any pan/zoom/aspect ratio
      splitClipWrap.classList.remove("hidden");
      singleSplitDivider.classList.remove("hidden");
      splitClipWrap.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
      singleSplitDivider.style.left = `${splitPct}%`;
    } else {
      splitClipWrap.classList.add("hidden");
      singleSplitDivider.classList.add("hidden");
      splitClipWrap.style.clipPath = "";
    }
  }

  function loadVisibleImage(imgEl, url) {
    return new Promise((resolve, reject) => {
      if (!imgEl) {
        reject(new Error("图像容器不可用"));
        return;
      }
      const onLoad = () => {
        cleanup();
        if (typeof imgEl.decode === "function") {
          imgEl.decode().then(() => resolve(url), () => reject(new Error("图像解码失败")));
        } else {
          resolve(url);
        }
      };
      const onError = () => {
        cleanup();
        reject(new Error("图像加载失败"));
      };
      const cleanup = () => {
        imgEl.removeEventListener("load", onLoad);
        imgEl.removeEventListener("error", onError);
      };
      imgEl.addEventListener("load", onLoad);
      imgEl.addEventListener("error", onError);
      imgEl.src = url;
    });
  }

  function clearStaleStageImages() {
    for (const im of [leftImg, rightImg, singleImgBase, singleImgTop]) {
      if (im) im.removeAttribute("src");
    }
  }

  async function refreshImages({ clearStale = false } = {}) {
    const gen = ++imageLoadGen;
    dragState = null;
    if (!session) {
      imagesReady = false;
      seenLeft = false;
      seenRight = false;
      clearStaleStageImages();
      emptyEl?.classList.remove("hidden");
      sideGrid?.classList.add("hidden");
      singleStage?.classList.add("hidden");
      updateVoteAndExportControls();
      return false;
    }

    const activeSid = session.session_id;
    emptyEl?.classList.add("hidden");
    const ts = Date.now();
    const q = { stretch: stretchMode, diff_gain: diffGain, diff_mode: diffMode, max_dim: PREVIEW_MAX_DIM, t: ts };
    const leftUrl = api.aiBlindTestImageUrl(activeSid, "left", q);
    const rightUrl = api.aiBlindTestImageUrl(activeSid, "right", q);

    const { lTitle, rTitle } = currentSideTitles();
    if (leftTitle) leftTitle.textContent = lTitle;
    if (rightTitle) rightTitle.textContent = rTitle;

    diffGainWrap?.classList.toggle("hidden", !viewMode.startsWith("diff_"));
    splitSliderWrap?.classList.toggle("hidden", viewMode !== "split");
    blinkToggleBtn?.classList.toggle("hidden", viewMode !== "blink");

    imagesReady = false;
    sideGrid?.classList.add("hidden");
    singleStage?.classList.add("hidden");
    if (clearStale) clearStaleStageImages();
    updateVoteAndExportControls();
    if (stageStatus) stageStatus.textContent = "正在同步渲染对比视图...";

    try {
      if (viewMode === "side") {
        await Promise.all([loadVisibleImage(leftImg, leftUrl), loadVisibleImage(rightImg, rightUrl)]);
        if (gen !== imageLoadGen || !session || session.session_id !== activeSid) return false;
        sideGrid?.classList.remove("hidden");
        singleStage?.classList.add("hidden");
        seenLeft = true;
        seenRight = true;
      } else if (viewMode === "split") {
        await Promise.all([loadVisibleImage(singleImgBase, rightUrl), loadVisibleImage(singleImgTop, leftUrl)]);
        if (gen !== imageLoadGen || !session || session.session_id !== activeSid) return false;
        sideGrid?.classList.add("hidden");
        singleStage?.classList.remove("hidden");
        singleLabel.textContent = `卷帘对比：左 ${lTitle} (${splitPct}%) | 右 ${rTitle}`;
        seenLeft = true;
        seenRight = true;
      } else if (viewMode === "blink") {
        const targetUrl = blinkSide === "left" ? leftUrl : rightUrl;
        await loadVisibleImage(singleImgBase, targetUrl);
        if (gen !== imageLoadGen || !session || session.session_id !== activeSid) return false;
        sideGrid?.classList.add("hidden");
        singleStage?.classList.remove("hidden");
        singleLabel.textContent = `闪烁视图 (Space 切换)：当前显示 ${blinkSide === "left" ? lTitle : rTitle}`;
        if (blinkSide === "left") seenLeft = true;
        else seenRight = true;
      } else {
        const targetUrl = api.aiBlindTestImageUrl(activeSid, viewMode, q);
        await loadVisibleImage(singleImgBase, targetUrl);
        if (gen !== imageLoadGen || !session || session.session_id !== activeSid) return false;
        sideGrid?.classList.add("hidden");
        singleStage?.classList.remove("hidden");
        const modeDesc = diffMode === "chromatic" ? "色差残差" : "青色 = L 更亮，琥珀色 = R 更亮";
        if (viewMode === "diff_lr") {
          singleLabel.textContent = `差分 (L - R) ×${diffGain} · ${modeDesc}`;
        } else if (viewMode === "diff_l_src") {
          singleLabel.textContent = `残差 (${lTitle} - 原图) ×${diffGain} · ${diffMode === "chromatic" ? "色差残差" : "青色 = 变亮，琥珀色 = 变暗"}`;
        } else if (viewMode === "diff_r_src") {
          singleLabel.textContent = `残差 (${rTitle} - 原图) ×${diffGain} · ${diffMode === "chromatic" ? "色差残差" : "青色 = 变亮，琥珀色 = 变暗"}`;
        } else {
          singleLabel.textContent = `原图 (${session.source_name})`;
        }
      }
      applySplitClip();
      imagesReady = true;
      updateVoteAndExportControls();
      updateTransform();
      return true;
    } catch (err) {
      if (gen !== imageLoadGen) return false;
      imagesReady = false;
      sideGrid?.classList.add("hidden");
      singleStage?.classList.add("hidden");
      emptyEl?.classList.remove("hidden");
      clearStaleStageImages();
      if (stageStatus) stageStatus.textContent = `视图加载失败：${err.message}`;
      updateVoteAndExportControls();
      showToast(`渲染对比视图失败: ${err.message}`, "error");
      return false;
    }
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
    // Half-open [0, width] x [0, height] so edge-to-edge drags cover full frame dimensions
    const ix = Math.round(((clientX - rect.left) / rect.width) * session.width);
    const iy = Math.round(((clientY - rect.top) / rect.height) * session.height);
    return {
      x: Math.max(0, Math.min(session.width, ix)),
      y: Math.max(0, Math.min(session.height, iy)),
    };
  }

  function bindPaneInteraction(paneEl, imgEl) {
    if (!paneEl) return;
    paneEl.addEventListener("wheel", (e) => {
      if (!session || !imagesReady) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      zoom = Math.max(0.5, Math.min(8.0, zoom * factor));
      updateTransform();
    }, { passive: false });

    paneEl.addEventListener("pointerdown", (e) => {
      if (!session || !imagesReady || e.button !== 0) return;
      paneEl.setPointerCapture(e.pointerId);
      if (roiDrawMode) {
        const pt = clientToImageCoords(paneEl, imgEl, e.clientX, e.clientY);
        if (pt) dragState = { mode: "roi", paneEl, imgEl, startPt: pt, draft: { x: pt.x, y: pt.y, w: 0, h: 0 } };
      } else {
        dragState = { mode: "pan", startX: e.clientX, startY: e.clientY, origPanX: panX, origPanY: panY };
      }
    });

    paneEl.addEventListener("pointermove", (e) => {
      if (!dragState || !imagesReady) return;
      if (dragState.mode === "pan") {
        panX = dragState.origPanX + (e.clientX - dragState.startX);
        panY = dragState.origPanY + (e.clientY - dragState.startY);
        updateTransform();
      } else if (dragState.mode === "roi") {
        const pt = clientToImageCoords(dragState.paneEl, dragState.imgEl, e.clientX, e.clientY);
        if (!pt || !session) return;
        const x0 = Math.min(dragState.startPt.x, pt.x);
        const y0 = Math.min(dragState.startPt.y, pt.y);
        const x1 = Math.max(dragState.startPt.x, pt.x);
        const y1 = Math.max(dragState.startPt.y, pt.y);
        const w = Math.max(0, Math.min(session.width - x0, x1 - x0));
        const h = Math.max(0, Math.min(session.height - y0, y1 - y0));
        dragState.draft = { x: x0, y: y0, w, h };
        drawAllOverlays(dragState.draft);
      }
    });

    const finishDrag = () => {
      if (!dragState) return;
      if (imagesReady && dragState.mode === "roi" && dragState.draft && dragState.draft.w >= 12 && dragState.draft.h >= 12) {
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

  // Keep ROI overlays locked to displayed image geometry across window or pane resizes
  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => {
      if (!modal.classList.contains("hidden") && session && imagesReady) {
        drawAllOverlays();
      }
    });
    for (const el of [leftPane, rightPane, singleStage]) {
      if (el) ro.observe(el);
    }
  }
  window.addEventListener("resize", () => {
    if (!modal.classList.contains("hidden") && session && imagesReady) {
      drawAllOverlays();
    }
  });

  function resetSessionInteractionState() {
    rois = [];
    selectedTags.clear();
    viewMode = "side";
    syncViewModeButtons();
    zoom = 1.0;
    panX = 0;
    panY = 0;
    blinkSide = "left";
    seenLeft = false;
    seenRight = false;
    roiDrawMode = false;
    dragState = null;
    votingInFlight = false;
    exportInFlight = false;
    roiModeBtn?.classList.remove("active");
    if (notesInput) notesInput.value = "";
    if (consentCheckbox) consentCheckbox.checked = false;
    if (fullFramesCheckbox) fullFramesCheckbox.checked = false;
    if (exportLinkWrap) {
      exportLinkWrap.innerHTML = "";
      exportLinkWrap.classList.add("hidden");
    }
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
    updateVoteAndExportControls();
    refreshImages();
  }

  openBtn?.addEventListener("click", () => {
    document.getElementById("more-menu-popover")?.classList.add("hidden");
    openModal();
  });
  closeBtn?.addEventListener("click", () => {
    dragState = null;
    modal.classList.add("hidden");
  });
  window.addEventListener("astrolab:modal-close", (e) => {
    if (!e.detail?.id || e.detail.id === "ai-blindtest-modal") {
      dragState = null;
      modal.classList.add("hidden");
    }
  });

  // Keep candidate profile options synchronized with selected task & candidate overrides isolated
  taskSelect?.addEventListener("change", () => {
    populateDocAndProfileSelects({ taskChanged: true });
  });
  srcSelect?.addEventListener("change", () => updateStartEligibility());
  candALabelInput?.addEventListener("input", () => {
    if (candASelect?.value) labelOverridesA.set(candASelect.value, candALabelInput.value);
  });
  candBLabelInput?.addEventListener("input", () => {
    if (candBSelect?.value) labelOverridesB.set(candBSelect.value, candBLabelInput.value);
  });
  candASelect?.addEventListener("change", () => {
    if (candALabelInput) {
      candALabelInput.value = labelOverridesA.get(candASelect.value) || "";
      candALabelInput.placeholder = "可选自定义名称（如 OpenAstroAI v3.0）";
    }
    updateStartEligibility();
  });

  // External reference import (BXT / SXT / NXT FITS/TIFF/PNG) with out-of-order generation guard
  importRefInput?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const myImportGen = ++importGen;
    try {
      // Never reuse the previously selected candidate B's manual override as the new file's document name
      const res = await api.aiBlindTestImportRef(file, "", srcSelect.value || "");
      if (myImportGen !== importGen) return;
      if (res.warning) showToast(res.warning, "warn");
      else showToast(`已导入外部参考图：${res.label} (${res.width}×${res.height})`);
      // Invoke shared workspace refresh (generation-guarded) AND ensure imported doc is present in store even if superseded
      if (typeof window.__astrolabRefreshWorkspace === "function") {
        await window.__astrolabRefreshWorkspace(false);
      } else {
        const listRes = await api.listDocuments();
        if (myImportGen !== importGen) return;
        store.documents = listRes.documents || store.documents;
      }
      if (myImportGen !== importGen) return;
      if (res.document) {
        const existing = (store.documents || []).find((d) => d.id === res.document.id);
        const incomingRev = Number(res.document.revision ?? 0);
        const existingRev = Number(existing?.revision ?? -1);
        if (!existing || incomingRev > existingRev) {
          if (typeof store.upsertDocument === "function") {
            store.upsertDocument(res.document);
          } else {
            store.documents = existing
              ? store.documents.map((d) => (d.id === res.document.id ? res.document : d))
              : [...store.documents, res.document];
          }
        }
      }
      populateDocAndProfileSelects();
      const newVal = `doc:${res.document.id}`;
      candBSelect.value = newVal;
      labelOverridesB.delete(newVal);
      if (candBLabelInput) {
        candBLabelInput.value = "";
        candBLabelInput.placeholder = `默认：${res.label}（可输入自定义覆盖名）`;
      }
      updateStartEligibility();
    } catch (err) {
      if (myImportGen !== importGen) return;
      showToast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  candBSelect?.addEventListener("change", () => {
    if (candBLabelInput) {
      candBLabelInput.value = labelOverridesB.get(candBSelect.value) || "";
      candBLabelInput.placeholder = "可选自定义覆盖名（留空使用原名称）";
    }
    updateStartEligibility();
  });

  // Start anonymous A/B session
  startBtn?.addEventListener("click", async () => {
    if (votingInFlight) return showToast("正在提交上一会话的投票，请稍候...", "warn");
    const srcId = srcSelect.value;
    if (!srcId) return showToast("请先在工作区打开一张线性深空图像作为基准原图", "warn");
    if (!candASelect.value || !candBSelect.value || candASelect.value === candBSelect.value) {
      return showToast("方案 A 与方案 B 不能完全相同，请选择两个不同方案", "warn");
    }
    const parseChoice = (val) => {
      if (!val) return {};
      if (val.startsWith("profile:")) return { profile: val.slice(8) };
      if (val.startsWith("doc:")) return { doc_id: val.slice(4) };
      return {};
    };
    const chA = parseChoice(candASelect.value);
    const chB = parseChoice(candBSelect.value);
    const myGen = ++createGen;
    creatingInFlight = true;
    const origText = startBtn.textContent;
    startBtn.textContent = "正在生成并匿名配对...";
    updateStartEligibility();
    updateVoteAndExportControls();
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
      if (myGen !== createGen) return;
      // Invalidate old vote/export generations ONLY after replacement session succeeds
      voteGen += 1;
      exportGen += 1;
      session = res.session;
      resetSessionInteractionState();
      voteSection?.classList.remove("hidden");
      renderFailureTags();
      renderRoiList();
      renderReveal();
      updateVoteAndExportControls();
      const renderedOk = await refreshImages({ clearStale: true });
      if (renderedOk) {
        showToast(session.blind ? "匿名 A/B 会话已就绪（L/R 已随机打乱）" : "对比会话已就绪");
      }
    } catch (err) {
      if (myGen !== createGen) return;
      showToast(err.message, "error");
    } finally {
      if (myGen === createGen) {
        creatingInFlight = false;
        startBtn.textContent = origText;
        updateStartEligibility();
        updateVoteAndExportControls();
      }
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

  diffModeSelect?.addEventListener("change", () => {
    diffMode = diffModeSelect.value || "luminance";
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
      const { lTitle, rTitle } = currentSideTitles();
      singleLabel.textContent = `卷帘对比：左 ${lTitle} (${splitPct}%) | 右 ${rTitle}`;
    }
  });

  function toggleBlinkSide() {
    if (!session || viewMode !== "blink") return;
    blinkSide = blinkSide === "left" ? "right" : "left";
    refreshImages();
  }

  blinkToggleBtn?.addEventListener("click", toggleBlinkSide);

  // Unified keyboard dispatcher in app.js fires this cancelable event; only consume Space in active Blink mode
  window.addEventListener("astrolab:blindtest-blink", (e) => {
    if (!modal.classList.contains("hidden") && session && viewMode === "blink") {
      e.preventDefault();
      toggleBlinkSide();
    }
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
    updateVoteAndExportControls();
  });

  consentCheckbox?.addEventListener("change", () => updateVoteAndExportControls());
  fullFramesCheckbox?.addEventListener("change", () => updateVoteAndExportControls());

  // Vote submission (left / right / tie / both_bad) — atomic single vote per session
  voteBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!session) return showToast("请先启动盲测会话", "warn");
      if (creatingInFlight) return showToast("正在创建新会话，请稍候...", "warn");
      if (!imagesReady) return showToast("请等待对比图像加载完成后再投票", "warn");
      if (votingInFlight || session.voted) return showToast("该会话已完成投票", "warn");

      const targetSid = session.session_id;
      const myVoteGen = ++voteGen;
      const winner = btn.dataset.btVote;
      votingInFlight = true;
      updateStartEligibility();
      updateVoteAndExportControls();
      try {
        const res = await api.aiBlindTestVote(targetSid, {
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
        if (myVoteGen !== voteGen || !session || session.session_id !== targetSid) return;
        session = res.session;
        renderReveal();
        renderSummary(res.summary);
        updateVoteAndExportControls();
        await refreshImages();
        if (res.vote?.durability_warning) {
          showToast(`投票已记录并揭盲（持久性警告：${res.vote.durability_warning}）`, "warn");
        } else if (res.summary?.summary_warning) {
          showToast(`投票已记录并揭盲（统计刷新警告：${res.summary.summary_warning}）`, "warn");
        } else {
          showToast("投票已记录并揭盲");
        }
      } catch (err) {
        if (myVoteGen !== voteGen) return;
        showToast(err.message, "error");
      } finally {
        if (myVoteGen === voteGen) {
          votingInFlight = false;
          updateStartEligibility();
          updateVoteAndExportControls();
        }
      }
    });
  });

  // Authorized Failure-ROI Case-Pack export (generation-guarded + anchor download + explicit link)
  exportBtn?.addEventListener("click", async () => {
    if (!session) return showToast("请先启动盲测会话", "warn");
    if (creatingInFlight || votingInFlight || exportInFlight) return;
    if (session.blind && !session.voted) {
      return showToast("匿名盲测会话需先投票揭盲后再导出案例包", "warn");
    }
    if (!consentCheckbox?.checked) {
      return showToast("请先勾选导出授权确认框（仅在本地生成 .zip，不会自动上传）", "warn");
    }
    const targetSid = session.session_id;
    const myExportGen = ++exportGen;
    const reqPayload = {
      user_consent: true,
      rois: rois.map((r) => ({ ...r })),
      include_full_frames: Boolean(fullFramesCheckbox?.checked),
    };
    exportInFlight = true;
    updateVoteAndExportControls();
    try {
      const res = await api.aiBlindTestExportCase(targetSid, reqPayload);
      if (myExportGen !== exportGen || !session || session.session_id !== targetSid) return;
      showToast(`案例包已生成 (${res.n_rois} ROI, ${(res.size_bytes / 1024).toFixed(1)} KB)`);
      if (exportLinkWrap) {
        exportLinkWrap.innerHTML = `<a href="${escapeHtml(res.download_url)}" download="${escapeHtml(res.case_id)}.zip" class="mono" style="color:var(--accent-cyan);">下载 ${escapeHtml(res.case_id)}.zip (${(res.size_bytes / 1024).toFixed(1)} KB)</a>`;
        exportLinkWrap.classList.remove("hidden");
      }
      const a = document.createElement("a");
      a.href = res.download_url;
      a.download = `${res.case_id}.zip`;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      if (myExportGen !== exportGen) return;
      showToast(err.message, "error");
    } finally {
      if (myExportGen === exportGen) {
        exportInFlight = false;
        updateVoteAndExportControls();
      }
    }
  });
}
