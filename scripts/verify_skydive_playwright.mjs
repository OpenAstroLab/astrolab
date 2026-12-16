#!/usr/bin/env node
/**
 * AstroLab × Skydive MVP Playwright regression suite (S01-S20).
 *
 * Covers P0/P1 safety invariants: empty-doc command disabling (S16), hold-to-blink
 * Control+Space vs Space (S01), modifier/IME guards (S02), multi-layer Escape (S03),
 * non-destructive STF palette routing (S04), GPU EV focus + step snap (S05),
 * MAS bidirectional spinbutton & payload (S06), stale STF race flush & Bake disable (S07),
 * live preview real-render then async abort/decode invalidation (S08), concurrent job lock
 * & sync-doc lock (S09, S20), exact cancel HUD ownership + HTTP 500 recovery (S10, S19),
 * mask failure propagation (S11), star mask palette commands (S18), AI search not hitting
 * cancel command (S17), PSF->DBE exclusion (S12), RAW redecode confirm at history_index=0
 * (S13), persistent #operation-status (S14), and Guided Mode persistence & layout (S15, S20).
 */

import assert from "node:assert/strict";

const BASE_URL = process.argv[2] || process.env.ASTROLAB_URL || "http://127.0.0.1:8766";
const TINY_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

async function loadM51Demo(page) {
  await page.click("#btn-file-menu");
  await page.click("#btn-load-demo");
  await page.locator("#demo-dialog").waitFor({ state: "visible" });
  await page.click('[data-demo-step="1"]');
  await page.click("#btn-demo-edit");
  await page.locator("#demo-dialog").waitFor({ state: "hidden" });
  await page.waitForFunction(() => Boolean(window.__astrolabStore?.getActiveDoc()));
}

async function openPaletteAndRun(page, query) {
  await page.keyboard.press("Meta+k");
  const input = page.getByRole("combobox", { name: "搜索命令" });
  await input.waitFor({ state: "visible" });
  await input.fill(query);
  await input.press("Enter");
}

async function main() {
  let chromium;
  try {
    ({ chromium } = await import(process.env.PLAYWRIGHT_MODULE_PATH || "playwright"));
  } catch (_) {
    console.error("Playwright package not found in current Node path. Install via `npm i -D playwright` to run browser gate.");
    process.exit(2);
  }

  const launchOpts = { headless: true };
  if (process.env.PLAYWRIGHT_EXECUTABLE_PATH) {
    launchOpts.executablePath = process.env.PLAYWRIGHT_EXECUTABLE_PATH;
  }
  const browser = await chromium.launch(launchOpts);
  const problems = [];
  let allowExpectedHttpError = false;
  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 2,
    });
    const page = await context.newPage();
    page.on("pageerror", (err) => problems.push(`pageerror: ${err.message}`));
    page.on("console", (msg) => {
      if (msg.type() === "error") {
        const txt = msg.text();
        if (allowExpectedHttpError && /status of 500/.test(txt)) return;
        problems.push(`console.error: ${txt}`);
      }
    });

    await page.route("**/api/documents*", async (route) => {
      const url = route.request().url();
      if (url.endsWith("/stf") || url.endsWith("/stf/apply") || url.endsWith("/raw-mode")) {
        return route.continue();
      }
      const res = await route.fetch();
      const ct = res.headers()["content-type"] || "";
      if (!ct.includes("application/json")) return route.fulfill({ response: res });
      const data = await res.json().catch(() => null);
      if (data) {
        const patchDoc = (d) => {
          if (d && typeof d === "object") {
            d.can_redecode_raw = true;
            d.exif = { ...(d.exif || {}), raw_mode: d.exif?.raw_mode || "ASTRO_LINEAR", camera_model: "IMX571 Test" };
          }
        };
        if (Array.isArray(data.documents)) data.documents.forEach(patchDoc);
        if (data.document) patchDoc(data.document);
        return route.fulfill({ response: res, json: data });
      }
      return route.fulfill({ response: res });
    });

    // Ensure clean empty workspace even when sharing a server with prior Playwright suites
    const existingDocs = await page.request.get(`${BASE_URL}/api/documents`).then((r) => r.json()).catch(() => ({}));
    for (const d of existingDocs.documents || []) {
      await page.request.delete(`${BASE_URL}/api/documents/${encodeURIComponent(d.id)}`);
    }

    await page.goto(BASE_URL, { waitUntil: "networkidle" });

    // S16: Empty workspace disables doc-dependent palette commands via aria-disabled
    {
      await page.keyboard.press("Meta+k");
      const input = page.getByRole("combobox", { name: "搜索命令" });
      await input.waitFor({ state: "visible" });
      await input.fill("保存工程");
      const activeOpt = page.locator("#cs-palette-list .cs-palette-item.active");
      await activeOpt.waitFor({ state: "visible" });
      assert.equal(await activeOpt.getAttribute("aria-disabled"), "true");
      await input.press("Enter");
      // Palette stays open because disabled command cannot execute
      assert.equal(await input.isVisible(), true);
      await input.press("Escape");
      await input.waitFor({ state: "hidden" });
      console.log("  [PASS] S16 Empty workspace commands report aria-disabled & block Enter");
    }

    await loadM51Demo(page);

    // Open Step 5 (Stretch / MAS)
    await page.keyboard.press("5");
    await page.locator(".dock-left").waitFor({ state: "visible" });
    await page.locator("#mas-bg").waitFor({ state: "visible" });

    // S06: MAS spinbutton 0.18 updates range, readout, and POST payload
    {
      let sentTargetBg = null;
      await page.route("**/api/processes/mas", async (route) => {
        const body = route.request().postDataJSON();
        sentTargetBg = body?.target_bg;
        await route.continue();
      });
      const masSpin = page.getByRole("spinbutton", { name: /目标背景亮度/ });
      await masSpin.fill("0.18");
      await masSpin.press("Enter");
      assert.equal(Number(await page.locator("#mas-bg").inputValue()), 0.18);
      assert.equal(await page.locator("#mas-bg-val").innerText(), "0.18");
      const prevHist = await page.evaluate(() => window.__astrolabStore.getActiveDoc().history_index);
      await page.click("#btn-run-mas");
      await page.waitForFunction((h) => window.__astrolabStore.getActiveDoc().history_index > h, prevHist);
      assert.equal(sentTargetBg, 0.18);
      await page.unroute("**/api/processes/mas");
      console.log("  [PASS] S06 MAS spinbutton bidirectional sync & payload");
    }

    // S14: operation status persists visibly >= 5s after completion
    {
      await page.waitForTimeout(5050);
      const statusRole = page.getByRole("status", { name: "操作状态" });
      await statusRole.waitFor({ state: "visible" });
      const msg = (await statusRole.innerText()).trim();
      assert.ok(msg.length > 0 && (await page.locator("#operation-status").getAttribute("data-phase")) === "succeeded", `status persisted: ${msg}`);
      console.log("  [PASS] S14 persistent #operation-status role (>=5s)");
    }

    // S01: Control+Space held does NOT blink; plain Space held DOES blink and clears on keyup
    {
      const histBefore = await page.evaluate(() => window.__astrolabStore.getActiveDoc().history_index);
      await page.evaluate(() => document.activeElement?.blur());
      await page.keyboard.down("Control");
      await page.keyboard.down("Space");
      await page.waitForTimeout(80);
      const ctrlState = await page.evaluate(() => ({
        blink: window.__astrolabStore.blinkActive,
        badgeHidden: document.getElementById("blink-badge")?.classList.contains("hidden"),
      }));
      await page.keyboard.up("Space");
      await page.keyboard.up("Control");
      assert.equal(ctrlState.blink, false);
      assert.equal(ctrlState.badgeHidden, true);

      // Positive control: plain Space hold activates blink and release clears it
      await page.keyboard.down("Space");
      await page.waitForTimeout(60);
      const spaceDown = await page.evaluate(() => ({
        blink: window.__astrolabStore.blinkActive,
        badgeHidden: document.getElementById("blink-badge")?.classList.contains("hidden"),
      }));
      await page.keyboard.up("Space");
      const spaceUp = await page.evaluate(() => ({
        blink: window.__astrolabStore.blinkActive,
        badgeHidden: document.getElementById("blink-badge")?.classList.contains("hidden"),
        hist: window.__astrolabStore.getActiveDoc().history_index,
      }));
      assert.equal(spaceDown.blink, true);
      assert.equal(spaceDown.badgeHidden, false);
      assert.equal(spaceUp.blink, false);
      assert.equal(spaceUp.badgeHidden, true);
      assert.equal(spaceUp.hist, histBefore);
      console.log("  [PASS] S01 Control+Space safety + Space hold positive control");
    }

    // S02: Meta+a, Meta+m, and IME composing events do not toggle STF or issue STF requests
    {
      let stfRequests = 0;
      const trackStf = (req) => {
        if (req.url().includes("/stf")) stfRequests += 1;
      };
      page.on("request", trackStf);
      const before = await page.evaluate(() => ({
        stf: window.__astrolabStore.getActiveDoc().stf_enabled,
        pid: window.__astrolabStore.activeProcessId,
      }));
      await page.keyboard.press("Meta+a");
      await page.keyboard.press("Meta+m");
      await page.evaluate(() => {
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "a", code: "KeyA", isComposing: true, bubbles: true }));
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "m", code: "KeyM", isComposing: true, bubbles: true }));
      });
      await page.waitForTimeout(150);
      page.off("request", trackStf);
      const after = await page.evaluate(() => ({
        stf: window.__astrolabStore.getActiveDoc().stf_enabled,
        pid: window.__astrolabStore.activeProcessId,
      }));
      assert.equal(stfRequests, 0);
      assert.deepEqual(after, before);
      console.log("  [PASS] S02 Meta+a / Meta+m / IME composing safety");
    }

    // S03: Escape x2 closes layered drawers (right dock then left sheet) with zero API mutations
    {
      const histBefore = await page.evaluate(() => window.__astrolabStore.getActiveDoc().history_index);
      await page.click("#btn-toggle-right");
      await page.waitForFunction(() => window.__astrolabStore.rightDrawerOpen && window.__astrolabStore.leftPanelOpen);
      let mutations = 0;
      const tracker = (req) => {
        if (req.method() !== "GET" && req.url().includes("/api/")) mutations += 1;
      };
      page.on("request", tracker);
      await page.keyboard.press("Escape");
      const mid = await page.evaluate(() => ({
        right: window.__astrolabStore.rightDrawerOpen,
        left: window.__astrolabStore.leftPanelOpen,
      }));
      assert.equal(mid.right, false);
      assert.equal(mid.left, true);
      await page.keyboard.press("Escape");
      page.off("request", tracker);
      const after = await page.evaluate(() => ({
        right: window.__astrolabStore.rightDrawerOpen,
        left: window.__astrolabStore.leftPanelOpen,
        hist: window.__astrolabStore.getActiveDoc().history_index,
      }));
      assert.equal(mutations, 0);
      assert.equal(after.left, false);
      assert.equal(after.hist, histBefore);
      console.log("  [PASS] S03 Escape x2 layered close with zero mutations");
    }

    // S04: Meta+k -> STF -> Enter toggles preview only, zero /stf/apply calls
    {
      let bakeCalls = 0;
      await page.route("**/api/documents/*/stf/apply", async (route) => {
        bakeCalls += 1;
        await route.continue();
      });
      const before = await page.evaluate(() => ({
        stf: window.__astrolabStore.getActiveDoc().stf_enabled,
        hist: window.__astrolabStore.getActiveDoc().history_index,
      }));
      await openPaletteAndRun(page, "STF");
      await page.waitForFunction((prev) => window.__astrolabStore.getActiveDoc().stf_enabled !== prev, before.stf);
      // Restore STF enabled before S07
      await openPaletteAndRun(page, "STF");
      await page.waitForFunction((prev) => window.__astrolabStore.getActiveDoc().stf_enabled === prev, before.stf);
      const histAfter = await page.evaluate(() => window.__astrolabStore.getActiveDoc().history_index);
      assert.equal(bakeCalls, 0);
      assert.equal(histAfter, before.hist);
      await page.unroute("**/api/documents/*/stf/apply");
      console.log("  [PASS] S04 Command palette STF routes to non-destructive preview");
    }

    // S05: Meta+k -> 曝光 opens GPU EV panel & focuses numeric spinbutton; step snap aligns 0.33 -> 0.35
    {
      await openPaletteAndRun(page, "曝光");
      await page.waitForFunction(
        () => Boolean(document.getElementById("gpu-display-details")?.open) && document.activeElement?.id === "gpu-sl-ev-num"
      );
      const evNum = page.locator("#gpu-sl-ev-num");
      await evNum.fill("0.33");
      await evNum.press("Enter");
      assert.equal(Number(await page.locator("#gpu-sl-ev").inputValue()), 0.35);
      assert.equal(Number(await evNum.inputValue()), 0.35);
      console.log("  [PASS] S05 Command palette '曝光' opens/focuses GPU EV & enforces step alignment");
    }

    // S07: Out-of-order stale STF A (0.320) + edit B (0.420) -> immediate Bake flushes B (0.420) BEFORE /stf/apply & disables bake
    {
      await page.locator("#stf-manual-details summary").click();
      await page.locator("#stf-sl-midtones-num").waitFor({ state: "visible" });
      const events = [];
      let stfCallIdx = 0;
      const sentMidtones = [];

      const onResp = (res) => {
        const u = res.url();
        if (u.endsWith("/stf")) events.push("stf:response");
        else if (u.endsWith("/stf/apply")) events.push("bake:response");
      };
      page.on("response", onResp);
      await page.route("**/api/documents/*/stf", async (route) => {
        stfCallIdx += 1;
        const callNo = stfCallIdx;
        const body = route.request().postDataJSON();
        sentMidtones.push(body?.stf_params?.midtones?.[0]);
        events.push(`stf:req:${callNo}`);
        // First request stays in flight while user types the second value
        await new Promise((r) => setTimeout(r, callNo === 1 ? 260 : 60));
        await route.continue();
      });
      await page.route("**/api/documents/*/stf/apply", async (route) => {
        events.push("bake:request");
        await route.continue();
      });

      const stfNum = page.locator("#stf-sl-midtones-num");
      await stfNum.fill("0.320");
      await page.waitForTimeout(240); // req #1 (0.320) is now in flight
      await stfNum.fill("0.420");
      page.once("dialog", (d) => d.accept());
      await page.click("#btn-view-menu");
      await page.click("#btn-stf-bake");
      await page.waitForFunction(() => window.__astrolabStore.operation.kind === "stf_bake");
      page.off("response", onResp);

      const lastMidtone = sentMidtones[sentMidtones.length - 1];
      assert.ok(Math.abs(Number(lastMidtone) - 0.42) < 1e-6, `expected latest STF 0.42 before bake, got ${JSON.stringify(sentMidtones)}`);
      const bakeReqIdx = events.indexOf("bake:request");
      const lastStfRespIdx = events.lastIndexOf("stf:response");
      assert.ok(lastStfRespIdx >= 0 && bakeReqIdx > lastStfRespIdx, `expected all STF responses before bake: ${JSON.stringify(events)}`);
      assert.equal(await page.locator("#btn-stf-bake").isDisabled(), true);

      await page.unroute("**/api/documents/*/stf");
      await page.unroute("**/api/documents/*/stf/apply");
      await page.evaluate(() => {
        document.getElementById("stf-manual-details").open = false;
        document.getElementById("gpu-display-details").open = false;
      });
      console.log("  [PASS] S07 Rapid double STF edit + immediate Bake flushes latest 0.420 & disables Bake");
    }

    // S08: Live preview works first, then delayed second preview is invalidated even after Image decode
    {
      await openPaletteAndRun(page, "linear_dehaze");
      await page.locator("#sch-live-preview").waitFor({ state: "visible" });
      let previewDelayMs = 0;
      await page.route("**/api/processes/preview", async (route) => {
        if (previewDelayMs > 0) await new Promise((r) => setTimeout(r, previewDelayMs));
        await route.fulfill({
          status: 200,
          contentType: "image/png",
          body: Buffer.from(TINY_PNG_B64, "base64"),
        }).catch(() => {});
      });

      // Step 1: Verify preview positively renders when enabled
      await page.check("#sch-live-preview");
      await page.waitForFunction(
        () => Boolean(window.__astrolabViewport?.livePreviewImg) && !document.getElementById("live-preview-badge")?.classList.contains("hidden")
      );

      // Step 2: Slow second request, uncheck before response, wait past response + Image decode
      previewDelayMs = 280;
      const strengthNum = page.locator("#sch-linear_dehaze-strength-num");
      const curStr = Number(await strengthNum.inputValue());
      await strengthNum.fill(curStr > 0.5 ? "0.30" : "0.80");
      await page.waitForTimeout(180);
      await page.uncheck("#sch-live-preview");
      await page.waitForTimeout(350);

      const previewState = await page.evaluate(() => ({
        img: Boolean(window.__astrolabViewport?.livePreviewImg),
        url: window.__astrolabViewport?.livePreviewUrl,
        badgeHidden: document.getElementById("live-preview-badge")?.classList.contains("hidden"),
      }));
      assert.equal(previewState.img, false);
      assert.equal(previewState.url, null);
      assert.equal(previewState.badgeHidden, true);
      await page.unroute("**/api/processes/preview");
      console.log("  [PASS] S08 Live preview positive render & stale decode invalidation");
    }

    // S09, S17, S19, S20(doc lock) & S10: Job lock, safe ONNX search, cancel 500 retry, cancel 200 success
    {
      let submitCount = 0;
      let masCalls = 0;
      let cancelUrl = "";
      let failCancel500 = false;
      let jobCancelled = false;
      let gateResolve;
      const gatePromise = new Promise((r) => { gateResolve = r; });

      await page.route("**/api/jobs/submit", async (route) => {
        submitCount += 1;
        await route.fulfill({ status: 200, json: { job_id: "job-skydive-910", status: "queued" } });
      });
      await page.route("**/api/jobs/job-skydive-910/events", async (route) => {
        const evName = jobCancelled ? "cancelled" : "progress";
        const snap = jobCancelled
          ? { job_id: "job-skydive-910", status: "cancelled", progress: 0.45, stage: "已取消", message: "任务已取消" }
          : { job_id: "job-skydive-910", status: "running", progress: 0.45, stage: "处理中", message: "处理中" };
        await route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          body: `retry: 100\nevent: ${evName}\ndata: ${JSON.stringify(snap)}\n\n`,
        });
      });
      await page.route("**/api/jobs/job-skydive-910", async (route) => {
        const snap = jobCancelled
          ? { job_id: "job-skydive-910", status: "cancelled", progress: 0.45, stage: "已取消", message: "任务已取消" }
          : { job_id: "job-skydive-910", status: "running", progress: 0.45, stage: "处理中", message: "处理中" };
        await route.fulfill({ status: 200, json: snap });
      });
      await page.route("**/api/jobs/job-skydive-910/cancel", async (route) => {
        if (failCancel500) {
          return route.fulfill({ status: 500, json: { detail: "模拟取消接口失败" } });
        }
        cancelUrl = route.request().url();
        jobCancelled = true;
        gateResolve();
        await route.fulfill({ status: 200, json: { ok: true, status: "cancelled" } });
      });
      await page.route("**/api/processes/mas", async (route) => {
        masCalls += 1;
        await route.continue();
      });

      await openPaletteAndRun(page, "ai_onnx");
      await page.locator("#btn-run-ai").waitFor({ state: "visible" });
      await page.click("#btn-run-ai");
      await page.locator("#job-progress-bar").waitFor({ state: "visible" });

      // S17: Searching 'ONNX' while AI job is running does NOT match cancel command first
      await page.keyboard.press("Meta+k");
      const palIn = page.getByRole("combobox", { name: "搜索命令" });
      await palIn.waitFor({ state: "visible" });
      await palIn.fill("ONNX");
      const topLabel = await page.locator("#cs-palette-list .cs-palette-item.active .cs-pi-label").innerText();
      assert.ok(topLabel.includes("ONNX") && !topLabel.includes("取消"), `unexpected top match for ONNX: ${topLabel}`);
      await palIn.press("Escape");
      console.log("  [PASS] S17 Searching 'ONNX' during active job does not rank cancel first");

      // S09 + S20: Concurrent HUD job blocked + synchronous MAS blocked on same active document
      const secondBlocked = await page.evaluate(async () => {
        try {
          const { api } = await import("/js/api.js?v=workflow-demo");
          await api.runWithJobHUD(() => api.submitJob({ kind: "process", op: "mas", doc_id: window.__astrolabStore.activeDocId }), "重叠任务");
          return false;
        } catch (err) {
          return Boolean(err?.busy);
        }
      });
      assert.equal(secondBlocked, true);
      assert.equal(submitCount, 1);

      await page.evaluate(() => document.activeElement?.blur());
      await page.keyboard.press("5");
      await page.locator("#btn-run-mas").waitFor({ state: "visible" });
      await page.click("#btn-run-mas");
      assert.equal(masCalls, 0);
      await page.unroute("**/api/processes/mas");
      console.log("  [PASS] S09 & S20 Single-job lock blocks both HUD and sync document writes");

      // S19: Cancel HTTP 500 recovers button state and reports error
      failCancel500 = true;
      allowExpectedHttpError = true;
      await page.click("#btn-job-cancel");
      await page.waitForFunction(() => document.getElementById("btn-job-cancel")?.textContent === "重试取消");
      allowExpectedHttpError = false;
      const errOp = await page.evaluate(() => ({
        phase: window.__astrolabStore.operation.phase,
        cancellable: window.__astrolabStore.operation.cancellable,
        error: window.__astrolabStore.operation.error,
        disabled: document.getElementById("btn-job-cancel")?.disabled,
      }));
      assert.equal(errOp.phase, "running");
      assert.equal(errOp.cancellable, true);
      assert.equal(errOp.disabled, false);
      assert.ok(Boolean(errOp.error));
      console.log("  [PASS] S19 Failed cancel (500) resets cancellable state for retry");

      // S10: Successful cancel uses exact HUD job ID and marks cancelled
      failCancel500 = false;
      const hudJobId = await page.locator("#btn-job-cancel").getAttribute("data-job-id");
      assert.equal(hudJobId, "job-skydive-910");
      await page.click("#btn-job-cancel");
      await gatePromise;
      assert.ok(cancelUrl.includes("/api/jobs/job-skydive-910/cancel"), `cancel URL: ${cancelUrl}`);
      await page.waitForFunction(() => window.__astrolabStore.operation.phase === "cancelled");

      await page.unroute("**/api/jobs/submit");
      await page.unroute("**/api/jobs/job-skydive-910/events");
      await page.unroute("**/api/jobs/job-skydive-910");
      await page.unroute("**/api/jobs/job-skydive-910/cancel");
      console.log("  [PASS] S10 Cancel button sends exact HUD job ID & marks cancelled");
    }

    // S11: HTTP 500 from mask API produces failure feedback only, never success toast
    {
      await openPaletteAndRun(page, "local_mask");
      await page.locator("#btn-apply-local-mask").waitFor({ state: "visible" });
      await page.route("**/api/processes/mask/local", async (route) => {
        await route.fulfill({ status: 500, json: { detail: "模拟蒙版服务内部错误" } });
      });
      allowExpectedHttpError = true;
      await page.click("#btn-apply-local-mask");
      await page.waitForFunction(() => window.__astrolabStore.operation.phase === "failed");
      allowExpectedHttpError = false;
      const toastsText = await page.locator("#toast-container").innerText();
      assert.ok(!toastsText.includes("分区遮罩已激活"), `unexpected success toast: ${toastsText}`);
      assert.equal(await page.locator("#operation-status").getAttribute("data-phase"), "failed");
      await page.unroute("**/api/processes/mask/local");
      console.log("  [PASS] S11 Mask HTTP 500 shows failure without false success");
    }

    // S18: Palette '保护星点' and '仅处理星点' create/invert real star masks cleanly
    {
      await openPaletteAndRun(page, "保护星点");
      await page.waitForFunction(() => Boolean(window.__astrolabStore.getActiveDoc()?.has_active_mask && window.__astrolabStore.getActiveDoc()?.mask_inverted));
      await openPaletteAndRun(page, "仅处理星点");
      await page.waitForFunction(() => Boolean(window.__astrolabStore.getActiveDoc()?.has_active_mask && !window.__astrolabStore.getActiveDoc()?.mask_inverted));
      await openPaletteAndRun(page, "关闭当前蒙版");
      await page.waitForFunction(() => !window.__astrolabStore.getActiveDoc()?.has_active_mask);
      console.log("  [PASS] S18 Palette star mask commands create/invert/detach real masks");
    }

    // S12: Switching from PSF probe mode to DBE disables PSF and adds DBE sample on click
    {
      let starProbeCalls = 0;
      await page.route("**/api/diagnostics/star-probe", async (route) => {
        starProbeCalls += 1;
        await route.continue();
      });
      await page.click("#btn-view-menu");
      await page.click("#btn-psf-probe");
      assert.equal(await page.evaluate(() => window.__astrolabStore.psfProbeMode), true);
      await openPaletteAndRun(page, "dbe");
      await page.locator("#dbe-count").waitFor({ state: "visible" });
      assert.equal(await page.evaluate(() => window.__astrolabStore.psfProbeMode), false);
      const box = await page.locator("#viewport-canvas").boundingBox();
      await page.mouse.click(box.x + box.width * 0.45, box.y + box.height * 0.45);
      const samples = await page.evaluate(() => window.__astrolabStore.dbeSamples.length);
      assert.ok(samples >= 1, `expected >= 1 DBE sample, got ${samples}`);
      assert.equal(starProbeCalls, 0);
      await page.unroute("**/api/diagnostics/star-probe");
      console.log("  [PASS] S12 PSF -> DBE mutual exclusion");
    }

    // S13: RAW redecode confirm triggers & preserves history even when undone to history_index === 0
    {
      // Undo back to step 0 so history_index === 0 while history.length > 1
      let safety = 0;
      while ((await page.evaluate(() => window.__astrolabStore.getActiveDoc().history_index)) > 0 && safety < 10) {
        safety += 1;
        const curIdx = await page.evaluate(() => window.__astrolabStore.getActiveDoc().history_index);
        await page.click("#btn-undo");
        await page.waitForFunction((prev) => window.__astrolabStore.getActiveDoc().history_index < prev, curIdx);
      }
      await page.evaluate(() => {
        window.__astrolabStore.dbeSamples = [];
      });
      let rawCalls = 0;
      await page.route("**/api/documents/*/raw-mode", async (route) => {
        rawCalls += 1;
        await route.continue();
      });
      await page.evaluate(() => window.__astrolabRefreshWorkspace(false));
      await page.click("#btn-toggle-right");
      await page.locator("#exif-card-details").waitFor({ state: "visible" });
      await page.locator("#exif-card-details summary").click();
      await page.locator('[data-raw-switch="photo_wb"]').waitFor({ state: "visible" });
      const beforeHist = await page.evaluate(() => ({
        idx: window.__astrolabStore.getActiveDoc().history_index,
        len: window.__astrolabStore.getActiveDoc().history.length,
      }));
      assert.ok(beforeHist.idx === 0 && beforeHist.len > 1, `expected undone redoable history: ${JSON.stringify(beforeHist)}`);
      let dialogSeen = false;
      page.once("dialog", (d) => {
        dialogSeen = true;
        d.dismiss();
      });
      await page.click('[data-raw-switch="photo_wb"]');
      await page.waitForTimeout(150);
      const afterHist = await page.evaluate(() => ({
        idx: window.__astrolabStore.getActiveDoc().history_index,
        len: window.__astrolabStore.getActiveDoc().history.length,
      }));
      assert.equal(dialogSeen, true);
      assert.equal(rawCalls, 0);
      assert.deepEqual(afterHist, beforeHist);
      await page.unroute("**/api/documents/*/raw-mode");
      await page.click("#btn-toggle-right");
      console.log("  [PASS] S13 RAW redecode confirm at history_index=0 preserves redoable history");
    }

    // S15 & S20(Guided persistence): Guided Mode 1280x800 & 1440x900 DPR 2 + persists across reload
    {
      await page.click("#btn-view-menu");
      await page.click("#btn-guided-mode");
      assert.equal(await page.evaluate(() => document.body.classList.contains("guided-mode")), true);

      for (const vp of [{ width: 1280, height: 800 }, { width: 1440, height: 900 }]) {
        await page.setViewportSize(vp);
        await page.waitForTimeout(120);
        const layout = await page.evaluate(() => {
          const overflow = (sel) => {
            const el = document.querySelector(sel);
            return el ? el.scrollWidth - el.clientWidth : 0;
          };
          const histRect = document.getElementById("hist-details")?.getBoundingClientRect();
          const railRect = document.getElementById("pipeline-rail")?.getBoundingClientRect();
          const cmdRect = document.getElementById("btn-command-palette")?.getBoundingClientRect();
          const expRect = document.getElementById("btn-export-modal")?.getBoundingClientRect();
          return {
            topbar: overflow(".topbar"),
            rail: overflow("#pipeline-rail"),
            probe: overflow(".probe-bar"),
            histClearOfRail: !histRect || !railRect || histRect.bottom <= railRect.top + 2,
            cmdVisible: Boolean(cmdRect && cmdRect.width > 0 && cmdRect.height > 0 && cmdRect.right <= window.innerWidth),
            expVisible: Boolean(expRect && expRect.width > 0 && expRect.height > 0 && expRect.right <= window.innerWidth),
          };
        });
        assert.ok(layout.topbar <= 1, `${vp.width} topbar overflow ${layout.topbar}`);
        assert.ok(layout.rail <= 1, `${vp.width} rail overflow ${layout.rail}`);
        assert.ok(layout.probe <= 1, `${vp.width} probe overflow ${layout.probe}`);
        assert.ok(layout.histClearOfRail, `${vp.width} hist overlaps rail`);
        assert.ok(layout.cmdVisible && layout.expVisible, `${vp.width} key topbar controls clipped`);
      }

      await page.reload({ waitUntil: "networkidle" });
      assert.equal(await page.evaluate(() => document.body.classList.contains("guided-mode")), true);
      console.log("  [PASS] S15 & S20 Guided Mode DPR 2 layout & reload persistence");
    }

    assert.deepEqual(problems, [], `unexpected runtime errors:\n${problems.join("\n")}`);
    console.log("Skydive Playwright gate: ALL PASSED (20/20)");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error("FAIL:", err);
  process.exit(1);
});
