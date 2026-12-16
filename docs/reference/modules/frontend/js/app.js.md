# AstroLab reference for `frontend/js/app.js`

[Function index](../../../README.md) · [Source file](../../../../../frontend/js/app.js)

## `isDocLockedByActiveJob`

```javascript
function isDocLockedByActiveJob(docId)
```

[Source](../../../../../frontend/js/app.js#L33-L38)

## `warnDocLocked`

```javascript
function warnDocLocked(actionLabel = "执行操作")
```

[Source](../../../../../frontend/js/app.js#L40-L51)

## `getStfQueue`

```javascript
function getStfQueue(docId)
```

[Source](../../../../../frontend/js/app.js#L53-L60)

## `resetStfQueue`

```javascript
function resetStfQueue(docId)
```

[Source](../../../../../frontend/js/app.js#L62-L70)

## `syncDocStfPayload`

```javascript
function syncDocStfPayload(docId, reqVer, payload)
```

[Source](../../../../../frontend/js/app.js#L72-L87)

## `snapToSliderStep`

```javascript
function snapToSliderStep(raw, min, max, step)
```

[Source](../../../../../frontend/js/app.js#L89-L98)

## `isTextEntryElement`

```javascript
function isTextEntryElement(el)
```

[Source](../../../../../frontend/js/app.js#L100-L110)

## `cancelLivePreview`

```javascript
function cancelLivePreview()
```

[Source](../../../../../frontend/js/app.js#L112-L123)

## `endTransientInteractions`

```javascript
function endTransientInteractions()
```

[Source](../../../../../frontend/js/app.js#L125-L131)

## `applyGuidedMode`

```javascript
function applyGuidedMode(on)
```

[Source](../../../../../frontend/js/app.js#L133-L145)

## `bindOperationStatusHud`

```javascript
function bindOperationStatusHud()
```

[Source](../../../../../frontend/js/app.js#L147-L163)

## `bindOperationStatusHud.applyOp`

```javascript
applyOp = (op)
```

[Source](../../../../../frontend/js/app.js#L148-L160)

## `flushPendingSTF`

```javascript
async function flushPendingSTF(targetDocId = store.activeDocId)
```

[Source](../../../../../frontend/js/app.js#L165-L184)

## `docSelectOptions`

```javascript
function docSelectOptions(allowNone = false)
```

[Source](../../../../../frontend/js/app.js#L200-L206)

## `sliderField`

```javascript
function sliderField(id, label, min, max, step, value, fmt = (v) => v)
```

[Source](../../../../../frontend/js/app.js#L208-L221)

## `bindSliderReadout`

```javascript
function bindSliderReadout(id, fmt = (v) => v)
```

[Source](../../../../../frontend/js/app.js#L223-L320)

## `bindSliderReadout.updateReadout`

```javascript
updateReadout = (num)
```

[Source](../../../../../frontend/js/app.js#L234-L236)

## `bindSliderReadout.commitNum`

```javascript
commitNum = (strict)
```

[Source](../../../../../frontend/js/app.js#L251-L295)

## `buildCurrentLocalMaskSpec`

```javascript
function buildCurrentLocalMaskSpec()
```

[Source](../../../../../frontend/js/app.js#L322-L353)

## `applyCurrentLocalMask`

```javascript
async function applyCurrentLocalMask(showOverlayOverride = null)
```

[Source](../../../../../frontend/js/app.js#L355-L390)

## `syncDocLocalMaskToStore`

```javascript
function syncDocLocalMaskToStore(doc)
```

[Source](../../../../../frontend/js/app.js#L392-L424)

## `refreshWorkspace`

```javascript
async function refreshWorkspace(fitIfNewDoc = false)
```

[Source](../../../../../frontend/js/app.js#L428-L495)

## `renderExifCard`

```javascript
function renderExifCard()
```

[Source](../../../../../frontend/js/app.js#L497-L613)

## `renderSnapshots`

```javascript
function renderSnapshots()
```

[Source](../../../../../frontend/js/app.js#L615-L699)

## `syncManualStfControls`

```javascript
function syncManualStfControls()
```

[Source](../../../../../frontend/js/app.js#L701-L745)

## `syncGpuAdjustControls`

```javascript
function syncGpuAdjustControls()
```

[Source](../../../../../frontend/js/app.js#L747-L773)

## `renderDbeSampleCount`

```javascript
function renderDbeSampleCount()
```

[Source](../../../../../frontend/js/app.js#L775-L782)

## `updateTopbarControls`

```javascript
function updateTopbarControls()
```

[Source](../../../../../frontend/js/app.js#L784-L896)

## `selectProcess`

```javascript
function selectProcess(pid)
```

[Source](../../../../../frontend/js/app.js#L898-L914)

## `renderPresetCards`

```javascript
function renderPresetCards()
```

[Source](../../../../../frontend/js/app.js#L916-L983)

## `renderStepGroup`

```javascript
function renderStepGroup(tab, stepList)
```

[Source](../../../../../frontend/js/app.js#L985-L1032)

## `renderWorkflowStepBar`

```javascript
function renderWorkflowStepBar()
```

[Source](../../../../../frontend/js/app.js#L1034-L1075)

## `currentPipelineStep`

```javascript
function currentPipelineStep()
```

[Source](../../../../../frontend/js/app.js#L1092-L1097)

## `renderPipelineRail`

```javascript
function renderPipelineRail()
```

[Source](../../../../../frontend/js/app.js#L1099-L1128)

## `renderPipelineRail.center`

```javascript
center = (b)
```

[Source](../../../../../frontend/js/app.js#L1115)

## `categoryForTool`

```javascript
function categoryForTool(pid)
```

[Source](../../../../../frontend/js/app.js#L1130-L1132)

## `syncSheetHeader`

```javascript
function syncSheetHeader()
```

> Sheet header: which pipeline step this is, a way to the alternatives, and the next step.

[Source](../../../../../frontend/js/app.js#L1135-L1159)

## `currentSheetMask`

```javascript
function currentSheetMask(doc)
```

[Source](../../../../../frontend/js/app.js#L1173-L1179)

## `syncSheetMaskBar`

```javascript
function syncSheetMaskBar()
```

[Source](../../../../../frontend/js/app.js#L1181-L1204)

## `runSheetMask`

```javascript
async function runSheetMask(task)
```

[Source](../../../../../frontend/js/app.js#L1206-L1234)

## `chooseSheetMask`

```javascript
function chooseSheetMask(id, invertOverride = null)
```

[Source](../../../../../frontend/js/app.js#L1236-L1283)

## `chooseSheetMask.queuedSheetMaskAction`

```javascript
queuedSheetMaskAction = ()
```

[Source](../../../../../frontend/js/app.js#L1238)

## `setSheetMaskOption`

```javascript
function setSheetMaskOption(option, value)
```

[Source](../../../../../frontend/js/app.js#L1285-L1296)

## `setSheetMaskOption.queuedSheetMaskAction`

```javascript
queuedSheetMaskAction = ()
```

[Source](../../../../../frontend/js/app.js#L1287)

## `openAlternatives`

```javascript
function openAlternatives()
```

[Source](../../../../../frontend/js/app.js#L1298-L1306)

## `setSheetOpen`

```javascript
function setSheetOpen(open)
```

[Source](../../../../../frontend/js/app.js#L1308-L1310)

## `openPipelineStep`

```javascript
function openPipelineStep(id)
```

[Source](../../../../../frontend/js/app.js#L1312-L1331)

## `openToolFromAnywhere`

```javascript
function openToolFromAnywhere(pid)
```

[Source](../../../../../frontend/js/app.js#L1333-L1345)

## `setLibraryOpen`

```javascript
function setLibraryOpen(open)
```

[Source](../../../../../frontend/js/app.js#L1347-L1361)

## `setFocusMode`

```javascript
function setFocusMode(on)
```

[Source](../../../../../frontend/js/app.js#L1363-L1380)

## `syncShellMetrics`

```javascript
function syncShellMetrics()
```

[Source](../../../../../frontend/js/app.js#L1382-L1392)

## `paletteCommands`

```javascript
function paletteCommands()
```

[Source](../../../../../frontend/js/app.js#L1394-L1508)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1403) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1415-L1422) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.click`

```javascript
click = (id)
```

[Source](../../../../../frontend/js/app.js#L1427)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1436) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1437) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1438) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1439) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1452-L1461) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.enabled`

```javascript
enabled: ()
```

[Source](../../../../../frontend/js/app.js#L1472)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1474) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.enabled`

```javascript
enabled: ()
```

[Source](../../../../../frontend/js/app.js#L1481-L1484)

## `paletteCommands.enabled`

```javascript
enabled: ()
```

[Source](../../../../../frontend/js/app.js#L1493-L1496)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1500) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1501) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1502) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1503) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1504) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1505) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `resolveDynamicPaletteCommands`

```javascript
function resolveDynamicPaletteCommands(query)
```

[Source](../../../../../frontend/js/app.js#L1510-L1597)

## `resolveDynamicPaletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1526-L1544) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `resolveDynamicPaletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1560-L1570) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `resolveDynamicPaletteCommands.run`

```javascript
run: async ()
```

[Source](../../../../../frontend/js/app.js#L1585-L1593) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `initGlobalShortcuts`

```javascript
function initGlobalShortcuts()
```

[Source](../../../../../frontend/js/app.js#L1599-L1730)

## `initCanvasShell`

```javascript
function initCanvasShell()
```

[Source](../../../../../frontend/js/app.js#L1732-L1770)

## `initCanvasShell.onRun`

```javascript
onRun: (cmd)
```

[Source](../../../../../frontend/js/app.js#L1736)

## `applyWorkspaceTab`

```javascript
function applyWorkspaceTab(tab, persist = true)
```

[Source](../../../../../frontend/js/app.js#L1772-L1806)

## `openQualityModal`

```javascript
async function openQualityModal(docId)
```

[Source](../../../../../frontend/js/app.js#L1808-L1864)

## `selectWorkspaceDocument`

```javascript
async function selectWorkspaceDocument(id)
```

[Source](../../../../../frontend/js/app.js#L1866-L1875)

## `closeWorkspaceDocument`

```javascript
async function closeWorkspaceDocument(id)
```

[Source](../../../../../frontend/js/app.js#L1877-L1886)

## `renderCanvasDocTabs`

```javascript
function renderCanvasDocTabs()
```

[Source](../../../../../frontend/js/app.js#L1888-L1932)

## `renderDocuments`

```javascript
function renderDocuments()
```

[Source](../../../../../frontend/js/app.js#L1934-L1938)

## `renderReviewImages`

```javascript
function renderReviewImages()
```

[Source](../../../../../frontend/js/app.js#L1940-L1971)

## `initReviewImages`

```javascript
function initReviewImages()
```

[Source](../../../../../frontend/js/app.js#L1973-L1996)

## `openEditStepModal`

```javascript
function openEditStepModal(doc, entry)
```

[Source](../../../../../frontend/js/app.js#L1998-L2061)

## `renderHistory`

```javascript
function renderHistory()
```

[Source](../../../../../frontend/js/app.js#L2063-L2141)

## `renderProcessExplorer`

```javascript
function renderProcessExplorer(resetScroll = false)
```

[Source](../../../../../frontend/js/app.js#L2143-L2247)

## `renderProcessExplorer.renderItems`

```javascript
renderItems = (section, title, items)
```

[Source](../../../../../frontend/js/app.js#L2175-L2213)

## `initProcessLibrary`

```javascript
function initProcessLibrary()
```

[Source](../../../../../frontend/js/app.js#L2249-L2286)

## `execProcess`

```javascript
async function execProcess(btnEl, endpoint, payload, postCb)
```

[Source](../../../../../frontend/js/app.js#L2288-L2327)

## `roiSelectorBlock`

```javascript
function roiSelectorBlock()
```

[Source](../../../../../frontend/js/app.js#L2329-L2342)

## `bindRoiButtons`

```javascript
function bindRoiButtons()
```

[Source](../../../../../frontend/js/app.js#L2344-L2358)

## `renderInspector`

```javascript
function renderInspector()
```

[Source](../../../../../frontend/js/app.js#L2360-L5045)

## `renderInspector.drawSpfcChart`

```javascript
drawSpfcChart = (info)
```

[Source](../../../../../frontend/js/app.js#L2688-L2723)

## `renderInspector.drawSpfcChart.sx`

```javascript
sx = (v)
```

[Source](../../../../../frontend/js/app.js#L2709)

## `renderInspector.drawSpfcChart.sy`

```javascript
sy = (v)
```

[Source](../../../../../frontend/js/app.js#L2710)

## `renderInspector.refreshDbStats`

```javascript
refreshDbStats = async ()
```

[Source](../../../../../frontend/js/app.js#L3487-L3493)

## `renderInspector.parsePair`

```javascript
parsePair = (txt)
```

[Source](../../../../../frontend/js/app.js#L4202-L4207)

## `renderInspector.setSliderVal`

```javascript
setSliderVal = (id, val)
```

[Source](../../../../../frontend/js/app.js#L4797-L4808)

## `renderInspector.renderCondSliders`

```javascript
renderCondSliders = (p)
```

[Source](../../../../../frontend/js/app.js#L4809-L4828)

## `renderInspector.readCondVecFromUi`

```javascript
readCondVecFromUi = ()
```

[Source](../../../../../frontend/js/app.js#L4829-L4838)

## `renderInspector.applyProfileToUi`

```javascript
applyProfileToUi = (profKey)
```

[Source](../../../../../frontend/js/app.js#L4853-L4875)

## `renderInspector.refreshAiStatus`

```javascript
refreshAiStatus = async ()
```

[Source](../../../../../frontend/js/app.js#L4880-L4927)

## `renderSchemaInspector`

```javascript
function renderSchemaInspector(spec, titleEl, body, doc)
```

[Source](../../../../../frontend/js/app.js#L5047-L5209)

## `renderSchemaInspector.readParams`

```javascript
readParams = ()
```

[Source](../../../../../frontend/js/app.js#L5095-L5106)

## `renderSchemaInspector.triggerPreview`

```javascript
triggerPreview = ()
```

[Source](../../../../../frontend/js/app.js#L5108-L5139)

## `initWorkflowDemo`

```javascript
function initWorkflowDemo()
```

[Source](../../../../../frontend/js/app.js#L5211-L5296)

## `initWorkflowDemo.showStep`

```javascript
showStep = (index)
```

[Source](../../../../../frontend/js/app.js#L5226-L5241)

## `initWorkflowDemo.loadDemo`

```javascript
loadDemo = async ()
```

[Source](../../../../../frontend/js/app.js#L5278-L5294)

## `handleFileUploads`

```javascript
async function handleFileUploads(files)
```

[Source](../../../../../frontend/js/app.js#L5298-L5310)

## `initWorkflowAndRecipes`

```javascript
function initWorkflowAndRecipes()
```

[Source](../../../../../frontend/js/app.js#L5312-L5654)

## `setWorkbenchDock`

```javascript
function setWorkbenchDock(side, open)
```

[Source](../../../../../frontend/js/app.js#L5656-L5679)

## `showDbeCanvas`

```javascript
function showDbeCanvas()
```

[Source](../../../../../frontend/js/app.js#L5681-L5684)

## `selectReviewTab`

```javascript
function selectReviewTab(name)
```

[Source](../../../../../frontend/js/app.js#L5686-L5695)

## `bindTabKeys`

```javascript
function bindTabKeys(tablist)
```

[Source](../../../../../frontend/js/app.js#L5697-L5709)

## `bindToolbarMenu`

```javascript
function bindToolbarMenu(triggerId)
```

[Source](../../../../../frontend/js/app.js#L5711-L5736)

## `bindToolbarMenu.setOpen`

```javascript
setOpen = (open)
```

[Source](../../../../../frontend/js/app.js#L5714-L5717)

## `initTopbarAndShortcuts`

```javascript
function initTopbarAndShortcuts()
```

[Source](../../../../../frontend/js/app.js#L5738-L6238)

## `initTopbarAndShortcuts.pushManualStf`

```javascript
pushManualStf = ()
```

> Zero-round-trip 60+ FPS WebGL2 STF slider evaluation + background debounced state sync

[Source](../../../../../frontend/js/app.js#L5999-L6063)

## `initTopbarAndShortcuts.pushGpuAdjust`

```javascript
pushGpuAdjust = ()
```

> WebGL2 Real-Time Display Adjustments (EV / WB Temp / Tint / Contrast)

[Source](../../../../../frontend/js/app.js#L6082-L6097)

## `initTopbarAndShortcuts.updateExportControls`

```javascript
updateExportControls = ()
```

[Source](../../../../../frontend/js/app.js#L6172-L6179)

## `initTopbarAndShortcuts.closeExport`

```javascript
closeExport = ()
```

[Source](../../../../../frontend/js/app.js#L6180-L6183)

## `bootstrap`

```javascript
async function bootstrap()
```

[Source](../../../../../frontend/js/app.js#L6240-L6433)

## `bootstrap.window.__astrolabRefreshWorkspace`

```javascript
window.__astrolabRefreshWorkspace = async (fit = false, focusDocId = null)
```

[Source](../../../../../frontend/js/app.js#L6363-L6373)

## `bootstrap.window.__astrolabDispatchCommand`

```javascript
window.__astrolabDispatchCommand = (action)
```

[Source](../../../../../frontend/js/app.js#L6374-L6396)

## `bootstrap.window.__astrolabDispatchCommand."save-project"`

```javascript
"save-project": ()
```

[Source](../../../../../frontend/js/app.js#L6383)

## `bootstrap.window.__astrolabDispatchCommand.export`

```javascript
export: ()
```

[Source](../../../../../frontend/js/app.js#L6384) · [Call site in test_delivery_regressions.py](../../../../../backend/tests/test_delivery_regressions.py#L89)

## `bootstrap.window.__astrolabDispatchCommand.undo`

```javascript
undo: ()
```

[Source](../../../../../frontend/js/app.js#L6385) · [Call site in test_v55.py](../../../../../backend/tests/test_v55.py#L123)

## `bootstrap.window.__astrolabDispatchCommand.redo`

```javascript
redo: ()
```

[Source](../../../../../frontend/js/app.js#L6386)

## `bootstrap.window.__astrolabDispatchCommand."command-palette"`

```javascript
"command-palette": ()
```

[Source](../../../../../frontend/js/app.js#L6387)

## `bootstrap.window.__astrolabDispatchCommand."zoom-fit"`

```javascript
"zoom-fit": ()
```

[Source](../../../../../frontend/js/app.js#L6388)

## `bootstrap.window.__astrolabDispatchCommand."zoom-100"`

```javascript
"zoom-100": ()
```

[Source](../../../../../frontend/js/app.js#L6389)

## `bootstrap.window.__astrolabDispatchCommand."toggle-stf"`

```javascript
"toggle-stf": ()
```

[Source](../../../../../frontend/js/app.js#L6390)

## `bootstrap.window.__astrolabDispatchCommand."toggle-guided-mode"`

```javascript
"toggle-guided-mode": ()
```

[Source](../../../../../frontend/js/app.js#L6391)

## `bootstrap.window.__astrolabDispatchCommand."cancel-job"`

```javascript
"cancel-job": ()
```

[Source](../../../../../frontend/js/app.js#L6392)
