# AstroLab reference for `frontend/js/app.js`

[Function index](../../../README.md) · [Source file](../../../../../frontend/js/app.js)

## `isDocLockedByActiveJob`

```javascript
function isDocLockedByActiveJob(docId)
```

[Source](../../../../../frontend/js/app.js#L34-L39)

## `warnDocLocked`

```javascript
function warnDocLocked(actionLabel = "执行操作")
```

[Source](../../../../../frontend/js/app.js#L41-L52)

## `getStfQueue`

```javascript
function getStfQueue(docId)
```

[Source](../../../../../frontend/js/app.js#L54-L61)

## `resetStfQueue`

```javascript
function resetStfQueue(docId)
```

[Source](../../../../../frontend/js/app.js#L63-L71)

## `syncDocStfPayload`

```javascript
function syncDocStfPayload(docId, reqVer, payload)
```

[Source](../../../../../frontend/js/app.js#L73-L88)

## `snapToSliderStep`

```javascript
function snapToSliderStep(raw, min, max, step)
```

[Source](../../../../../frontend/js/app.js#L90-L99)

## `isTextEntryElement`

```javascript
function isTextEntryElement(el)
```

[Source](../../../../../frontend/js/app.js#L101-L111)

## `cancelLivePreview`

```javascript
function cancelLivePreview()
```

[Source](../../../../../frontend/js/app.js#L113-L124)

## `endTransientInteractions`

```javascript
function endTransientInteractions()
```

[Source](../../../../../frontend/js/app.js#L126-L132)

## `applyGuidedMode`

```javascript
function applyGuidedMode(on)
```

[Source](../../../../../frontend/js/app.js#L134-L146)

## `bindOperationStatusHud`

```javascript
function bindOperationStatusHud()
```

[Source](../../../../../frontend/js/app.js#L148-L164)

## `bindOperationStatusHud.applyOp`

```javascript
applyOp = (op)
```

[Source](../../../../../frontend/js/app.js#L149-L161)

## `flushPendingSTF`

```javascript
async function flushPendingSTF(targetDocId = store.activeDocId)
```

[Source](../../../../../frontend/js/app.js#L166-L185)

## `docSelectOptions`

```javascript
function docSelectOptions(allowNone = false)
```

[Source](../../../../../frontend/js/app.js#L201-L207)

## `sliderField`

```javascript
function sliderField(id, label, min, max, step, value, fmt = (v) => v)
```

[Source](../../../../../frontend/js/app.js#L209-L222)

## `bindSliderReadout`

```javascript
function bindSliderReadout(id, fmt = (v) => v)
```

[Source](../../../../../frontend/js/app.js#L224-L321)

## `bindSliderReadout.updateReadout`

```javascript
updateReadout = (num)
```

[Source](../../../../../frontend/js/app.js#L235-L237)

## `bindSliderReadout.commitNum`

```javascript
commitNum = (strict)
```

[Source](../../../../../frontend/js/app.js#L252-L296)

## `buildCurrentLocalMaskSpec`

```javascript
function buildCurrentLocalMaskSpec()
```

[Source](../../../../../frontend/js/app.js#L323-L354)

## `applyCurrentLocalMask`

```javascript
async function applyCurrentLocalMask(showOverlayOverride = null)
```

[Source](../../../../../frontend/js/app.js#L356-L391)

## `syncDocLocalMaskToStore`

```javascript
function syncDocLocalMaskToStore(doc)
```

[Source](../../../../../frontend/js/app.js#L393-L425)

## `refreshWorkspace`

```javascript
async function refreshWorkspace(fitIfNewDoc = false)
```

[Source](../../../../../frontend/js/app.js#L429-L496)

## `renderExifCard`

```javascript
function renderExifCard()
```

[Source](../../../../../frontend/js/app.js#L498-L614)

## `renderSnapshots`

```javascript
function renderSnapshots()
```

[Source](../../../../../frontend/js/app.js#L616-L700)

## `syncManualStfControls`

```javascript
function syncManualStfControls()
```

[Source](../../../../../frontend/js/app.js#L702-L746)

## `syncGpuAdjustControls`

```javascript
function syncGpuAdjustControls()
```

[Source](../../../../../frontend/js/app.js#L748-L774)

## `renderDbeSampleCount`

```javascript
function renderDbeSampleCount()
```

[Source](../../../../../frontend/js/app.js#L776-L783)

## `updateTopbarControls`

```javascript
function updateTopbarControls()
```

[Source](../../../../../frontend/js/app.js#L785-L897)

## `selectProcess`

```javascript
function selectProcess(pid)
```

[Source](../../../../../frontend/js/app.js#L899-L915)

## `renderPresetCards`

```javascript
function renderPresetCards()
```

[Source](../../../../../frontend/js/app.js#L917-L984)

## `renderStepGroup`

```javascript
function renderStepGroup(tab, stepList)
```

[Source](../../../../../frontend/js/app.js#L986-L1033)

## `renderWorkflowStepBar`

```javascript
function renderWorkflowStepBar()
```

[Source](../../../../../frontend/js/app.js#L1035-L1076)

## `currentPipelineStep`

```javascript
function currentPipelineStep()
```

[Source](../../../../../frontend/js/app.js#L1093-L1098)

## `renderPipelineRail`

```javascript
function renderPipelineRail()
```

[Source](../../../../../frontend/js/app.js#L1100-L1129)

## `renderPipelineRail.center`

```javascript
center = (b)
```

[Source](../../../../../frontend/js/app.js#L1116)

## `categoryForTool`

```javascript
function categoryForTool(pid)
```

[Source](../../../../../frontend/js/app.js#L1131-L1133)

## `syncSheetHeader`

```javascript
function syncSheetHeader()
```

> Sheet header: which pipeline step this is, a way to the alternatives, and the next step.

[Source](../../../../../frontend/js/app.js#L1136-L1160)

## `currentSheetMask`

```javascript
function currentSheetMask(doc)
```

[Source](../../../../../frontend/js/app.js#L1174-L1180)

## `syncSheetMaskBar`

```javascript
function syncSheetMaskBar()
```

[Source](../../../../../frontend/js/app.js#L1182-L1205)

## `runSheetMask`

```javascript
async function runSheetMask(task)
```

[Source](../../../../../frontend/js/app.js#L1207-L1235)

## `chooseSheetMask`

```javascript
function chooseSheetMask(id, invertOverride = null)
```

[Source](../../../../../frontend/js/app.js#L1237-L1284)

## `chooseSheetMask.queuedSheetMaskAction`

```javascript
queuedSheetMaskAction = ()
```

[Source](../../../../../frontend/js/app.js#L1239)

## `setSheetMaskOption`

```javascript
function setSheetMaskOption(option, value)
```

[Source](../../../../../frontend/js/app.js#L1286-L1297)

## `setSheetMaskOption.queuedSheetMaskAction`

```javascript
queuedSheetMaskAction = ()
```

[Source](../../../../../frontend/js/app.js#L1288)

## `openAlternatives`

```javascript
function openAlternatives()
```

[Source](../../../../../frontend/js/app.js#L1299-L1307)

## `setSheetOpen`

```javascript
function setSheetOpen(open)
```

[Source](../../../../../frontend/js/app.js#L1309-L1311)

## `openPipelineStep`

```javascript
function openPipelineStep(id)
```

[Source](../../../../../frontend/js/app.js#L1313-L1332)

## `openToolFromAnywhere`

```javascript
function openToolFromAnywhere(pid)
```

[Source](../../../../../frontend/js/app.js#L1334-L1346)

## `setLibraryOpen`

```javascript
function setLibraryOpen(open)
```

[Source](../../../../../frontend/js/app.js#L1348-L1362)

## `setFocusMode`

```javascript
function setFocusMode(on)
```

[Source](../../../../../frontend/js/app.js#L1364-L1381)

## `syncShellMetrics`

```javascript
function syncShellMetrics()
```

[Source](../../../../../frontend/js/app.js#L1383-L1393)

## `paletteCommands`

```javascript
function paletteCommands()
```

[Source](../../../../../frontend/js/app.js#L1395-L1509)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1404) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1416-L1423) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.click`

```javascript
click = (id)
```

[Source](../../../../../frontend/js/app.js#L1428)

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

[Source](../../../../../frontend/js/app.js#L1440) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1453-L1462) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.enabled`

```javascript
enabled: ()
```

[Source](../../../../../frontend/js/app.js#L1473)

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1475) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `paletteCommands.enabled`

```javascript
enabled: ()
```

[Source](../../../../../frontend/js/app.js#L1482-L1485)

## `paletteCommands.enabled`

```javascript
enabled: ()
```

[Source](../../../../../frontend/js/app.js#L1494-L1497)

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

## `paletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1506) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `resolveDynamicPaletteCommands`

```javascript
function resolveDynamicPaletteCommands(query)
```

[Source](../../../../../frontend/js/app.js#L1511-L1598)

## `resolveDynamicPaletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1527-L1545) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `resolveDynamicPaletteCommands.run`

```javascript
run: ()
```

[Source](../../../../../frontend/js/app.js#L1561-L1571) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `resolveDynamicPaletteCommands.run`

```javascript
run: async ()
```

[Source](../../../../../frontend/js/app.js#L1586-L1594) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `initGlobalShortcuts`

```javascript
function initGlobalShortcuts()
```

[Source](../../../../../frontend/js/app.js#L1600-L1765)

## `initCanvasShell`

```javascript
function initCanvasShell()
```

[Source](../../../../../frontend/js/app.js#L1767-L1805)

## `initCanvasShell.onRun`

```javascript
onRun: (cmd)
```

[Source](../../../../../frontend/js/app.js#L1771)

## `applyWorkspaceTab`

```javascript
function applyWorkspaceTab(tab, persist = true)
```

[Source](../../../../../frontend/js/app.js#L1807-L1841)

## `openQualityModal`

```javascript
async function openQualityModal(docId)
```

[Source](../../../../../frontend/js/app.js#L1843-L1899)

## `selectWorkspaceDocument`

```javascript
async function selectWorkspaceDocument(id)
```

[Source](../../../../../frontend/js/app.js#L1901-L1910)

## `closeWorkspaceDocument`

```javascript
async function closeWorkspaceDocument(id)
```

[Source](../../../../../frontend/js/app.js#L1912-L1921)

## `renderCanvasDocTabs`

```javascript
function renderCanvasDocTabs()
```

[Source](../../../../../frontend/js/app.js#L1923-L1967)

## `renderDocuments`

```javascript
function renderDocuments()
```

[Source](../../../../../frontend/js/app.js#L1969-L1973)

## `renderReviewImages`

```javascript
function renderReviewImages()
```

[Source](../../../../../frontend/js/app.js#L1975-L2006)

## `initReviewImages`

```javascript
function initReviewImages()
```

[Source](../../../../../frontend/js/app.js#L2008-L2031)

## `openEditStepModal`

```javascript
function openEditStepModal(doc, entry)
```

[Source](../../../../../frontend/js/app.js#L2033-L2096)

## `renderHistory`

```javascript
function renderHistory()
```

[Source](../../../../../frontend/js/app.js#L2098-L2176)

## `renderProcessExplorer`

```javascript
function renderProcessExplorer(resetScroll = false)
```

[Source](../../../../../frontend/js/app.js#L2178-L2282)

## `renderProcessExplorer.renderItems`

```javascript
renderItems = (section, title, items)
```

[Source](../../../../../frontend/js/app.js#L2210-L2248)

## `initProcessLibrary`

```javascript
function initProcessLibrary()
```

[Source](../../../../../frontend/js/app.js#L2284-L2321)

## `execProcess`

```javascript
async function execProcess(btnEl, endpoint, payload, postCb)
```

[Source](../../../../../frontend/js/app.js#L2323-L2362)

## `roiSelectorBlock`

```javascript
function roiSelectorBlock()
```

[Source](../../../../../frontend/js/app.js#L2364-L2377)

## `bindRoiButtons`

```javascript
function bindRoiButtons()
```

[Source](../../../../../frontend/js/app.js#L2379-L2393)

## `renderInspector`

```javascript
function renderInspector()
```

[Source](../../../../../frontend/js/app.js#L2395-L5100)

## `renderInspector.drawSpfcChart`

```javascript
drawSpfcChart = (info)
```

[Source](../../../../../frontend/js/app.js#L2723-L2758)

## `renderInspector.drawSpfcChart.sx`

```javascript
sx = (v)
```

[Source](../../../../../frontend/js/app.js#L2744)

## `renderInspector.drawSpfcChart.sy`

```javascript
sy = (v)
```

[Source](../../../../../frontend/js/app.js#L2745)

## `renderInspector.refreshDbStats`

```javascript
refreshDbStats = async ()
```

[Source](../../../../../frontend/js/app.js#L3522-L3528)

## `renderInspector.parsePair`

```javascript
parsePair = (txt)
```

[Source](../../../../../frontend/js/app.js#L4237-L4242)

## `renderInspector.setSliderVal`

```javascript
setSliderVal = (id, val)
```

[Source](../../../../../frontend/js/app.js#L4844-L4855)

## `renderInspector.renderCondSliders`

```javascript
renderCondSliders = (p)
```

[Source](../../../../../frontend/js/app.js#L4856-L4875)

## `renderInspector.readCondVecFromUi`

```javascript
readCondVecFromUi = ()
```

[Source](../../../../../frontend/js/app.js#L4876-L4885)

## `renderInspector.applyProfileToUi`

```javascript
applyProfileToUi = (profKey)
```

[Source](../../../../../frontend/js/app.js#L4900-L4927)

## `renderInspector.refreshAiStatus`

```javascript
refreshAiStatus = async ()
```

[Source](../../../../../frontend/js/app.js#L4932-L4979)

## `renderSchemaInspector`

```javascript
function renderSchemaInspector(spec, titleEl, body, doc)
```

[Source](../../../../../frontend/js/app.js#L5102-L5264)

## `renderSchemaInspector.readParams`

```javascript
readParams = ()
```

[Source](../../../../../frontend/js/app.js#L5150-L5161)

## `renderSchemaInspector.triggerPreview`

```javascript
triggerPreview = ()
```

[Source](../../../../../frontend/js/app.js#L5163-L5194)

## `initWorkflowDemo`

```javascript
function initWorkflowDemo()
```

[Source](../../../../../frontend/js/app.js#L5266-L5351)

## `initWorkflowDemo.showStep`

```javascript
showStep = (index)
```

[Source](../../../../../frontend/js/app.js#L5281-L5296)

## `initWorkflowDemo.loadDemo`

```javascript
loadDemo = async ()
```

[Source](../../../../../frontend/js/app.js#L5333-L5349)

## `handleFileUploads`

```javascript
async function handleFileUploads(files)
```

[Source](../../../../../frontend/js/app.js#L5353-L5365)

## `initWorkflowAndRecipes`

```javascript
function initWorkflowAndRecipes()
```

[Source](../../../../../frontend/js/app.js#L5367-L5725)

## `setWorkbenchDock`

```javascript
function setWorkbenchDock(side, open)
```

[Source](../../../../../frontend/js/app.js#L5727-L5750)

## `showDbeCanvas`

```javascript
function showDbeCanvas()
```

[Source](../../../../../frontend/js/app.js#L5752-L5755)

## `selectReviewTab`

```javascript
function selectReviewTab(name)
```

[Source](../../../../../frontend/js/app.js#L5757-L5766)

## `bindTabKeys`

```javascript
function bindTabKeys(tablist)
```

[Source](../../../../../frontend/js/app.js#L5768-L5780)

## `bindToolbarMenu`

```javascript
function bindToolbarMenu(triggerId)
```

[Source](../../../../../frontend/js/app.js#L5782-L5807)

## `bindToolbarMenu.setOpen`

```javascript
setOpen = (open)
```

[Source](../../../../../frontend/js/app.js#L5785-L5788)

## `initTopbarAndShortcuts`

```javascript
function initTopbarAndShortcuts()
```

[Source](../../../../../frontend/js/app.js#L5809-L6309)

## `initTopbarAndShortcuts.pushManualStf`

```javascript
pushManualStf = ()
```

> Zero-round-trip 60+ FPS WebGL2 STF slider evaluation + background debounced state sync

[Source](../../../../../frontend/js/app.js#L6070-L6134)

## `initTopbarAndShortcuts.pushGpuAdjust`

```javascript
pushGpuAdjust = ()
```

> WebGL2 Real-Time Display Adjustments (EV / WB Temp / Tint / Contrast)

[Source](../../../../../frontend/js/app.js#L6153-L6168)

## `initTopbarAndShortcuts.updateExportControls`

```javascript
updateExportControls = ()
```

[Source](../../../../../frontend/js/app.js#L6243-L6250)

## `initTopbarAndShortcuts.closeExport`

```javascript
closeExport = ()
```

[Source](../../../../../frontend/js/app.js#L6251-L6254)

## `bootstrap`

```javascript
async function bootstrap()
```

[Source](../../../../../frontend/js/app.js#L6311-L6509)

## `bootstrap.window.__astrolabRefreshWorkspace`

```javascript
window.__astrolabRefreshWorkspace = async (fit = false, focusDocId = null)
```

[Source](../../../../../frontend/js/app.js#L6435-L6448)

## `bootstrap.window.__astrolabDispatchCommand`

```javascript
window.__astrolabDispatchCommand = (action)
```

[Source](../../../../../frontend/js/app.js#L6449-L6471)

## `bootstrap.window.__astrolabDispatchCommand."save-project"`

```javascript
"save-project": ()
```

[Source](../../../../../frontend/js/app.js#L6458)

## `bootstrap.window.__astrolabDispatchCommand.export`

```javascript
export: ()
```

[Source](../../../../../frontend/js/app.js#L6459) · [Call site in test_delivery_regressions.py](../../../../../backend/tests/test_delivery_regressions.py#L89)

## `bootstrap.window.__astrolabDispatchCommand.undo`

```javascript
undo: ()
```

[Source](../../../../../frontend/js/app.js#L6460) · [Call site in test_v55.py](../../../../../backend/tests/test_v55.py#L123)

## `bootstrap.window.__astrolabDispatchCommand.redo`

```javascript
redo: ()
```

[Source](../../../../../frontend/js/app.js#L6461)

## `bootstrap.window.__astrolabDispatchCommand."command-palette"`

```javascript
"command-palette": ()
```

[Source](../../../../../frontend/js/app.js#L6462)

## `bootstrap.window.__astrolabDispatchCommand."zoom-fit"`

```javascript
"zoom-fit": ()
```

[Source](../../../../../frontend/js/app.js#L6463)

## `bootstrap.window.__astrolabDispatchCommand."zoom-100"`

```javascript
"zoom-100": ()
```

[Source](../../../../../frontend/js/app.js#L6464)

## `bootstrap.window.__astrolabDispatchCommand."toggle-stf"`

```javascript
"toggle-stf": ()
```

[Source](../../../../../frontend/js/app.js#L6465)

## `bootstrap.window.__astrolabDispatchCommand."toggle-guided-mode"`

```javascript
"toggle-guided-mode": ()
```

[Source](../../../../../frontend/js/app.js#L6466)

## `bootstrap.window.__astrolabDispatchCommand."cancel-job"`

```javascript
"cancel-job": ()
```

[Source](../../../../../frontend/js/app.js#L6467)
