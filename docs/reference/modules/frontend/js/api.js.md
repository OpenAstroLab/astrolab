# AstroLab reference for `frontend/js/api.js`

[Function index](../../../README.md) · [Source file](../../../../../frontend/js/api.js)

## `requestJSON`

```javascript
async function requestJSON(url, options = {})
```

[Source](../../../../../frontend/js/api.js#L4-L23)

## `listDocuments`

```javascript
listDocuments: ()
```

[Source](../../../../../frontend/js/api.js#L26)

## `uploadDocument`

```javascript
uploadDocument: (file, rawMode = "astro_linear")
```

[Source](../../../../../frontend/js/api.js#L28-L33)

## `switchRawMode`

```javascript
switchRawMode: (docId, rawMode)
```

[Source](../../../../../frontend/js/api.js#L35-L40)

## `createDemoDocument`

```javascript
createDemoDocument: (sample = "nebula")
```

[Source](../../../../../frontend/js/api.js#L42-L43)

## `getDocument`

```javascript
getDocument: (docId)
```

[Source](../../../../../frontend/js/api.js#L45)

## `getDocumentQuality`

```javascript
getDocumentQuality: (docId)
```

[Source](../../../../../frontend/js/api.js#L47)

## `getDocumentRecipe`

```javascript
getDocumentRecipe: (docId)
```

[Source](../../../../../frontend/js/api.js#L49)

## `getRecipe`

```javascript
getRecipe: (docId)
```

[Source](../../../../../frontend/js/api.js#L51)

## `deleteDocument`

```javascript
deleteDocument: (docId)
```

[Source](../../../../../frontend/js/api.js#L53-L54)

## `duplicateDocument`

```javascript
duplicateDocument: (docId)
```

[Source](../../../../../frontend/js/api.js#L56-L57)

## `undo`

```javascript
undo: (docId)
```

[Source](../../../../../frontend/js/api.js#L59-L60) · [Call site in test_v55.py](../../../../../backend/tests/test_v55.py#L123)

## `redo`

```javascript
redo: (docId)
```

[Source](../../../../../frontend/js/api.js#L62-L63)

## `jumpHistory`

```javascript
jumpHistory: (docId, idx)
```

[Source](../../../../../frontend/js/api.js#L65-L66)

## `toggleHistoryStep`

```javascript
toggleHistoryStep: (docId, idx)
```

[Source](../../../../../frontend/js/api.js#L68-L69)

## `editHistoryStep`

```javascript
editHistoryStep: (docId, idx, params)
```

[Source](../../../../../frontend/js/api.js#L71-L76)

## `deleteHistoryStep`

```javascript
deleteHistoryStep: (docId, idx)
```

[Source](../../../../../frontend/js/api.js#L78-L79)

## `getHistogram`

```javascript
getHistogram: (docId, xMin = 0, xMax = 1)
```

[Source](../../../../../frontend/js/api.js#L81-L82)

## `probePixel`

```javascript
probePixel: (docId, x, y)
```

[Source](../../../../../frontend/js/api.js#L84-L85)

## `updateSTF`

```javascript
updateSTF: (docId, payload)
```

[Source](../../../../../frontend/js/api.js#L87-L92)

## `bakeSTF`

```javascript
bakeSTF: (docId)
```

[Source](../../../../../frontend/js/api.js#L94-L95)

## `previewUrl`

```javascript
previewUrl: (docId, version = "current", nonce = Date.now())
```

[Source](../../../../../frontend/js/api.js#L97-L98)

## `exportUrl`

```javascript
exportUrl: (docId, fmt, applyStf, iccProfile = "srgb")
```

[Source](../../../../../frontend/js/api.js#L100-L101)

## `listSnapshots`

```javascript
listSnapshots: (docId)
```

[Source](../../../../../frontend/js/api.js#L105)

## `createSnapshot`

```javascript
createSnapshot: (docId, name, viewportAdjust = null)
```

[Source](../../../../../frontend/js/api.js#L107-L112)

## `restoreSnapshot`

```javascript
restoreSnapshot: (docId, snapId)
```

[Source](../../../../../frontend/js/api.js#L114-L117)

## `forkSnapshot`

```javascript
forkSnapshot: (docId, snapId)
```

[Source](../../../../../frontend/js/api.js#L119-L122)

## `deleteSnapshot`

```javascript
deleteSnapshot: (docId, snapId)
```

[Source](../../../../../frontend/js/api.js#L124-L127)

## `batchExportSnapshotsBlob`

```javascript
batchExportSnapshotsBlob: async (docId, payload)
```

[Source](../../../../../frontend/js/api.js#L129-L144)

## `submitJob`

```javascript
submitJob: (payload)
```

[Source](../../../../../frontend/js/api.js#L148-L153)

## `submitStackingUploadJob`

```javascript
submitStackingUploadJob: (formData)
```

[Source](../../../../../frontend/js/api.js#L155-L159)

## `getJob`

```javascript
getJob: (jobId)
```

[Source](../../../../../frontend/js/api.js#L161)

## `cancelJob`

```javascript
cancelJob: (jobId)
```

[Source](../../../../../frontend/js/api.js#L163-L166)

## `jobDownloadUrl`

```javascript
jobDownloadUrl: (jobId)
```

[Source](../../../../../frontend/js/api.js#L168)

## `watchJobSSE`

```javascript
watchJobSSE: (jobId, onUpdate)
```

[Source](../../../../../frontend/js/api.js#L170-L217)

## `watchJobSSE.finish`

```javascript
finish = (fn, arg)
```

[Source](../../../../../frontend/js/api.js#L174-L179)

## `watchJobSSE.handlePayload`

```javascript
handlePayload = (e)
```

[Source](../../../../../frontend/js/api.js#L181-L195)

## `watchJobSSE.es.onerror`

```javascript
es.onerror = async ()
```

[Source](../../../../../frontend/js/api.js#L200-L216)

## `runWithJobHUD`

```javascript
runWithJobHUD: async (submitFn, fallbackTitle = "后台任务", opts = {})
```

[Source](../../../../../frontend/js/api.js#L219-L385)

## `runWithJobHUD.syncHud`

```javascript
syncHud = (data)
```

[Source](../../../../../frontend/js/api.js#L289-L321)

## `runWithJobHUD.cancelBtn.onclick`

```javascript
cancelBtn.onclick = ()
```

[Source](../../../../../frontend/js/api.js#L328)

## `cancelActiveJob`

```javascript
cancelActiveJob: async ()
```

[Source](../../../../../frontend/js/api.js#L387-L429)

## `attachLocalMask`

```javascript
attachLocalMask: (docId, spec, inverted = false, showOverlay = true, enabled = true)
```

[Source](../../../../../frontend/js/api.js#L433-L444)

## `runProcess`

```javascript
runProcess: (endpoint, payload)
```

[Source](../../../../../frontend/js/api.js#L446-L451)

## `getCatalog`

```javascript
getCatalog: ()
```

[Source](../../../../../frontend/js/api.js#L453)

## `runGenericProcess`

```javascript
runGenericProcess: (docId, op, params)
```

[Source](../../../../../frontend/js/api.js#L455-L460)

## `previewGenericProcess`

```javascript
previewGenericProcess: async (docId, op, params, maxDim = 900, previewRoi = null, signal = null)
```

[Source](../../../../../frontend/js/api.js#L462-L474)

## `getDynamicPsf`

```javascript
getDynamicPsf: (docId)
```

[Source](../../../../../frontend/js/api.js#L476-L481)

## `runBenchmark`

```javascript
runBenchmark: ()
```

[Source](../../../../../frontend/js/api.js#L483)

## `blinkInspect`

```javascript
blinkInspect: (files)
```

[Source](../../../../../frontend/js/api.js#L485-L489)

## `getAstrometryCatalog`

```javascript
getAstrometryCatalog: ()
```

[Source](../../../../../frontend/js/api.js#L491)

## `solveAstrometry`

```javascript
solveAstrometry: (payload)
```

[Source](../../../../../frontend/js/api.js#L493-L498)

## `getAnnotations`

```javascript
getAnnotations: (docId, layers = null)
```

[Source](../../../../../frontend/js/api.js#L500-L510)

## `queryGaia`

```javascript
queryGaia: (docId, radiusDeg = 0.8)
```

[Source](../../../../../frontend/js/api.js#L512-L513)

## `getCatalogDbStats`

```javascript
getCatalogDbStats: ()
```

[Source](../../../../../frontend/js/api.js#L515)

## `importCatalogCsv`

```javascript
importCatalogCsv: (file, catalogName = "custom", kind = "stars")
```

[Source](../../../../../frontend/js/api.js#L517-L523)

## `clearCustomCatalog`

```javascript
clearCustomCatalog: (catalogName = "custom")
```

[Source](../../../../../frontend/js/api.js#L525-L526)

## `exportAnnotatedUrl`

```javascript
exportAnnotatedUrl: (docId, layers = null, nameplate = false)
```

[Source](../../../../../frontend/js/api.js#L528-L540)

## `stitchMosaicForm`

```javascript
stitchMosaicForm: (formData)
```

[Source](../../../../../frontend/js/api.js#L542-L543)

## `hdrCompose`

```javascript
hdrCompose: (payload)
```

[Source](../../../../../frontend/js/api.js#L545-L550)

## `hdrDemo`

```javascript
hdrDemo: ()
```

[Source](../../../../../frontend/js/api.js#L552)

## `cometAlign`

```javascript
cometAlign: (payload)
```

[Source](../../../../../frontend/js/api.js#L554-L559)

## `cometDemo`

```javascript
cometDemo: ()
```

[Source](../../../../../frontend/js/api.js#L561)

## `dynamicAlign`

```javascript
dynamicAlign: (payload)
```

[Source](../../../../../frontend/js/api.js#L563-L568)

## `measureDistance`

```javascript
measureDistance: (payload)
```

[Source](../../../../../frontend/js/api.js#L570-L575)

## `cacheStats`

```javascript
cacheStats: ()
```

[Source](../../../../../frontend/js/api.js#L577)

## `aberrationInspector`

```javascript
aberrationInspector: (docId, tileSize = 128)
```

[Source](../../../../../frontend/js/api.js#L579-L580)

## `tiltHeatmapUrl`

```javascript
tiltHeatmapUrl: (docId, nonce = Date.now())
```

[Source](../../../../../frontend/js/api.js#L582-L583)

## `smartAdvisor`

```javascript
smartAdvisor: (docId)
```

[Source](../../../../../frontend/js/api.js#L585)

## `aiStatus`

```javascript
aiStatus: ()
```

[Source](../../../../../frontend/js/api.js#L587)

## `aiUploadModel`

```javascript
aiUploadModel: (file)
```

[Source](../../../../../frontend/js/api.js#L589-L593)

## `aiDeleteModel`

```javascript
aiDeleteModel: (name)
```

[Source](../../../../../frontend/js/api.js#L595-L596)

## `aiRun`

```javascript
aiRun: (payload)
```

[Source](../../../../../frontend/js/api.js#L598-L603)

## `getAccelStatus`

```javascript
getAccelStatus: ()
```

[Source](../../../../../frontend/js/api.js#L605)

## `pickLocalPath`

```javascript
pickLocalPath: (mode = "file", prompt = "选择天文图像")
```

[Source](../../../../../frontend/js/api.js#L607-L612)

## `buildMacApp`

```javascript
buildMacApp: (outputDir = null)
```

[Source](../../../../../frontend/js/api.js#L614-L619)

## `blinkInspectLocal`

```javascript
blinkInspectLocal: (directory)
```

[Source](../../../../../frontend/js/api.js#L621-L626)

## `blinkTimelapseBlob`

```javascript
blinkTimelapseBlob: async (payload)
```

[Source](../../../../../frontend/js/api.js#L628-L639)

## `starAlign`

```javascript
starAlign: (payload)
```

[Source](../../../../../frontend/js/api.js#L641-L646)

## `nsgNormalize`

```javascript
nsgNormalize: (payload)
```

[Source](../../../../../frontend/js/api.js#L648-L653)

## `updateHeader`

```javascript
updateHeader: (docId, payload)
```

[Source](../../../../../frontend/js/api.js#L655-L660)

## `openLocalFile`

```javascript
openLocalFile: (path, rawMode = "astro_linear")
```

[Source](../../../../../frontend/js/api.js#L662-L667)

## `scanLocalDir`

```javascript
scanLocalDir: (directory)
```

[Source](../../../../../frontend/js/api.js#L669-L674)

## `runLocalWbpp`

```javascript
runLocalWbpp: (payload)
```

[Source](../../../../../frontend/js/api.js#L676-L681)

## `runMosaicDemo`

```javascript
runMosaicDemo: (featherPx = 48, matchGradients = true, blendMode = "feather")
```

[Source](../../../../../frontend/js/api.js#L683-L687)

## `projectSaveUrl`

```javascript
projectSaveUrl: (docId)
```

[Source](../../../../../frontend/js/api.js#L689)

## `loadProjectFile`

```javascript
loadProjectFile: (file)
```

[Source](../../../../../frontend/js/api.js#L691-L695)

## `runBatchApply`

```javascript
runBatchApply: (docIds, steps)
```

[Source](../../../../../frontend/js/api.js#L697-L702)

## `getMgcSurveys`

```javascript
getMgcSurveys: ()
```

[Source](../../../../../frontend/js/api.js#L704)

## `runMgc`

```javascript
runMgc: (payload)
```

[Source](../../../../../frontend/js/api.js#L706-L711)

## `runSpfc`

```javascript
runSpfc: (payload)
```

[Source](../../../../../frontend/js/api.js#L713-L718)

## `runContinuumBlend`

```javascript
runContinuumBlend: (payload)
```

[Source](../../../../../frontend/js/api.js#L720-L725)

## `runImageBlend`

```javascript
runImageBlend: (payload)
```

[Source](../../../../../frontend/js/api.js#L727-L732)

## `starProbe`

```javascript
starProbe: (docId, x, y, boxRadius = 15)
```

[Source](../../../../../frontend/js/api.js#L734-L739)

## `aiHub`

```javascript
aiHub: ()
```

[Source](../../../../../frontend/js/api.js#L741)

## `aiDownloadModel`

```javascript
aiDownloadModel: (payload)
```

[Source](../../../../../frontend/js/api.js#L743-L748)

## `luckyStackUpload`

```javascript
luckyStackUpload: (formData)
```

[Source](../../../../../frontend/js/api.js#L750-L751)

## `luckyStackDemo`

```javascript
luckyStackDemo: (keepFraction = 0.30, apSize = 40)
```

[Source](../../../../../frontend/js/api.js#L753-L754)

## `starscapeStackUpload`

```javascript
starscapeStackUpload: (formData)
```

[Source](../../../../../frontend/js/api.js#L756-L757)

## `starscapeStackDocs`

```javascript
starscapeStackDocs: (payload)
```

[Source](../../../../../frontend/js/api.js#L759-L764)

## `starscapeStackDemo`

```javascript
starscapeStackDemo: ()
```

[Source](../../../../../frontend/js/api.js#L766-L767)

## `nightscapeComposite`

```javascript
nightscapeComposite: (payload)
```

[Source](../../../../../frontend/js/api.js#L769-L774)

## `listGaiaPacks`

```javascript
listGaiaPacks: ()
```

[Source](../../../../../frontend/js/api.js#L776)

## `installGaiaPack`

```javascript
installGaiaPack: (packId, starCount = 1200)
```

[Source](../../../../../frontend/js/api.js#L778-L783)

## `getGpuV10Info`

```javascript
getGpuV10Info: ()
```

[Source](../../../../../frontend/js/api.js#L785)

## `runStackingForm`

```javascript
runStackingForm: (formData)
```

[Source](../../../../../frontend/js/api.js#L787-L788)

## `runStackingDemo`

```javascript
runStackingDemo: (params = {})
```

[Source](../../../../../frontend/js/api.js#L790-L801)

## `aiBlindTestCatalog`

```javascript
aiBlindTestCatalog: ()
```

[Source](../../../../../frontend/js/api.js#L803)

## `aiBlindTestImportRef`

```javascript
aiBlindTestImportRef: (file, label = "", sourceDocId = "")
```

[Source](../../../../../frontend/js/api.js#L805-L811)

## `aiBlindTestCreate`

```javascript
aiBlindTestCreate: (payload)
```

[Source](../../../../../frontend/js/api.js#L813-L818)

## `aiBlindTestDelete`

```javascript
aiBlindTestDelete: (sessionId)
```

[Source](../../../../../frontend/js/api.js#L820-L821)

## `aiBlindTestImageUrl`

```javascript
aiBlindTestImageUrl: (sessionId, view, params = {})
```

[Source](../../../../../frontend/js/api.js#L823-L832)

## `aiBlindTestVote`

```javascript
aiBlindTestVote: (sessionId, payload)
```

[Source](../../../../../frontend/js/api.js#L834-L839)

## `aiBlindTestExportCase`

```javascript
aiBlindTestExportCase: (sessionId, payload)
```

[Source](../../../../../frontend/js/api.js#L841-L846)

## `aiBlindTestSummary`

```javascript
aiBlindTestSummary: ()
```

[Source](../../../../../frontend/js/api.js#L848)
