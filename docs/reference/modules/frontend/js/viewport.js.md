# AstroLab reference for `frontend/js/viewport.js`

[Function index](../../../README.md) · [Source file](../../../../../frontend/js/viewport.js)

## `ViewportController.constructor`

```javascript
constructor( canvas, container, onDbeChanged, onRoiChanged, onCloneChanged, onRulerFinished = null, onGameChanged = null, onStarProbe = null, onLocalMaskChanged = null )
```

[Source](../../../../../frontend/js/viewport.js#L12-L74)

## `ViewportController.resizeCanvas`

```javascript
resizeCanvas()
```

[Source](../../../../../frontend/js/viewport.js#L76-L104)

## `ViewportController.updateShaderAdjustments`

```javascript
updateShaderAdjustments(adjust = null)
```

[Source](../../../../../frontend/js/viewport.js#L106-L111)

## `ViewportController.setLivePreviewBlob`

```javascript
async setLivePreviewBlob(blob)
```

[Source](../../../../../frontend/js/viewport.js#L113-L131)

## `ViewportController.setLivePreviewBlob.i.onload`

```javascript
i.onload = ()
```

[Source](../../../../../frontend/js/viewport.js#L120)

## `ViewportController.clearLivePreview`

```javascript
clearLivePreview()
```

[Source](../../../../../frontend/js/viewport.js#L133-L142)

## `ViewportController.loadPreview`

```javascript
async loadPreview(fitIfNewDoc = false)
```

[Source](../../../../../frontend/js/viewport.js#L144-L214)

## `ViewportController.loadPreview.loadImg`

```javascript
loadImg = (url)
```

> Fallback: 8-bit PNG over HTTP

[Source](../../../../../frontend/js/viewport.js#L189-L195)

## `ViewportController.loadPreview.loadImg.img.onload`

```javascript
img.onload = ()
```

[Source](../../../../../frontend/js/viewport.js#L192)

## `ViewportController.cancelTransientDrag`

```javascript
cancelTransientDrag()
```

[Source](../../../../../frontend/js/viewport.js#L216-L231)

## `ViewportController.fitToScreen`

```javascript
fitToScreen(rect = this.container.getBoundingClientRect())
```

[Source](../../../../../frontend/js/viewport.js#L233-L246)

## `ViewportController.zoom100`

```javascript
zoom100()
```

[Source](../../../../../frontend/js/viewport.js#L248-L258)

## `ViewportController.zoom400`

```javascript
zoom400()
```

[Source](../../../../../frontend/js/viewport.js#L260-L270)

## `ViewportController.updateZoomHud`

```javascript
updateZoomHud()
```

[Source](../../../../../frontend/js/viewport.js#L272-L279)

## `ViewportController.screenToImage`

```javascript
screenToImage(clientX, clientY)
```

[Source](../../../../../frontend/js/viewport.js#L281-L292)

## `ViewportController.draw`

```javascript
draw()
```

[Source](../../../../../frontend/js/viewport.js#L294-L671)

## `ViewportController._drawLocalMaskHandles`

```javascript
_drawLocalMaskHandles(ctx, doc)
```

[Source](../../../../../frontend/js/viewport.js#L673-L762)

## `ViewportController._hitTestLocalMaskHandle`

```javascript
_hitTestLocalMaskHandle(sx, sy, doc)
```

[Source](../../../../../frontend/js/viewport.js#L764-L787)

## `ViewportController.drawWcsOverlay`

```javascript
drawWcsOverlay(ctx, rect)
```

[Source](../../../../../frontend/js/viewport.js#L789-L952)

## `ViewportController.drawWcsOverlay.overlaps`

```javascript
overlaps = (b)
```

[Source](../../../../../frontend/js/viewport.js#L826-L829)

## `ViewportController.drawWcsOverlay.placeLabel`

```javascript
placeLabel = (text, baseX, baseY, color, leaderFrom = null)
```

[Source](../../../../../frontend/js/viewport.js#L830-L871)

## `ViewportController.bindEvents`

```javascript
bindEvents()
```

[Source](../../../../../frontend/js/viewport.js#L954-L1274)

## `ViewportController.handleHoverProbe`

```javascript
handleHoverProbe(clientX, clientY)
```

[Source](../../../../../frontend/js/viewport.js#L1276-L1308)

## `ViewportController.fetchProbe`

```javascript
async fetchProbe(docId, x, y, linEl, aduEl)
```

[Source](../../../../../frontend/js/viewport.js#L1310-L1326)
