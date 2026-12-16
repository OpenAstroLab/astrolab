# AstroLab reference for `frontend/js/command_palette.js`

[Function index](../../../README.md) · [Source file](../../../../../frontend/js/command_palette.js)

## `escapeHtml`

```javascript
escapeHtml = (s)
```

[Source](../../../../../frontend/js/command_palette.js#L3-L4)

## `isCmdEnabled`

```javascript
function isCmdEnabled(cmd)
```

[Source](../../../../../frontend/js/command_palette.js#L14-L18)

## `score`

```javascript
function score(cmd, q)
```

[Source](../../../../../frontend/js/command_palette.js#L20-L35)

## `initCommandPalette`

```javascript
function initCommandPalette({ getCommands, resolveDynamicCommands = null, onRun })
```

[Source](../../../../../frontend/js/command_palette.js#L37-L153)

## `initCommandPalette.render`

```javascript
function render()
```

[Source](../../../../../frontend/js/command_palette.js#L60-L89)

## `initCommandPalette.open`

```javascript
function open()
```

[Source](../../../../../frontend/js/command_palette.js#L91-L101) · [Call site in test_all.py](../../../../../backend/tests/test_all.py#L149) · [Call site in test_delivery_regressions.py](../../../../../backend/tests/test_delivery_regressions.py#L168) · [Call site in test_doc_tutorials_ci.py](../../../../../backend/tests/test_doc_tutorials_ci.py#L169)

## `initCommandPalette.close`

```javascript
function close()
```

[Source](../../../../../frontend/js/command_palette.js#L103-L109)

## `initCommandPalette.run`

```javascript
function run(cmd)
```

[Source](../../../../../frontend/js/command_palette.js#L111-L116) · [Call site in test_fits_regressions.py](../../../../../backend/tests/test_fits_regressions.py#L40) · [Call site in test_v115.py](../../../../../backend/tests/test_v115.py#L42) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L195)

## `initCommandPalette.isOpen`

```javascript
isOpen: ()
```

[Source](../../../../../frontend/js/command_palette.js#L152)
