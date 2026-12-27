# AstroLab reference for `backend/engine/project.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/project.py)

## `_encode_npy`

```python
def _encode_npy(arr: np.ndarray) -> bytes
```

[Source](../../../../../backend/engine/project.py#L17-L20)

## `_decode_npy`

```python
def _decode_npy(raw: bytes, *, name: str = "", require_finite: bool = True) -> np.ndarray
```

[Source](../../../../../backend/engine/project.py#L23-L28)

## `_validate_inline_mask_spec`

```python
def _validate_inline_mask_spec(ms_obj: Any, *, label: str = "mask_spec") -> None
```

> Validate any inline raster mask descriptor (incl. nested intersect masks) upfront on project load (R8-P1-04, R12-P1-01).

[Source](../../../../../backend/engine/project.py#L31-L51)

## `save_project_bytes`

```python
def save_project_bytes(doc: Document, workspace_registry: Any | None = None) -> bytes
```

> Atomically snapshot under deadlock-free ordered doc+mask locks and serialize into `.astrolab` ZIP.

[Source](../../../../../backend/engine/project.py#L54-L222) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L535) · [Call site in test_v45.py](../../../../../backend/tests/test_v45.py#L213)

## `load_project_bytes`

```python
def load_project_bytes(raw: bytes, workspace_registry: Any) -> Document
```

> Restore a `.astrolab` archive into the WorkspaceState by replaying registered operations, masks, and snapshots.

[Source](../../../../../backend/engine/project.py#L225-L419) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L536) · [Call site in test_v45.py](../../../../../backend/tests/test_v45.py#L184)
