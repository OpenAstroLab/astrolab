# AstroLab reference for `backend/engine/pyramid.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/pyramid.py)

## `_pack_rgba16f_bytes`

```python
def _pack_rgba16f_bytes(arr: np.ndarray, mask: np.ndarray | None = None) -> bytes
```

> Pack mono (H, W) or RGB (H, W, 3) float32 [0,1] + optional mask into little-endian RGBA16F bytes.

[Source](../../../../../backend/engine/pyramid.py#L16-L39)

## `PyramidCache.__init__`

```python
def __init__(self, max_entries: int = 24) -> None
```

[Source](../../../../../backend/engine/pyramid.py#L45-L49)

## `PyramidCache.invalidate_doc`

```python
def invalidate_doc(self, doc_id: str) -> None
```

[Source](../../../../../backend/engine/pyramid.py#L51-L56)

## `PyramidCache._get_or_build_levels`

```python
def _get_or_build_levels( self, doc_id: str, revision: int, version: str, full_data: np.ndarray, ) -> list[np.ndarray]
```

[Source](../../../../../backend/engine/pyramid.py#L58-L86)

## `PyramidCache.get_pyramid_metadata`

```python
def get_pyramid_metadata( self, doc_id: str, revision: int, version: str, full_data: np.ndarray, ) -> dict[str, Any]
```

[Source](../../../../../backend/engine/pyramid.py#L88-L126)

## `PyramidCache.get_base_rgba16f`

```python
def get_base_rgba16f( self, doc_id: str, revision: int, version: str, full_data: np.ndarray, mask: np.ndarray | None = None, mask_revision: int | str | tuple[Any, ...] = 0, max_dim: int = 2048, ) -> tuple[bytes, int, int]
```

[Source](../../../../../backend/engine/pyramid.py#L128-L168)

## `PyramidCache.get_tile_rgba16f`

```python
def get_tile_rgba16f( self, doc_id: str, revision: int, version: str, full_data: np.ndarray, level: int, tx: int, ty: int, mask: np.ndarray | None = None, ) -> tuple[bytes, int, int, int, int]
```

> Return (rgba16f_bytes, tile_w, tile_h, level_w, level_h) for (level, tx, ty).

[Source](../../../../../backend/engine/pyramid.py#L170-L216) · [Call site in test_v90.py](../../../../../backend/tests/test_v90.py#L93)
