# AstroLab reference for `backend/main.py`

[Function index](../../README.md) · [Source file](../../../../backend/main.py)

## `_stale_revision_handler`

```python
async def _stale_revision_handler(_request: Request, exc: StaleRevisionError) -> JSONResponse
```

[Source](../../../../backend/main.py#L42-L43)

## `_mask_mismatch_handler`

```python
async def _mask_mismatch_handler(_request: Request, exc: MaskMismatchError) -> JSONResponse
```

[Source](../../../../backend/main.py#L47-L48)

## `_favicon_bytes`

```python
def _favicon_bytes() -> bytes
```

[Source](../../../../backend/main.py#L71-L79)

## `favicon`

```python
def favicon() -> Response
```

[Source](../../../../backend/main.py#L83-L84)

## `health`

```python
def health() -> dict[str, str]
```

[Source](../../../../backend/main.py#L88-L89)
