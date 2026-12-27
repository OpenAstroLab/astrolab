# AstroLab reference for `backend/api/ai_blindtest.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/api/ai_blindtest.py)

## `BlindTestRoi._validate_finite`

```python
def _validate_finite(cls, v: float) -> float
```

[Source](../../../../../backend/api/ai_blindtest.py#L41-L44)

## `BlindTestCreateRequest._validate_nonempty_source`

```python
def _validate_nonempty_source(cls, v: str) -> str
```

[Source](../../../../../backend/api/ai_blindtest.py#L53-L57)

## `BlindTestCreateRequest._validate_finite_cond`

```python
def _validate_finite_cond(cls, v: list[float] | None) -> list[float] | None
```

[Source](../../../../../backend/api/ai_blindtest.py#L72-L80)

## `BlindTestCreateRequest._validate_rig_meta_strings`

```python
def _validate_rig_meta_strings(cls, v: dict[str, Any]) -> dict[str, str]
```

[Source](../../../../../backend/api/ai_blindtest.py#L85-L98)

## `BlindTestVoteRequest._validate_vote_rig_meta_strings`

```python
def _validate_vote_rig_meta_strings(cls, v: dict[str, Any]) -> dict[str, str]
```

[Source](../../../../../backend/api/ai_blindtest.py#L110-L123)

## `_profile_availability`

```python
def _profile_availability(cfg: dict[str, Any]) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L133-L155)

## `_snapshot_workspace_doc`

```python
def _snapshot_workspace_doc(doc_id: str) -> dict[str, Any]
```

> Capture an atomically consistent (data, header, revision) snapshot under doc.lock.

[Source](../../../../../backend/api/ai_blindtest.py#L158-L168) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L850)

## `_resolve_candidate`

```python
def _resolve_candidate( source_data: np.ndarray, source_header: dict[str, Any], *, doc_snapshots: dict[str, dict[str, Any]], doc_id: str | None, profile: str | None, label: str | None, cond_vec: list[float] | None, task: str, prefer_coreml: bool, fallback_label: str, ) -> tuple[str, np.ndarray, dict[str, Any], dict[str, Any]]
```

[Source](../../../../../backend/api/ai_blindtest.py#L171-L244)

## `blindtest_catalog_api`

```python
def blindtest_catalog_api() -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L248-L266)

## `_decode_and_store_reference`

```python
def _decode_and_store_reference(raw: bytes, fname: str, label: str, source_doc_id: str) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L269-L297)

## `import_reference_api`

```python
async def import_reference_api( file: UploadFile = File(...), label: str = Form(""), source_doc_id: str = Form(""), ) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L301-L313)

## `create_blindtest_api`

```python
def create_blindtest_api(req: BlindTestCreateRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L317-L397)

## `delete_blindtest_api`

```python
def delete_blindtest_api(session_id: str) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L401-L405)

## `blindtest_image_api`

```python
def blindtest_image_api( session_id: str, view: str, stretch: str = Query("shared_stf"), diff_gain: float = Query(8.0, ge=0.5, le=50.0), diff_mode: str = Query("luminance"), max_dim: int = Query(1600, ge=128, le=4096), ) -> Response
```

[Source](../../../../../backend/api/ai_blindtest.py#L409-L442)

## `blindtest_vote_api`

```python
def blindtest_vote_api(session_id: str, req: BlindTestVoteRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L446-L467)

## `blindtest_export_case_api`

```python
def blindtest_export_case_api(session_id: str, req: BlindTestExportCaseRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L471-L485)

## `blindtest_download_case_api`

```python
def blindtest_download_case_api(case_id: str) -> FileResponse
```

[Source](../../../../../backend/api/ai_blindtest.py#L489-L496)

## `blindtest_summary_api`

```python
def blindtest_summary_api() -> dict[str, Any]
```

[Source](../../../../../backend/api/ai_blindtest.py#L500-L501)
