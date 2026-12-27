# AstroLab reference for `backend/api/v105_routes.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/api/v105_routes.py)

## `run_bxt_radial_endpoint`

```python
def run_bxt_radial_endpoint(req: BXTRadialRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/v105_routes.py#L55-L73)

## `get_fft_spectrum_preview`

```python
def get_fft_spectrum_preview(doc_id: str, max_dim: int = 512) -> dict[str, Any]
```

[Source](../../../../../backend/api/v105_routes.py#L77-L85)

## `apply_fft_interactive_notch_endpoint`

```python
def apply_fft_interactive_notch_endpoint(req: FFTInteractiveNotchRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/v105_routes.py#L89-L105)

## `list_external_ai_manifests`

```python
def list_external_ai_manifests() -> dict[str, Any]
```

[Source](../../../../../backend/api/v105_routes.py#L109-L110)

## `register_external_ai_manifest_endpoint`

```python
def register_external_ai_manifest_endpoint(req: ExternalAIManifestRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/v105_routes.py#L114-L119)
