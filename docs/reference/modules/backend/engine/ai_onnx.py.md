# AstroLab reference for `backend/engine/ai_onnx.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/ai_onnx.py)

## `_resolve_model_dir`

```python
def _resolve_model_dir() -> Path
```

[Source](../../../../../backend/engine/ai_onnx.py#L30-L37)

## `register_external_ai_manifest`

```python
def register_external_ai_manifest(spec: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]
```

> Register an external *.astrolab_ai.json model manifest into AI_MODEL_PROFILES.

[Source](../../../../../backend/engine/ai_onnx.py#L203-L235)

## `discover_external_ai_manifests`

```python
def discover_external_ai_manifests(search_dir: Path | str | None = None) -> list[dict[str, Any]]
```

> Scan models directory (or explicit directory) for *.astrolab_ai.json manifests and hot-plug them.

[Source](../../../../../backend/engine/ai_onnx.py#L238-L252) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L245)

## `_pb_varint`

```python
def _pb_varint(val: int) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L255-L262)

## `_pb_bytes`

```python
def _pb_bytes(field_no: int, payload: bytes) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L265-L266)

## `_pb_int64`

```python
def _pb_int64(field_no: int, val: int) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L269-L270)

## `_pb_str`

```python
def _pb_str(field_no: int, text: str) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L273-L274)

## `build_minimal_onnx_test_model`

```python
def build_minimal_onnx_test_model(channels: int = 3) -> bytes
```

> Build a valid ONNX IR v7 / opset 13 Identity graph purely in Python.

[Source](../../../../../backend/engine/ai_onnx.py#L277-L309) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L74) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L205) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L75)

## `build_minimal_onnx_test_model._dim_param`

```python
def _dim_param(name: str) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L279-L280)

## `build_minimal_onnx_test_model._dim_val`

```python
def _dim_val(v: int) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L282-L283)

## `_clipped_stats`

```python
def _clipped_stats(arr: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0) -> tuple[float, float]
```

[Source](../../../../../backend/engine/ai_onnx.py#L312-L330)

## `_estimate_dark_sky_stats`

```python
def _estimate_dark_sky_stats( channel_2d: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0, grid_size: int = 8, ) -> tuple[float, float]
```

> Estimate dark-sky background and MAD sigma using lowest-quartile blocks.

[Source](../../../../../backend/engine/ai_onnx.py#L333-L364)

## `detect_input_domain`

```python
def detect_input_domain(work: np.ndarray) -> dict[str, Any]
```

> Diagnose whether input data looks pre-stretched, 8-bit quantized, or low-SNR.

[Source](../../../../../backend/engine/ai_onnx.py#L367-L428) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L90)

## `_normalize_linear_for_ai`

```python
def _normalize_linear_for_ai( work: np.ndarray, *, target_pedestal: float = 0.05, target_p995: float = 1.0, max_sky_sigma: float = 0.015, rgb_mode: str = "independent", ) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]
```

> Normalize ``(H, W)`` or ``(H, W, C)`` float32 linear data into OpenAstroAI domain.
>
>     When ``rgb_mode="linked"`` on multi-channel images, each channel keeps its own sky
>     background subtraction while sharing ``max_c(scale_c)`` so relative RGB color ratios
>     are preserved.

[Source](../../../../../backend/engine/ai_onnx.py#L431-L471)

## `estimate_psf_field_hwc`

```python
def estimate_psf_field_hwc( work: np.ndarray, *, snr_threshold: float = 10.0, max_stars: int = 128, stamp_radius: int = 8, fwhm_norm_scale: float = 8.0, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Estimate a smooth spatially varying ``(H, W, 3)`` PSF prior map ``[fwhm/8, e1, e2]``.
>
>     Zero-torch NumPy/SciPy estimator matching OpenAstroAI v2.1 ``estimate_psf_field``.
>     Fits a ridge-regularized 2nd-order 2D polynomial when >= 10 stars are measured;
>     otherwise falls back smoothly to a constant median field (or zeros if no stars).

[Source](../../../../../backend/engine/ai_onnx.py#L474-L652)

## `estimate_psf_field_hwc._fit_surface`

```python
def _fit_surface(vals: np.ndarray, lo: float, hi: float) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L613-L623)

## `_denormalize_linear_from_ai`

```python
def _denormalize_linear_from_ai( restored: np.ndarray, params: Sequence[tuple[float, ...]], *, target_pedestal: float = 0.05, ) -> np.ndarray
```

> Invert :func:`_normalize_linear_for_ai` back into native normalized [0, 1] scale.

[Source](../../../../../backend/engine/ai_onnx.py#L655-L669)

## `_tile_weight_1d`

```python
def _tile_weight_1d( length: int, overlap: int, is_start: bool, is_end: bool, guard_margin: int = 0, ) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L672-L702)

## `_clean_stage2_micro_star_residuals`

```python
def _clean_stage2_micro_star_residuals(stage1: np.ndarray, original: np.ndarray) -> np.ndarray
```

> Second-stage residual micro-star & halo suppressor for two-stage starless workflows.

[Source](../../../../../backend/engine/ai_onnx.py#L705-L716)

## `tiled_blend_apply`

```python
def tiled_blend_apply( data: np.ndarray, tile_fn: Callable[..., np.ndarray], tile_size: int = 256, overlap: int = 32, guard_margin: int = 0, clip_output: bool = True, aux_map: np.ndarray | None = None, ) -> tuple[np.ndarray, int]
```

> Run arbitrary tile_fn over overlapping tiles and feather-blend back into float32.

[Source](../../../../../backend/engine/ai_onnx.py#L719-L813) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L71)

## `_file_sha256`

```python
def _file_sha256(path: Path) -> str
```

> Compute hex SHA-256 of an ONNX file with stat-based caching.

[Source](../../../../../backend/engine/ai_onnx.py#L819-L832)

## `_hub_sha_by_filename`

```python
def _hub_sha_by_filename() -> dict[str, str]
```

[Source](../../../../../backend/engine/ai_onnx.py#L835-L840)

## `_dir_size_bytes`

```python
def _dir_size_bytes(path: Path) -> int
```

[Source](../../../../../backend/engine/ai_onnx.py#L849-L857)

## `_mlpackage_cache_key`

```python
def _mlpackage_cache_key(path: Path) -> tuple[str, int, int]
```

[Source](../../../../../backend/engine/ai_onnx.py#L860-L866)

## `clear_ai_session_caches`

```python
def clear_ai_session_caches() -> None
```

> Clear cached ORT sessions and CoreML MLModel instances.

[Source](../../../../../backend/engine/ai_onnx.py#L869-L873)

## `get_onnx_runtime_info`

```python
def get_onnx_runtime_info() -> dict[str, Any]
```

> Inspect onnxruntime / native CoreML availability and locally staged models.

[Source](../../../../../backend/engine/ai_onnx.py#L876-L927) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L77) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L66) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L152)

## `delete_onnx_model`

```python
def delete_onnx_model(model_name: str) -> dict[str, Any]
```

> Delete a previously uploaded .onnx model inside MODEL_DIR.

[Source](../../../../../backend/engine/ai_onnx.py#L930-L940) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L155)

## `_open_session`

```python
def _open_session(model_source: bytes | str | Path, prefer_coreml: bool = True)
```

[Source](../../../../../backend/engine/ai_onnx.py#L943-L977)

## `_open_coreml_model`

```python
def _open_coreml_model(model_path: str | Path) -> tuple[Any, dict[str, Any]]
```

[Source](../../../../../backend/engine/ai_onnx.py#L980-L1012)

## `save_onnx_model`

```python
def save_onnx_model(filename: str, raw_bytes: bytes) -> dict[str, Any]
```

> Validate and store a user-supplied .onnx model under models/.

[Source](../../../../../backend/engine/ai_onnx.py#L1015-L1031) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L150)

## `_build_cond_batch_from_shape`

```python
def _build_cond_batch_from_shape(c_shape: Sequence[Any], cond_vec: Sequence[float] | None, batch_size: int) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1034-L1047)

## `_build_cond_batch`

```python
def _build_cond_batch(cond_meta: Any, cond_vec: Sequence[float] | None, batch_size: int) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1050-L1051)

## `_prepare_ai_inputs`

```python
def _prepare_ai_inputs( data: np.ndarray, *, auto_linear_norm: bool, pre_stretch: bool, target_bg: float, rgb_mode: str, domain_mode: str, cond_vec: Sequence[float] | None, task: str | None, ) -> dict[str, Any]
```

[Source](../../../../../backend/engine/ai_onnx.py#L1054-L1130)

## `_finalize_ai_output`

```python
def _finalize_ai_output( merged: np.ndarray, prep: dict[str, Any], *, blend_amount: float, ) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1133-L1184)

## `_resolve_psf_map`

```python
def _resolve_psf_map(work: np.ndarray, psf_map: np.ndarray | None) -> tuple[np.ndarray, dict[str, Any]]
```

[Source](../../../../../backend/engine/ai_onnx.py#L1187-L1195)

## `_append_extreme_coma_advisory`

```python
def _append_extreme_coma_advisory( meta: dict[str, Any], *, expected_c: int, eff_task_low: str, psf_info: dict[str, Any] | None, ) -> None
```

[Source](../../../../../backend/engine/ai_onnx.py#L1198-L1216)

## `run_coreml_tiled`

```python
def run_coreml_tiled( data: np.ndarray, model_path: str | Path, tile_size: int = 512, overlap: int = 32, blend_amount: float = 1.0, pre_stretch: bool = False, target_bg: float = 0.22, guard_margin: int = 0, auto_linear_norm: bool = False, cond_vec: Sequence[float] | None = None, cond_input_name: str | None = None, per_channel_mono: bool = True, task: str | None = None, rgb_mode: str = "independent", domain_mode: str = "auto", psf_input_name: str | None = None, psf_map: np.ndarray | None = None, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Run native Apple Silicon CoreML FP16 tiled inference via coremltools.

[Source](../../../../../backend/engine/ai_onnx.py#L1219-L1387)

## `run_coreml_tiled._infer_tile`

```python
def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1295-L1343)

## `run_onnx_tiled`

```python
def run_onnx_tiled( data: np.ndarray, model_source: bytes | str | Path, tile_size: int = 256, overlap: int = 32, prefer_coreml: bool = True, blend_amount: float = 1.0, pre_stretch: bool = False, target_bg: float = 0.22, guard_margin: int = 0, auto_linear_norm: bool = False, cond_vec: Sequence[float] | None = None, cond_input_name: str | None = None, per_channel_mono: bool = True, task: str | None = None, rgb_mode: str = "independent", domain_mode: str = "auto", psf_input_name: str | None = None, psf_map: np.ndarray | None = None, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Run tiled float32 inference using an ONNX model with optional CoreML acceleration, spatial PSF map, & invertible normalization.

[Source](../../../../../backend/engine/ai_onnx.py#L1390-L1586) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L210) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L76) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L142)

## `run_onnx_tiled._format_psf_batch`

```python
def _format_psf_batch(psf_tile: np.ndarray, batch_size: int) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1474-L1481)

## `run_onnx_tiled._infer_tile`

```python
def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1483-L1543)

## `run_ai_task`

```python
def run_ai_task( data: np.ndarray, task: str = "starless", model_name: str = "builtin", tile_size: int | None = None, overlap: int | None = None, blend_amount: float = 1.0, prefer_coreml: bool = True, pre_stretch: bool = False, profile: str | None = None, target_bg: float = 0.22, cond_vec: Sequence[float] | None = None, guard_margin: int | None = None, auto_linear_norm: bool | None = None, rgb_mode: str | None = None, domain_mode: str | None = None, psf_map: np.ndarray | None = None, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Run local ONNX tiled inference or builtin physical fallback engine.

[Source](../../../../../backend/engine/ai_onnx.py#L1589-L1814) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L82) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L226) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L80)

## `download_onnx_model`

```python
def download_onnx_model( model_id: str | None = None, url: str | None = None, filename: str | None = None, timeout: float = 60.0, fetcher: Callable[[str], bytes] | None = None, ) -> dict[str, Any]
```

> Download, validate via onnxruntime (and optional SHA-256), and save an open-source ONNX model into models/.

[Source](../../../../../backend/engine/ai_onnx.py#L1916-L1958) · [Call site in test_v85.py](../../../../../backend/tests/test_v85.py#L166)
