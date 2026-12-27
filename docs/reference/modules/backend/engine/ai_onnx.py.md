# AstroLab reference for `backend/engine/ai_onnx.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/ai_onnx.py)

## `_resolve_model_dir`

```python
def _resolve_model_dir() -> Path
```

[Source](../../../../../backend/engine/ai_onnx.py#L31-L38)

## `register_external_ai_manifest`

```python
def register_external_ai_manifest(spec: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]
```

> Register an external *.astrolab_ai.json model manifest into AI_MODEL_PROFILES (built-in IDs are reserved).

[Source](../../../../../backend/engine/ai_onnx.py#L215-L249) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L650)

## `discover_external_ai_manifests`

```python
def discover_external_ai_manifests(search_dir: Path | str | None = None) -> list[dict[str, Any]]
```

> Scan models directory (or explicit directory) for *.astrolab_ai.json manifests and hot-plug them.

[Source](../../../../../backend/engine/ai_onnx.py#L252-L266) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L245)

## `_pb_varint`

```python
def _pb_varint(val: int) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L269-L276)

## `_pb_bytes`

```python
def _pb_bytes(field_no: int, payload: bytes) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L279-L280)

## `_pb_int64`

```python
def _pb_int64(field_no: int, val: int) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L283-L284)

## `_pb_str`

```python
def _pb_str(field_no: int, text: str) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L287-L288)

## `build_minimal_onnx_test_model`

```python
def build_minimal_onnx_test_model(channels: int = 3, op_type: str = "Identity") -> bytes
```

> Build a valid ONNX IR v7 / opset 13 single-op graph purely in Python.

[Source](../../../../../backend/engine/ai_onnx.py#L291-L323) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L76) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L205) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L75)

## `build_minimal_onnx_test_model._dim_param`

```python
def _dim_param(name: str) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L293-L294)

## `build_minimal_onnx_test_model._dim_val`

```python
def _dim_val(v: int) -> bytes
```

[Source](../../../../../backend/engine/ai_onnx.py#L296-L297)

## `_clipped_stats`

```python
def _clipped_stats(arr: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0) -> tuple[float, float]
```

[Source](../../../../../backend/engine/ai_onnx.py#L326-L344)

## `_estimate_dark_sky_stats`

```python
def _estimate_dark_sky_stats( channel_2d: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0, grid_size: int = 8, ) -> tuple[float, float]
```

> Estimate dark-sky background and MAD sigma using lowest-quartile blocks.

[Source](../../../../../backend/engine/ai_onnx.py#L347-L378)

## `detect_input_domain`

```python
def detect_input_domain(work: np.ndarray) -> dict[str, Any]
```

> Diagnose whether input data looks pre-stretched, 8-bit quantized, or low-SNR.

[Source](../../../../../backend/engine/ai_onnx.py#L381-L442) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L92)

## `_normalize_linear_for_ai`

```python
def _normalize_linear_for_ai( work: np.ndarray, *, target_pedestal: float = 0.05, target_p995: float = 1.0, max_sky_sigma: float = 0.015, rgb_mode: str = "independent", ) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]
```

> Normalize ``(H, W)`` or ``(H, W, C)`` float32 linear data into OpenAstroAI domain.
>
>     When ``rgb_mode="linked"`` on multi-channel images, each channel keeps its own sky
>     background subtraction while sharing ``max_c(scale_c)`` so relative RGB color ratios
>     are preserved.

[Source](../../../../../backend/engine/ai_onnx.py#L445-L485)

## `estimate_psf_field_hwc`

```python
def estimate_psf_field_hwc( work: np.ndarray, *, snr_threshold: float = 10.0, max_stars: int = 128, stamp_radius: int = 8, fwhm_norm_scale: float = 8.0, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Estimate a smooth spatially varying ``(H, W, 3)`` PSF prior map ``[fwhm/8, e1, e2]``.
>
>     Zero-torch NumPy/SciPy estimator matching OpenAstroAI v2.1 ``estimate_psf_field``.
>     Fits a ridge-regularized 2nd-order 2D polynomial when >= 10 stars are measured;
>     otherwise falls back smoothly to a constant median field (or zeros if no stars).

[Source](../../../../../backend/engine/ai_onnx.py#L488-L666)

## `estimate_psf_field_hwc._fit_surface`

```python
def _fit_surface(vals: np.ndarray, lo: float, hi: float) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L627-L637)

## `_denormalize_linear_from_ai`

```python
def _denormalize_linear_from_ai( restored: np.ndarray, params: Sequence[tuple[float, ...]], *, target_pedestal: float = 0.05, ) -> np.ndarray
```

> Invert :func:`_normalize_linear_for_ai` back into native normalized [0, 1] scale.

[Source](../../../../../backend/engine/ai_onnx.py#L669-L683)

## `_tile_weight_1d`

```python
def _tile_weight_1d( length: int, overlap: int, is_start: bool, is_end: bool, guard_margin: int = 0, ) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L686-L716)

## `_clean_stage2_micro_star_residuals`

```python
def _clean_stage2_micro_star_residuals(stage1: np.ndarray, original: np.ndarray) -> np.ndarray
```

> Second-stage residual micro-star & halo suppressor for two-stage starless workflows.

[Source](../../../../../backend/engine/ai_onnx.py#L719-L730)

## `tiled_blend_apply`

```python
def tiled_blend_apply( data: np.ndarray, tile_fn: Callable[..., np.ndarray], tile_size: int = 256, overlap: int = 32, guard_margin: int = 0, clip_output: bool = True, aux_map: np.ndarray | None = None, ) -> tuple[np.ndarray, int]
```

> Run arbitrary tile_fn over overlapping tiles and feather-blend back into float32.

[Source](../../../../../backend/engine/ai_onnx.py#L733-L829) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L71)

## `_file_sha256`

```python
def _file_sha256(path: Path, *, use_cache: bool = True) -> str
```

> Compute hex SHA-256 of an ONNX file with inode/ctime/mtime/size caching (or direct live read).

[Source](../../../../../backend/engine/ai_onnx.py#L835-L849)

## `_hub_sha_by_filename`

```python
def _hub_sha_by_filename() -> dict[str, str]
```

[Source](../../../../../backend/engine/ai_onnx.py#L852-L857) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L320)

## `_hub_sha_by_profile`

```python
def _hub_sha_by_profile() -> dict[str, str]
```

[Source](../../../../../backend/engine/ai_onnx.py#L860-L865)

## `_model_ref_info`

```python
def _model_ref_info(path: Path) -> tuple[str, str | None]
```

> Return (portable_model_name, external_resolved_path): preserves subpaths inside MODEL_DIR & external absolute paths outside.

[Source](../../../../../backend/engine/ai_onnx.py#L874-L883)

## `_resolve_under_model_dir`

```python
def _resolve_under_model_dir(name: str) -> Path | None
```

> Resolve a top-level or nested relative model path inside MODEL_DIR without permitting path traversal.

[Source](../../../../../backend/engine/ai_onnx.py#L886-L898)

## `_dir_size_bytes`

```python
def _dir_size_bytes(path: Path) -> int
```

[Source](../../../../../backend/engine/ai_onnx.py#L901-L909)

## `_mlpackage_cache_key`

```python
def _mlpackage_cache_key(path: Path) -> tuple[str, str]
```

> Build a cache key over all files inside a .mlpackage (inode, ctime, mtime, size) to detect any edit or replacement.

[Source](../../../../../backend/engine/ai_onnx.py#L912-L925)

## `_coreml_package_sha256`

```python
def _coreml_package_sha256(path: Path, *, use_cache: bool = True) -> str
```

> Compute a deterministic SHA-256 content digest for a .mlpackage directory.

[Source](../../../../../backend/engine/ai_onnx.py#L931-L952) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L634)

## `_read_coreml_provenance`

```python
def _read_coreml_provenance(path: Path) -> dict[str, Any] | None
```

> Read optional astrolab_provenance.json manifest linking a .mlpackage to its source ONNX SHA-256.

[Source](../../../../../backend/engine/ai_onnx.py#L955-L969)

## `_coreml_matches_onnx_sha`

```python
def _coreml_matches_onnx_sha(pkg_path: Path, expected_onnx_sha: str, *, use_cache: bool = False) -> bool
```

[Source](../../../../../backend/engine/ai_onnx.py#L972-L984) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L321)

## `release_ai_inference_sessions`

```python
def release_ai_inference_sessions() -> None
```

> Release idle cached ONNX Runtime / CoreML sessions and return freed arenas to the OS.

[Source](../../../../../backend/engine/ai_onnx.py#L987-L999)

## `clear_ai_session_caches`

```python
def clear_ai_session_caches() -> None
```

> Clear cached ORT sessions, CoreML MLModel instances, and file/package digest caches.

[Source](../../../../../backend/engine/ai_onnx.py#L1002-L1006)

## `get_onnx_runtime_info`

```python
def get_onnx_runtime_info() -> dict[str, Any]
```

> Inspect onnxruntime / native CoreML availability and locally staged models.

[Source](../../../../../backend/engine/ai_onnx.py#L1009-L1069) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L79) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L66) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L152)

## `delete_onnx_model`

```python
def delete_onnx_model(model_name: str) -> dict[str, Any]
```

> Delete a previously uploaded .onnx model inside MODEL_DIR.

[Source](../../../../../backend/engine/ai_onnx.py#L1072-L1082) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L155)

## `_open_session`

```python
def _open_session( model_source: bytes | str | Path, prefer_coreml: bool = True, *, content_sha: str | None = None, model_bytes: bytes | None = None, )
```

[Source](../../../../../backend/engine/ai_onnx.py#L1085-L1160)

## `_open_coreml_model`

```python
def _open_coreml_model( model_path: str | Path, *, content_sha: str | None = None, ) -> tuple[Any, dict[str, Any]]
```

[Source](../../../../../backend/engine/ai_onnx.py#L1163-L1217)

## `save_onnx_model`

```python
def save_onnx_model(filename: str, raw_bytes: bytes) -> dict[str, Any]
```

> Validate and store a user-supplied .onnx model under models/.

[Source](../../../../../backend/engine/ai_onnx.py#L1220-L1236) · [Call site in test_v7.py](../../../../../backend/tests/test_v7.py#L150)

## `_validate_finite_float`

```python
def _validate_finite_float(val: Any, name: str) -> float
```

[Source](../../../../../backend/engine/ai_onnx.py#L1242-L1249)

## `_validate_cond_vec`

```python
def _validate_cond_vec(cond_vec: Sequence[Any] | None) -> list[float] | None
```

[Source](../../../../../backend/engine/ai_onnx.py#L1252-L1258)

## `_resolve_effective_cond_vec`

```python
def _resolve_effective_cond_vec( c_shape: Sequence[Any], cond_vec: Sequence[float] | None, *, task: str | None = None, ) -> tuple[list[float], list[float]]
```

> Resolve effective conditioning vector for a model input shape and return (vals, truncated_nonzero).

[Source](../../../../../backend/engine/ai_onnx.py#L1261-L1292) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L414)

## `_build_cond_batch_from_shape`

```python
def _build_cond_batch_from_shape( c_shape: Sequence[Any], cond_vec: Sequence[float] | None, batch_size: int, *, task: str | None = None, ) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1295-L1306)

## `_build_cond_batch`

```python
def _build_cond_batch( cond_meta: Any, cond_vec: Sequence[float] | None, batch_size: int, *, task: str | None = None, ) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1309-L1316)

## `_resolve_effective_tiling`

```python
def _resolve_effective_tiling( tile_size: int, overlap: int, guard_margin: int, *, fixed_tile_size: int | None = None, tile_multiple: int = 1, ) -> tuple[int, int, int, list[str]]
```

> Compute consistent safe (tile_size, overlap, guard_margin) across ONNX and CoreML engines.

[Source](../../../../../backend/engine/ai_onnx.py#L1319-L1349)

## `_prepare_ai_inputs`

```python
def _prepare_ai_inputs( data: np.ndarray, *, auto_linear_norm: bool, pre_stretch: bool, target_bg: float, rgb_mode: str, domain_mode: str, cond_vec: Sequence[float] | None, task: str | None, ) -> dict[str, Any]
```

[Source](../../../../../backend/engine/ai_onnx.py#L1352-L1440) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L465)

## `_finalize_ai_output`

```python
def _finalize_ai_output( merged: np.ndarray, prep: dict[str, Any], *, blend_amount: float, ) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1443-L1504)

## `_resolve_psf_map`

```python
def _resolve_psf_map(work: np.ndarray, psf_map: np.ndarray | None) -> tuple[np.ndarray, dict[str, Any]]
```

[Source](../../../../../backend/engine/ai_onnx.py#L1507-L1515)

## `_guard_rgb_deconv_cogate`

```python
def _guard_rgb_deconv_cogate( orig_cond_vec: Sequence[float] | None, eff_cond_vec: Sequence[float] | None, *, expected_c: int, eff_task_low: str, deconv_damped: bool, ) -> tuple[list[float] | None, bool]
```

> Prevent stretched/low-SNR damping from inadvertently opening CorrectOnlyAdapter on 3-ch RGB Deconv.

[Source](../../../../../backend/engine/ai_onnx.py#L1518-L1544) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L476)

## `_append_v30_runtime_advisories`

```python
def _append_v30_runtime_advisories( meta: dict[str, Any], *, expected_c: int, eff_task_low: str, psf_info: dict[str, Any] | None, cond_vec: Sequence[float] | None, co_gate_guarded: bool = False, ) -> None
```

[Source](../../../../../backend/engine/ai_onnx.py#L1547-L1563) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L285)

## `_append_extreme_coma_advisory`

```python
def _append_extreme_coma_advisory( meta: dict[str, Any], *, expected_c: int, eff_task_low: str, psf_info: dict[str, Any] | None, ) -> None
```

[Source](../../../../../backend/engine/ai_onnx.py#L1566-L1584)

## `run_coreml_tiled`

```python
def run_coreml_tiled( data: np.ndarray, model_path: str | Path, tile_size: int = 512, overlap: int = 32, blend_amount: float = 1.0, pre_stretch: bool = False, target_bg: float = 0.22, guard_margin: int = 0, auto_linear_norm: bool = False, cond_vec: Sequence[float] | None = None, cond_input_name: str | None = None, per_channel_mono: bool = True, task: str | None = None, rgb_mode: str = "independent", domain_mode: str = "auto", psf_input_name: str | None = None, psf_map: np.ndarray | None = None, tile_multiple: int = 1, content_sha: str | None = None, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Run native Apple Silicon CoreML FP16 tiled inference via coremltools.

[Source](../../../../../backend/engine/ai_onnx.py#L1587-L1792)

## `run_coreml_tiled._infer_tile`

```python
def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1676-L1734)

## `run_onnx_tiled`

```python
def run_onnx_tiled( data: np.ndarray, model_source: bytes | str | Path, tile_size: int = 256, overlap: int = 32, prefer_coreml: bool = True, blend_amount: float = 1.0, pre_stretch: bool = False, target_bg: float = 0.22, guard_margin: int = 0, auto_linear_norm: bool = False, cond_vec: Sequence[float] | None = None, cond_input_name: str | None = None, per_channel_mono: bool = True, task: str | None = None, rgb_mode: str = "independent", domain_mode: str = "auto", psf_input_name: str | None = None, psf_map: np.ndarray | None = None, tile_multiple: int = 1, content_sha: str | None = None, model_bytes: bytes | None = None, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Run tiled float32 inference using an ONNX model with optional CoreML acceleration, spatial PSF map, & invertible normalization.

[Source](../../../../../backend/engine/ai_onnx.py#L1795-L2038) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L459) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L210) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L76)

## `run_onnx_tiled._format_psf_batch`

```python
def _format_psf_batch(psf_tile: np.ndarray, batch_size: int) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1902-L1909)

## `run_onnx_tiled._infer_tile`

```python
def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_onnx.py#L1911-L1981)

## `build_ai_replay_params`

```python
def build_ai_replay_params(request_params: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]
```

> Centralize canonical, profile-independent replay parameters across all AI execution paths.

[Source](../../../../../backend/engine/ai_onnx.py#L2041-L2077)

## `run_ai_task`

```python
def run_ai_task( data: np.ndarray, task: str = "starless", model_name: str = "builtin", tile_size: int | None = None, overlap: int | None = None, blend_amount: float = 1.0, prefer_coreml: bool = True, pre_stretch: bool = False, profile: str | None = None, target_bg: float = 0.22, cond_vec: Sequence[float] | None = None, guard_margin: int | None = None, auto_linear_norm: bool | None = None, rgb_mode: str | None = None, domain_mode: str | None = None, psf_map: np.ndarray | None = None, force_fallback: bool = False, expected_sha256: str | None = None, required_engine: str | None = None, pinned_replay: bool = False, resolved_model_path: str | None = None, two_stage_residual: bool | None = None, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Run local ONNX tiled inference or builtin physical fallback engine.

[Source](../../../../../backend/engine/ai_onnx.py#L2080-L2468) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L84) · [Call site in test_v105.py](../../../../../backend/tests/test_v105.py#L226) · [Call site in test_v6.py](../../../../../backend/tests/test_v6.py#L80)

## `run_ai_task._matches_profile_cfg`

```python
def _matches_profile_cfg(resolved_path: Path, cfg: dict[str, Any]) -> bool
```

[Source](../../../../../backend/engine/ai_onnx.py#L2174-L2194)

## `run_ai_task._assert_model_profile_compatible`

```python
def _assert_model_profile_compatible(resolved_path: Path) -> None
```

> Case-insensitive + inode-verified guard accepting a profile's own declared model (incl. shared-weight external presets).

[Source](../../../../../backend/engine/ai_onnx.py#L2196-L2208)

## `download_onnx_model`

```python
def download_onnx_model( model_id: str | None = None, url: str | None = None, filename: str | None = None, timeout: float = 60.0, fetcher: Callable[[str], bytes] | None = None, ) -> dict[str, Any]
```

> Download, validate via onnxruntime (and optional SHA-256), and save an open-source ONNX model into models/.

[Source](../../../../../backend/engine/ai_onnx.py#L2570-L2612) · [Call site in test_v85.py](../../../../../backend/tests/test_v85.py#L166)
