# AstroLab reference for `backend/engine/io_handler.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/io_handler.py)

## `_normalize_array_to_float32`

```python
def _normalize_array_to_float32( arr: np.ndarray, *, preserve_linear: bool = True, reject_nonfinite: bool = False, bunit: str | None = None, ) -> np.ndarray
```

> Normalize integer or floating array to float32 in [0.0, 1.0] with exact 41c41e1 dtype/format parity across FITS, TIFF, XISF, and RAW (R17-P1-03..R23-P1-04).

[Source](../../../../../backend/engine/io_handler.py#L57-L99)

## `_normalize_shape`

```python
def _normalize_shape( arr: np.ndarray, *, fits_planar: bool = False, force_planar: bool = False, force_interleaved: bool = False, ) -> np.ndarray
```

> Convert FITS/planar/interleaved arrays to (H, W) or (H, W, C) with exact 41c41e1 multi-sample parity plus explicit CTYPE axis layout & 4D singleton fixes (R15-P1-04..R31-P1-02).

[Source](../../../../../backend/engine/io_handler.py#L102-L150)

## `_first_fits_image`

```python
def _first_fits_image(hdul: fits.HDUList) -> Any
```

[Source](../../../../../backend/engine/io_handler.py#L153-L157)

## `_write_fits_image`

```python
def _write_fits_image(data: np.ndarray, header: fits.Header) -> bytes: # The data array already has physical pixel values. The new HDU writes its own # storage scaling, axes and size, independent of the original representation.
```

[Source](../../../../../backend/engine/io_handler.py#L175-L183)

## `convert_fits_bytes`

```python
def convert_fits_bytes(raw_bytes: bytes) -> bytes
```

> Preserve multi-HDU FITS intact and retain physical units for single images.

[Source](../../../../../backend/engine/io_handler.py#L186-L195)

## `_hash_fits_aux_hdus`

```python
def _hash_fits_aux_hdus(hdul: fits.HDUList, target_hdu: Any) -> str
```

> Compute a deterministic 64-bit blake2b payload hash over ALL header cards (incl. TSCAL*/TZERO*/BSCALE/BZERO/TDIM*) and ALL data bytes (incl. variable-length PD()/QD() BinTable heap arrays) of auxiliary FITS extensions (R27-P0-01, R28-P0-02, R29-P0-01).

[Source](../../../../../backend/engine/io_handler.py#L198-L242)

## `_hash_fits_aux_hdus._hash_ndarray`

```python
def _hash_ndarray(hasher: Any, a: np.ndarray) -> None
```

[Source](../../../../../backend/engine/io_handler.py#L202-L211)

## `_astropy_has_active_aux_distortion`

```python
def _astropy_has_active_aux_distortion(target_hdu: Any, hdul: fits.HDUList) -> bool
```

> Query Astropy's own WCS loader directly as the ground-truth oracle for auxiliary HDU distortions (AXISCORR=1/2/T/(1,0), EXTVER, D2IMARR, WCSDVARR, CPDIS/CQDIS, and -TAB) (R27-P0-01..R34-P0-04).

[Source](../../../../../backend/engine/io_handler.py#L254-L283)

## `_classify_fits_3d_layout`

```python
def _classify_fits_3d_layout(header: dict[str, Any]) -> tuple[str, bool]
```

> Classify 3D FITS pixel-axis layout as ('planar'|'interleaved'|'unknown', explicit_p1_channel) using Astropy's axis_correlation_matrix (handling modern PC/CD, legacy PC00i00j/CD00i00j, CROTA, and alternate 'A'..'Z' WCS versions) with an exact matrix fallback (R29-P1-01..R34-P1-01).

[Source](../../../../../backend/engine/io_handler.py#L286-L386)

## `_remap_interleaved_fits_header_to_planar`

```python
def _remap_interleaved_fits_header_to_planar(header: dict[str, Any]) -> dict[str, Any]
```

> Remap FITS WCS axis numbers from interleaved (1=channel, 2=X, 3=Y) to planar (1=X, 2=Y, 3=channel) across primary, alternate, and legacy PC/CD WCS cards when exporting planar (C, H, W) FITS (R32-P1-01..R34-P0-03).

[Source](../../../../../backend/engine/io_handler.py#L389-L413)

## `_load_fits`

```python
def _load_fits( source: io.BytesIO | Path, *, normalize: bool = True, preserve_linear: bool = True, reject_nonfinite: bool = False, ) -> tuple[np.ndarray, dict[str, Any]]
```

[Source](../../../../../backend/engine/io_handler.py#L416-L474)

## `_load_xisf`

```python
def _load_xisf( raw_bytes: bytes, *, preserve_linear: bool = True, reject_nonfinite: bool = False, ) -> tuple[np.ndarray, dict[str, Any]]
```

[Source](../../../../../backend/engine/io_handler.py#L477-L552)

## `_ratio_to_float`

```python
def _ratio_to_float(val: Any) -> float | None
```

> Convert EXIF rational tuple, IFDRational, or scalar into float.

[Source](../../../../../backend/engine/io_handler.py#L555-L568)

## `_tiff_numeric_values`

```python
def _tiff_numeric_values(tag: tifffile.TiffTag) -> list[float | None]
```

[Source](../../../../../backend/engine/io_handler.py#L571-L578)

## `_apply_exif_fields`

```python
def _apply_exif_fields(meta: dict[str, Any], tags: dict[str, Any]) -> None
```

> Populate standardized FITS-style header fields from TIFF/EXIF tags.

[Source](../../../../../backend/engine/io_handler.py#L581-L625)

## `_extract_raw_metadata`

```python
def _extract_raw_metadata(raw_bytes: bytes, raw_obj: Any, ext: str) -> dict[str, Any]
```

> Extract sensor parameters (Bayer pattern, bit depth, WB) and EXIF tags from camera RAW.

[Source](../../../../../backend/engine/io_handler.py#L628-L734) · [Call site in test_raw_formats.py](../../../../../backend/tests/test_raw_formats.py#L81)

## `enrich_header_optics`

```python
def enrich_header_optics(meta: dict[str, Any], width: int, height: int) -> None
```

> Resolve sensor pixel pitch (XPIXSZ um) and estimated WCS pixel scale from EXIF model / 35mm focal.

[Source](../../../../../backend/engine/io_handler.py#L771-L803)

## `build_exif_card`

```python
def build_exif_card(header: dict[str, Any], width: int = 0, height: int = 0) -> dict[str, Any] | None
```

> Build structured camera/telescope EXIF metadata card for UI sidebar and WCS solver autofill.

[Source](../../../../../backend/engine/io_handler.py#L806-L854)

## `apply_camera_wb_and_matrix`

```python
def apply_camera_wb_and_matrix( rgb: np.ndarray, cam_wb: tuple[float, float, float] | list[float] | None = None, color_matrix: np.ndarray | None = None, ) -> np.ndarray
```

> Apply linear As-Shot White Balance multipliers and optional 3x3 camera->sRGB color matrix without green cast.

[Source](../../../../../backend/engine/io_handler.py#L857-L887)

## `_parse_camwb_str`

```python
def _parse_camwb_str(wb_str: str | None) -> list[float] | None
```

[Source](../../../../../backend/engine/io_handler.py#L890-L899)

## `_try_decode_dng_tiff_fallback`

```python
def _try_decode_dng_tiff_fallback( raw_bytes: bytes, ext: str, mode: str, ) -> tuple[np.ndarray, dict[str, Any]] | None
```

> Fallback decoder for uncompressed 16-bit DNG / TIFF-RAW containers.

[Source](../../../../../backend/engine/io_handler.py#L902-L984)

## `load_image_bytes`

```python
def load_image_bytes( filename: str, raw_bytes: bytes, raw_cfa: bool = False, raw_mode: str | None = None, *, preserve_linear: bool = True, reject_nonfinite: bool = False, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Decode FITS, XISF, TIFF, PNG/JPG, or RAW bytes into (float32 array, header dict).

[Source](../../../../../backend/engine/io_handler.py#L987-L1138) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L576) · [Call site in test_all.py](../../../../../backend/tests/test_all.py#L56) · [Call site in test_cli_extensions.py](../../../../../backend/tests/test_cli_extensions.py#L100)

## `load_calibration_frame`

```python
def load_calibration_frame(path: Path, filename: str, *, raw_cfa: bool = False) -> tuple[np.ndarray, dict[str, Any], float | None]
```

> Read a WBPP input and indicate the minimum common FITS scale, if applicable.

[Source](../../../../../backend/engine/io_handler.py#L1141-L1156)

## `_build_xisf_bytes`

```python
def _build_xisf_bytes(data: np.ndarray, header: dict[str, Any]) -> bytes
```

> Serialize float32 image to uncompressed XISF 1.0 monolithic binary.

[Source](../../../../../backend/engine/io_handler.py#L1159-L1196)

## `_xml_esc`

```python
def _xml_esc(s: str) -> str
```

[Source](../../../../../backend/engine/io_handler.py#L1199-L1205)

## `get_icc_profile_bytes`

```python
def get_icc_profile_bytes(profile_name: str = "srgb") -> bytes | None
```

> Resolve macOS ColorSync or PIL ICC profile bytes ('srgb', 'display_p3', 'adobergb', 'none').

[Source](../../../../../backend/engine/io_handler.py#L1208-L1226)

## `export_image_bytes`

```python
def export_image_bytes( data: np.ndarray, header: dict[str, Any], fmt: str, stf_enabled: bool = False, stf_params: dict[str, list[float]] | None = None, icc_profile: str = "srgb", ) -> tuple[bytes, str, str]
```

> Export image to requested format with optional ICC color profile, returning (bytes, media_type, ext).

[Source](../../../../../backend/engine/io_handler.py#L1229-L1314) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L61) · [Call site in test_all.py](../../../../../backend/tests/test_all.py#L55) · [Call site in test_cli_extensions.py](../../../../../backend/tests/test_cli_extensions.py#L16)

## `generate_synthetic_nebula`

```python
def generate_synthetic_nebula(width: int = 960, height: int = 640, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]
```

> Generate a realistic linear 32-bit deep-sky emission nebula frame with gradient, stars, and noise.

[Source](../../../../../backend/engine/io_handler.py#L1317-L1400) · [Call site in test_all.py](../../../../../backend/tests/test_all.py#L47) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L99) · [Call site in test_v3.py](../../../../../backend/tests/test_v3.py#L38)

## `generate_synthetic_stack_dataset`

```python
def generate_synthetic_stack_dataset( width: int = 512, height: int = 384, n_lights: int = 5, seed: int = 7, ) -> dict[str, Any]
```

> Generate synthetic Light/Dark/Flat/Bias frames with shifts, rotation, and a satellite trail.

[Source](../../../../../backend/engine/io_handler.py#L1403-L1491) · [Call site in test_all.py](../../../../../backend/tests/test_all.py#L177) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L38)
