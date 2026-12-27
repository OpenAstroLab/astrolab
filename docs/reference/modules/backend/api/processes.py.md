# AstroLab reference for `backend/api/processes.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/api/processes.py)

## `_doc`

```python
def _doc(doc_id: str) -> Document
```

[Source](../../../../../backend/api/processes.py#L62-L66)

## `_commit`

```python
def _commit( doc: Document, label: str, params: dict[str, Any], out: Any, respect_mask: bool = True, op: str = "", meta: dict[str, Any] | None = None, *, expected_revision: int | None = None, expected_mask_state: tuple[int, str | None, int | None] | None = None, disable_stf: bool = False, ) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L69-L99)

## `_strip_doc_id`

```python
def _strip_doc_id(d: dict[str, Any]) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L102-L103)

## `run_abe`

```python
def run_abe(req: ABERequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L364-L384)

## `run_dbe_auto_samples`

```python
def run_dbe_auto_samples(req: DBEAutoRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L388-L393)

## `run_dbe`

```python
def run_dbe(req: DBERequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L397-L426)

## `run_gradient_correction`

```python
def run_gradient_correction(req: GCRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L430-L450)

## `run_bg_neutral`

```python
def run_bg_neutral(req: BGNeutralRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L454-L469)

## `run_color_calib`

```python
def run_color_calib(req: ColorCalibRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L473-L488)

## `run_spcc`

```python
def run_spcc(req: SPCCRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L492-L515)

## `run_nbn`

```python
def run_nbn(req: NBNRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L519-L543)

## `run_scnr`

```python
def run_scnr(req: SCNRRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L547-L562)

## `run_channel_extract`

```python
def run_channel_extract(req: ChannelExtractRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L566-L576)

## `run_channel_combine`

```python
def run_channel_combine(req: ChannelCombineRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L580-L599)

## `run_histogram`

```python
def run_histogram(req: HistogramRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L603-L615)

## `run_curves`

```python
def run_curves(req: CurvesRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L619-L634)

## `run_arcsinh`

```python
def run_arcsinh(req: ArcsinhRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L638-L650)

## `run_ghs`

```python
def run_ghs(req: GHSRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L654-L666)

## `run_mas`

```python
def run_mas(req: MASRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L670-L685)

## `run_hdrmt`

```python
def run_hdrmt(req: HDRMTRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L689-L701)

## `run_lhe`

```python
def run_lhe(req: LHERequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L705-L717)

## `_safe_identifier`

```python
def _safe_identifier(name: str) -> str
```

[Source](../../../../../backend/api/processes.py#L720-L725)

## `run_pixelmath`

```python
def run_pixelmath(req: PixelMathRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L729-L773)

## `run_local_mask_attach`

```python
def run_local_mask_attach(req: LocalMaskSpecRequest) -> dict[str, Any]
```

> Attach a lightweight parametric or semantic Sky-Ground mask directly to target document.

[Source](../../../../../backend/api/processes.py#L777-L806)

## `run_mask_create`

```python
def run_mask_create(req: MaskCreateRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L810-L890)

## `run_mask_attach`

```python
def run_mask_attach(req: MaskAttachRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L894-L909)

## `run_mask_detach`

```python
def run_mask_detach(req: dict[str, str]) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L913-L920)

## `run_mlt`

```python
def run_mlt(req: MLTRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L924-L936)

## `run_deconvolution`

```python
def run_deconvolution(req: DeconvRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L940-L954)

## `run_star_reduction`

```python
def run_star_reduction(req: StarReduceRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L958-L970)

## `run_star_separate`

```python
def run_star_separate(req: StarSeparateRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L974-L987)

## `run_star_recombine`

```python
def run_star_recombine(req: StarRecombineRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L991-L1001)

## `run_auto_pipeline`

```python
def run_auto_pipeline(req: AutoPipelineRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L1005-L1042)

## `run_recipe_steps`

```python
def run_recipe_steps(req: RecipeRunRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L1046-L1251)

## `run_recipe_steps._is_geometric_mask_spec`

```python
def _is_geometric_mask_spec(spec: dict[str, Any] | None) -> bool
```

[Source](../../../../../backend/api/processes.py#L1095-L1104)

## `run_recipe_steps._has_semantic_mask_spec`

```python
def _has_semantic_mask_spec(spec: dict[str, Any] | None) -> bool
```

[Source](../../../../../backend/api/processes.py#L1106-L1115)

## `run_recipe_steps._resolve_active_step_mask`

```python
def _resolve_active_step_mask(cur_arr: Any, step_label: str) -> tuple[Any, bool]: # Data-dependent semantic masks (sky_ground) must recompute against the live step input `cur_arr` (R12-P1-02)
```

[Source](../../../../../backend/api/processes.py#L1120-L1137)

## `get_process_catalog`

```python
def get_process_catalog() -> dict[str, Any]
```

> Return all registered processes and parameter schemas.

[Source](../../../../../backend/api/processes.py#L1269-L1271)

## `run_generic_process`

```python
def run_generic_process(req: GenericProcessRequest) -> dict[str, Any]
```

> Execute any standardized process from PROCESS_REGISTRY and commit atomically with stale-revision guard (P0-01).

[Source](../../../../../backend/api/processes.py#L1275-L1310)

## `preview_generic_process`

```python
def preview_generic_process(req: LivePreviewRequest) -> Response
```

> Non-destructive real-time preview (full downsampled or 1:1 native pixel ROI).

[Source](../../../../../backend/api/processes.py#L1314-L1412)

## `get_dynamic_psf`

```python
def get_dynamic_psf(req: dict[str, str]) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L1416-L1418)

## `run_clone_stamp`

```python
def run_clone_stamp(req: CloneStampRequest) -> dict[str, Any]
```

[Source](../../../../../backend/api/processes.py#L1422-L1436)
