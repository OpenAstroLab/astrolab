# AstroLab reference for `backend/engine/pipeline.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/pipeline.py)

## `_strip_lookup_cards`

```python
def _strip_lookup_cards(wcs: Mapping[str, Any] | None) -> dict[str, Any]
```

> Return image_wcs without FITS Paper IV distortion-table lookup keywords (D2IM*/CPDIS*/DP*/DQ*) (R26-P0-01).

[Source](../../../../../backend/engine/pipeline.py#L22-L24)

## `_wcs_lookup_digest`

```python
def _wcs_lookup_digest(wcs: Mapping[str, Any] | None) -> str | None
```

> Compute a privacy-safe 64-bit digest over all active FITS distortion-table lookup cards (incl. AXISCORR in {1,2} with aux HDU & _WCS_AUX_HDU_HASH, ignoring inactive AXISCORR) (R26-P0-01, R31-P0-02).

[Source](../../../../../backend/engine/pipeline.py#L27-L47)

## `_wcs_matches_with_lookup`

```python
def _wcs_matches_with_lookup( expected_wcs: Mapping[str, Any] | None, expected_lookup_digest: str | None, actual_wcs: Mapping[str, Any] | None, ) -> bool
```

> Verify both non-lookup WCS equivalence and exact distortion-table lookup digest parity (preventing cross-contamination between lookup-table and table-free FITS without exporting PII-bearing DP* cards) (R26-P0-01).

[Source](../../../../../backend/engine/pipeline.py#L50-L64)

## `_wcs_dicts_equivalent`

```python
def _wcs_dicts_equivalent(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> bool
```

> Compare two FITS WCS header mappings with exact float64 equality on unmodified cards (CRVAL, SIP, PV, LONPOLE, etc.) and tight 1e-12 rounding tolerance only on transform-recomputed CRPIX/CD/PIXSCALE (R21-P0-05..R27-P0-03).

[Source](../../../../../backend/engine/pipeline.py#L67-L90)

## `_recipe_needs_origin_fp`

```python
def _recipe_needs_origin_fp(steps: list[dict[str, Any]]) -> bool
```

> Return True when any step carries an unsolved-origin expected_origin_fp guard (R25-P0-02).

[Source](../../../../../backend/engine/pipeline.py#L93-L102)

## `resolve_recipe_step_wcs_before`

```python
def resolve_recipe_step_wcs_before( op: str, params: dict[str, Any], step: dict[str, Any], cur_shape: tuple[int, ...], cur_wcs: dict[str, Any], base_non_wcs: dict[str, Any], init_shape: list[int], orig_wcs: dict[str, Any], chain_sigs: list[list[Any]], *, target_was_solved: bool | None = None, orig_fp: str | None = None, target_has_prior_geometry: bool = False, ) -> tuple[dict[str, Any], dict[str, Any] | None, bool, tuple[list[Any], dict[str, Any], dict[str, Any]] | None]
```

> Resolve effective SPCC/SPFC run_params and calibration metadata without mutating target WCS (R20-P0-01..R25-P0-02).

[Source](../../../../../backend/engine/pipeline.py#L105-L197)

## `resolve_recipe_step_wcs_before._unsolved_origin_matches`

```python
def _unsolved_origin_matches(obj: dict[str, Any]) -> bool
```

[Source](../../../../../backend/engine/pipeline.py#L130-L141)

## `resolve_recipe_step_wcs_after`

```python
def resolve_recipe_step_wcs_after( step: dict[str, Any], op: str, params: dict[str, Any], before_shape: tuple[int, ...], after_shape: tuple[int, ...], cur_wcs: dict[str, Any], meta: dict[str, Any] | None, masked: bool, init_shape: list[int], orig_wcs: dict[str, Any], chain_sigs: list[list[Any]], *, target_was_solved: bool | None = None, mask_digest: str | None = None, orig_fp: str | None = None, target_has_prior_geometry: bool = False, ) -> tuple[dict[str, Any], tuple[dict[str, Any], list[Any]] | None]
```

> Update live WCS after a recipe step and apply a step-scoped wcs_anchor ONLY when exact chain + transform + mask digest + origin match (R20-P0-02..R25-P0-02).

[Source](../../../../../backend/engine/pipeline.py#L200-L273)

## `_rasterize_step_mask_array`

```python
def _rasterize_step_mask_array( data: np.ndarray, mask_spec: dict[str, Any], mask_inverted: bool, ) -> np.ndarray
```

> Rasterize an exported recipe step's mask_spec into a float32 mask array matching data.shape[:2].

[Source](../../../../../backend/engine/pipeline.py#L322-L333)

## `apply_single_step`

```python
def apply_single_step( data: np.ndarray, op: str, params: dict[str, Any] | None = None, *, mask_spec: dict[str, Any] | None = None, mask_inverted: bool = False, ) -> tuple[np.ndarray, dict[str, Any]]
```

> Execute one canonical processing operation via the centralized Process Registry (honoring optional exported mask_spec).

[Source](../../../../../backend/engine/pipeline.py#L336-L357)

## `execute_recipe`

```python
def execute_recipe( data: np.ndarray, steps: list[dict[str, Any]], *, header: MutableMapping[str, Any] | None = None, ) -> tuple[np.ndarray, list[dict[str, Any]]]
```

> Run a list of recipe steps sequentially (honoring exported mask_spec/mask_inverted, Mapping/fits.Header headers, and chain-scoped WCS anchors) and return (result, execution_log).

[Source](../../../../../backend/engine/pipeline.py#L360-L433) · [Call site in process_registry_demo.py](../../../../../examples/process_registry_demo.py#L44) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L888) · [Call site in test_v2.py](../../../../../backend/tests/test_v2.py#L175)
