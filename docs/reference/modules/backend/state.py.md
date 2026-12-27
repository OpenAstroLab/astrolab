# AstroLab reference for `backend/state.py`

[Function index](../../README.md) · [Source file](../../../../backend/state.py)

## `to_luminance`

```python
def to_luminance(data: np.ndarray) -> np.ndarray
```

> Convert a mono (H, W), 2-channel (H, W, 2), or RGB (H, W, 3) float32 image to luminance (H, W) (R32-P1-02).

[Source](../../../../backend/state.py#L35-L46)

## `_blend_exact_mask`

```python
def _blend_exact_mask(base: np.ndarray, processed: np.ndarray, mask_2d: np.ndarray) -> np.ndarray
```

> Blend processed into base using mask_2d in [0,1] with exact bit-accurate preservation where mask == 0.

[Source](../../../../backend/state.py#L49-L64)

## `_safe_portable_model_name`

```python
def _safe_portable_model_name(val: str) -> str
```

> Strip POSIX, Windows drive, and UNC absolute path prefixes cross-platform (R7-P1-08).

[Source](../../../../backend/state.py#L67-L79)

## `_mask_spec_has_semantic`

```python
def _mask_spec_has_semantic(spec: dict[str, Any] | None) -> bool
```

> Return True if spec is (or composes via intersect) a data-dependent sky/ground semantic mask.

[Source](../../../../backend/state.py#L82-L92)

## `_has_celestial_wcs`

```python
def _has_celestial_wcs(hdr: Mapping[str, Any] | None, shape: tuple[int, ...] = (100, 100)) -> bool
```

> Return True only when hdr contains a parseable primary celestial WCS (not scale-only PIXSCALE/EQUINOX cards) (R11-P1-01).

[Source](../../../../backend/state.py#L95-L103)

## `_has_any_celestial_wcs`

```python
def _has_any_celestial_wcs(hdr: Mapping[str, Any] | None, shape: tuple[int, ...] = (100, 100)) -> bool
```

> Return True when hdr contains a primary celestial WCS, any valid alternate celestial WCS (e.g. CTYPE1A), or a celestial -TAB lookup WCS (R23-P0-04, R28-P0-01).

[Source](../../../../backend/state.py#L112-L138)

## `_normalize_sig_value`

```python
def _normalize_sig_value(val: Any) -> Any
```

> Normalize JSON numbers (1.0 == 1, -0.0 == 0) recursively so JS JSON.stringify roundtrips preserve step signatures (R22-P0-01).

[Source](../../../../backend/state.py#L152-L170)

## `_normalize_sig_key`

```python
def _normalize_sig_key(key: Any) -> Any
```

> Canonicalize an anchor key across Python/JavaScript JSON roundtrips (incl. embedded JSON param strings & ints/floats) (R22-P0-01).

[Source](../../../../backend/state.py#L173-L193)

## `_sanitize_calibration_header`

```python
def _sanitize_calibration_header(hdr: Any) -> dict[str, Any] | None
```

> Strip non-WCS and path/email-bearing cards (e.g. FILENAME) from explicit SPCC/SPFC params['header'] (R22-P1-05).

[Source](../../../../backend/state.py#L196-L210)

## `_mask_array_digest`

```python
def _mask_array_digest(arr: np.ndarray | None) -> str | None
```

> Compute a deterministic 64-bit digest of an applied float32 mask array for exact masked-step WCS anchoring (R22-P0-02, R24-P0-04).

[Source](../../../../backend/state.py#L213-L221)

## `_image_content_fingerprint`

```python
def _image_content_fingerprint(arr: np.ndarray) -> str
```

> Compute a deterministic 64-bit content fingerprint of an image array so unsolved-origin recipe anchors never attach to flipped, rotated, or unrelated targets (R25-P0-02).

[Source](../../../../backend/state.py#L224-L232)

## `_raw_pixel_transform`

```python
def _raw_pixel_transform(meta_or_pt: Any) -> list[list[float]] | None
```

> Extract exact full-precision float64 2x3 affine pixel_transform matrix without rounding so export WCS simulation matches live replay (R24-P0-03).

[Source](../../../../backend/state.py#L235-L246)

## `_canonical_pixel_transform`

```python
def _canonical_pixel_transform(meta_or_pt: Any) -> list[list[float]] | None
```

> Extract canonical rounded 2x3 affine pixel_transform matrix for JS/Python JSON-invariant step signatures (R21-P0-04, R22-P0-01).

[Source](../../../../backend/state.py#L249-L254)

## `_canonical_step_sig`

```python
def _canonical_step_sig( enabled: bool, op: str, params: dict[str, Any] | None, in_shape: tuple[int, int], out_shape: tuple[int, int], *, pixel_transform: list[list[float]] | None = None, invalidate_wcs: bool = False, masked: bool = False, mask_digest: str | None = None, ) -> list[Any]
```

> Canonical JSON-serializable, path-free, JS-roundtrip-invariant signature of a single pipeline step (R18-P0-01..R24-P0-04).

[Source](../../../../backend/state.py#L257-L316)

## `_wcs_chain_anchor_key`

```python
def _wcs_chain_anchor_key(history: list["HistoryEntry"], upto_index: int) -> list[Any]
```

> Full-chain pipeline signature from history[0] through history[upto_index] (R19-P0-01, R21-P0-04, R22-P0-02, R24-P0-04).

[Source](../../../../backend/state.py#L319-L335)

## `HistoryEntry.__init__`

```python
def __init__( self, label: str, params: dict[str, Any], data: np.ndarray, op: str = "", enabled: bool = True, mask_snapshot: np.ndarray | None = None, mask_inverted: bool = False, mask_spec: dict[str, Any] | None = None, wcs: dict[str, Any] | None = None, calibration_wcs: dict[str, Any] | None = None, calibration_tracks_wcs: bool | None = None, anchored_wcs: dict[str, Any] | None = None, anchored_wcs_key: list[Any] | None = None, pixel_transform: list[list[float]] | None = None, invalidate_wcs: bool = False, mask_digest: str | None = None, anchored_calibration_wcs: dict[str, Any] | None = None, calibration_anchor_key: list[Any] | None = None, calibration_expected_input_wcs: dict[str, Any] | None = None, ) -> None
```

[Source](../../../../backend/state.py#L341-L398)

## `HistoryEntry.nbytes`

```python
def nbytes(self) -> int
```

[Source](../../../../backend/state.py#L401-L409)

## `HistoryEntry.is_mmapped`

```python
def is_mmapped(self) -> bool
```

[Source](../../../../backend/state.py#L412-L413)

## `HistoryEntry.data`

```python
def data(self) -> np.ndarray
```

[Source](../../../../backend/state.py#L416-L421) · [Call site in test_fits_regressions.py](../../../../backend/tests/test_fits_regressions.py#L189) · [Call site in test_v4.py](../../../../backend/tests/test_v4.py#L199)

## `HistoryEntry.data`

```python
def data(self, value: np.ndarray) -> None
```

[Source](../../../../backend/state.py#L424-L430) · [Call site in test_fits_regressions.py](../../../../backend/tests/test_fits_regressions.py#L189) · [Call site in test_v4.py](../../../../backend/tests/test_v4.py#L199)

## `HistoryEntry.offload_to_disk`

```python
def offload_to_disk(self, cache_dir: Path | None = None) -> bool
```

[Source](../../../../backend/state.py#L432-L451)

## `HistoryEntry.cleanup`

```python
def cleanup(self) -> None
```

[Source](../../../../backend/state.py#L453-L459)

## `SnapshotBranch.width`

```python
def width(self) -> int
```

[Source](../../../../backend/state.py#L477-L478) · [Call site in test_v110.py](../../../../backend/tests/test_v110.py#L62)

## `SnapshotBranch.height`

```python
def height(self) -> int
```

[Source](../../../../backend/state.py#L481-L482)

## `SnapshotBranch.channels`

```python
def channels(self) -> int
```

[Source](../../../../backend/state.py#L485-L486)

## `SnapshotBranch.summary`

```python
def summary(self) -> dict[str, Any]
```

[Source](../../../../backend/state.py#L488-L501) · [Call site in test_ai_blindtest.py](../../../../backend/tests/test_ai_blindtest.py#L279) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1998) · [Call site in test_v5.py](../../../../backend/tests/test_v5.py#L45)

## `SnapshotBranch.cleanup`

```python
def cleanup(self) -> None
```

[Source](../../../../backend/state.py#L503-L504)

## `lock_documents`

```python
def lock_documents(*docs: Document | None) -> Iterator[None]
```

> Acquire locks for one or more Documents in strict ascending doc.id order to eliminate ABBA deadlocks.

[Source](../../../../backend/state.py#L516-L531)

## `Document._bump_revision`

```python
def _bump_revision(self) -> None
```

[Source](../../../../backend/state.py#L566-L569) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1007)

## `Document.bump_mask_revision`

```python
def bump_mask_revision(self) -> None
```

[Source](../../../../backend/state.py#L571-L573)

## `Document._sync_mmap_cache`

```python
def _sync_mmap_cache(self) -> None
```

[Source](../../../../backend/state.py#L575-L593)

## `Document.__post_init__`

```python
def __post_init__(self) -> None
```

[Source](../../../../backend/state.py#L595-L607)

## `Document.height`

```python
def height(self) -> int
```

[Source](../../../../backend/state.py#L610-L611)

## `Document.width`

```python
def width(self) -> int
```

[Source](../../../../backend/state.py#L614-L615) · [Call site in test_v110.py](../../../../backend/tests/test_v110.py#L62)

## `Document.channels`

```python
def channels(self) -> int
```

[Source](../../../../backend/state.py#L618-L619)

## `Document.has_active_mask`

```python
def has_active_mask(self) -> bool
```

[Source](../../../../backend/state.py#L622-L623)

## `Document.refresh_auto_stf`

```python
def refresh_auto_stf(self) -> dict[str, list[float]]
```

> Recompute Auto-STF parameters from the current image data atomically under doc.lock.

[Source](../../../../backend/state.py#L625-L630) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1960)

## `Document.resolve_parametric_mask`

```python
def resolve_parametric_mask(self) -> np.ndarray | None
```

> Rasterize or retrieve cached 2D float32 mask for self.mask_spec.

[Source](../../../../backend/state.py#L632-L646)

## `Document._compute_captured_wcs_and_anchors`

```python
def _compute_captured_wcs_and_anchors( self, ) -> tuple[ dict[int, dict[str, Any]], dict[int, tuple[dict[str, Any] | None, list[Any] | None]], dict[int, tuple[dict[str, Any] | None, list[Any] | None, dict[str, Any] | None]], ]
```

> Compute pending WCS propagation across same-grid neighbors plus grid-change & calibration WCS anchors without mutating entries.

[Source](../../../../backend/state.py#L648-L718)

## `Document._compute_captured_wcs_and_anchors.changes_grid`

```python
def changes_grid(index: int) -> bool
```

[Source](../../../../backend/state.py#L666-L672)

## `Document._compute_captured_wcs_updates`

```python
def _compute_captured_wcs_updates(self) -> dict[int, dict[str, Any]]
```

[Source](../../../../backend/state.py#L720-L722)

## `Document.capture_current_wcs`

```python
def capture_current_wcs(self) -> None
```

[Source](../../../../backend/state.py#L724-L734)

## `Document._activate_history`

```python
def _activate_history(self, index: int, *, refresh_stf: bool = True) -> None
```

[Source](../../../../backend/state.py#L736-L745)

## `Document.push_history`

```python
def push_history( self, label: str, params: dict[str, Any], new_data: np.ndarray, op: str = "", mask_snapshot: np.ndarray | None = None, mask_inverted: bool = False, mask_spec: dict[str, Any] | None = None, mask_digest: str | None = None, meta: dict[str, Any] | None = None, wcs: dict[str, Any] | None = None, calibration_wcs: dict[str, Any] | None = None, calibration_tracks_wcs: bool | None = None, anchored_calibration_wcs: dict[str, Any] | None = None, calibration_anchor_key: list[Any] | None = None, calibration_expected_input_wcs: dict[str, Any] | None = None, ) -> None
```

> Commit new image state atomically under doc.lock and maintain bounded undo/redo history.

[Source](../../../../backend/state.py#L747-L884) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1488) · [Call site in test_v55.py](../../../../backend/tests/test_v55.py#L114)

## `Document.push_history._rebase_key`

```python
def _rebase_key(old_key: list[Any] | None, expected_len: int) -> list[Any] | None
```

[Source](../../../../backend/state.py#L845-L854)

## `Document.export_recipe`

```python
def export_recipe(self) -> dict[str, Any]
```

> Export current active enabled history chain as a shareable, lossless CLI/UI recipe JSON (preserving raster masks, stripping local paths).

[Source](../../../../backend/state.py#L886-L1134)

## `Document.export_recipe._get_origin_fp`

```python
def _get_origin_fp() -> str | None
```

[Source](../../../../backend/state.py#L920-L924)

## `Document._stage_replay`

```python
def _stage_replay( self, start_data: np.ndarray, start_wcs: dict[str, Any], entries: list[tuple[HistoryEntry, bool, dict[str, Any]]], *, rebuild_wcs: bool = True, snapshot_recovery_indices: set[int] | None = None, start_history_idx: int = 1, active_limit: int | None = None, recanonicalize_indices: set[int] | None = None, pending_anchors: dict[int, tuple[dict[str, Any] | None, list[Any] | None]] | None = None, pending_cal_anchors: dict[int, tuple[dict[str, Any] | None, list[Any] | None, dict[str, Any] | None]] | None = None, ) -> list[tuple[np.ndarray, dict[str, Any], bool, dict[str, Any] | None, dict[str, Any] | None, np.ndarray | None, bool | None, list[list[float]] | None, bool, bool, str | None]]
```

> Execute replay into staged outputs without mutating existing HistoryEntry objects or copying downstream RAM.

[Source](../../../../backend/state.py#L1136-L1357)

## `Document.replay_pipeline`

```python
def replay_pipeline( self, start: int = 1, *, rebuild_wcs: bool = True, snapshot_recovery_indices: set[int] | None = None, active_limit: int | None = None, refresh_stf: bool = True, ) -> None
```

> Re-execute all enabled steps from history[start - 1] transactionally so failed replays leave state intact.

[Source](../../../../backend/state.py#L1359-L1408) · [Call site in test_v90.py](../../../../backend/tests/test_v90.py#L355)

## `Document.toggle_step`

```python
def toggle_step(self, index: int) -> bool
```

> Mute/unmute a step >= 1 and recompute downstream snapshots transactionally with concurrency revision check.

[Source](../../../../backend/state.py#L1410-L1471)

## `Document.edit_step`

```python
def edit_step(self, index: int, new_params: dict[str, Any]) -> bool
```

> Update parameters of an earlier step transactionally (preserving & recanonicalizing AI replay pins).

[Source](../../../../backend/state.py#L1473-L1569)

## `Document.delete_step`

```python
def delete_step(self, index: int) -> bool
```

> Delete a step >= 1 transactionally with concurrency revision check (concurrent double-delete rejected).

[Source](../../../../backend/state.py#L1571-L1618)

## `Document.create_snapshot`

```python
def create_snapshot( self, name: str | None = None, viewport_adjust: dict[str, float] | None = None, ) -> SnapshotBranch
```

> Save a non-destructive virtual copy / snapshot branch of the current state.

[Source](../../../../backend/state.py#L1620-L1654) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1479)

## `Document.get_snapshot`

```python
def get_snapshot(self, snap_id: str) -> SnapshotBranch
```

[Source](../../../../backend/state.py#L1656-L1661)

## `Document.restore_snapshot`

```python
def restore_snapshot(self, snap_id: str) -> SnapshotBranch
```

> Switch current document state to the target snapshot branch.

[Source](../../../../backend/state.py#L1663-L1677) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1480)

## `Document.delete_snapshot`

```python
def delete_snapshot(self, snap_id: str) -> bool
```

[Source](../../../../backend/state.py#L1679-L1686)

## `Document.get_version_data`

```python
def get_version_data(self, version: str = "current") -> np.ndarray
```

> Return the current, previous, initial, historical, or snapshot image array.

[Source](../../../../backend/state.py#L1688-L1706)

## `Document.undo`

```python
def undo(self) -> bool
```

[Source](../../../../backend/state.py#L1708-L1714) · [Call site in test_v55.py](../../../../backend/tests/test_v55.py#L123)

## `Document.redo`

```python
def redo(self) -> bool
```

[Source](../../../../backend/state.py#L1716-L1722)

## `Document.jump_history`

```python
def jump_history(self, index: int) -> bool
```

[Source](../../../../backend/state.py#L1724-L1730) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L614)

## `Document.cleanup_all`

```python
def cleanup_all(self) -> None
```

[Source](../../../../backend/state.py#L1732-L1743)

## `Document.summary`

```python
def summary(self) -> dict[str, Any]
```

[Source](../../../../backend/state.py#L1745-L1808) · [Call site in test_ai_blindtest.py](../../../../backend/tests/test_ai_blindtest.py#L279) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1998) · [Call site in test_v5.py](../../../../backend/tests/test_v5.py#L45)

## `WorkspaceState.__init__`

```python
def __init__(self) -> None
```

[Source](../../../../backend/state.py#L1814-L1816)

## `WorkspaceState.cache_stats`

```python
def cache_stats(self) -> dict[str, Any]
```

[Source](../../../../backend/state.py#L1818-L1846) · [Call site in test_v55.py](../../../../backend/tests/test_v55.py#L120)

## `WorkspaceState.create_document`

```python
def create_document( self, name: str, data: np.ndarray, header: dict[str, Any] | None = None, stf_enabled: bool = True, stf_linked: bool = True, source_path: str | None = None, raw_bytes_for_redecode: bytes | None = None, ) -> Document
```

[Source](../../../../backend/state.py#L1848-L1878) · [Call site in test_ai_blindtest.py](../../../../backend/tests/test_ai_blindtest.py#L47) · [Call site in test_delivery_regressions.py](../../../../backend/tests/test_delivery_regressions.py#L301) · [Call site in test_nightscape_pack.py](../../../../backend/tests/test_nightscape_pack.py#L365)

## `WorkspaceState.get_doc`

```python
def get_doc(self, doc_id: str) -> Document
```

[Source](../../../../backend/state.py#L1880-L1884) · [Call site in test_ai_blindtest.py](../../../../backend/tests/test_ai_blindtest.py#L329) · [Call site in test_delivery_regressions.py](../../../../backend/tests/test_delivery_regressions.py#L328) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L370)

## `WorkspaceState.delete_doc`

```python
def delete_doc(self, doc_id: str) -> None
```

[Source](../../../../backend/state.py#L1886-L1913) · [Call site in test_ai_blindtest.py](../../../../backend/tests/test_ai_blindtest.py#L334) · [Call site in test_delivery_regressions.py](../../../../backend/tests/test_delivery_regressions.py#L63) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L328)

## `WorkspaceState.lock_with_mask`

```python
def lock_with_mask(self, doc: Document) -> Iterator[Document | None]
```

> Acquire locks on doc and its currently attached mask_doc (if any) in canonical doc.id order (deadlock-free).

[Source](../../../../backend/state.py#L1916-L1926)

## `WorkspaceState._resolve_mask_locked`

```python
def _resolve_mask_locked(self, doc: Document, mask_doc: Document | None, *, strict: bool = True) -> np.ndarray | None
```

> Resolve active 2D float32 mask while caller ALREADY holds workspace.lock_with_mask(doc).

[Source](../../../../backend/state.py#L1928-L1967)

## `WorkspaceState.resolve_mask`

```python
def resolve_mask(self, doc: Document, *, strict: bool = True) -> np.ndarray | None
```

> Return active 2D float32 mask array matching doc's dimensions; raises MaskMismatchError on grid mismatch when strict=True.

[Source](../../../../backend/state.py#L1969-L1972) · [Call site in test_openastroai_plugin.py](../../../../backend/tests/test_openastroai_plugin.py#L1408)

## `WorkspaceState.effective_mask_state`

```python
def effective_mask_state(self, doc: Document) -> tuple[int, str | None, int | None]
```

> Return (doc.mask_revision, doc.mask_doc_id, attached_mask_doc.revision) atomically under ordered doc+mask locks.

[Source](../../../../backend/state.py#L1974-L1978)

## `WorkspaceState.snapshot_for_mutation`

```python
def snapshot_for_mutation(self, doc: Document) -> tuple[np.ndarray, int, tuple[int, str | None, int | None]]
```

> Atomically capture (data_copy, revision, effective_mask_state) under ordered doc+mask locks.

[Source](../../../../backend/state.py#L1980-L1984)

## `WorkspaceState.apply_with_mask`

```python
def apply_with_mask( self, doc: Document, label: str, params: dict[str, Any], new_data: np.ndarray, respect_mask: bool = True, op: str = "", meta: dict[str, Any] | None = None, expected_revision: int | None = None, expected_mask_state: tuple[int, str | None, int | None] | None = None, ) -> Document
```

> Blend new_data with doc.data if a mask is active (exact 0-delta outside mask), synchronized under ordered doc+mask locks.

[Source](../../../../backend/state.py#L1986-L2039)
