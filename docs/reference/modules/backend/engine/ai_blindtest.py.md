# AstroLab reference for `backend/engine/ai_blindtest.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/ai_blindtest.py)

## `_resolve_writable_dir`

```python
def _resolve_writable_dir(sub_rel: str, app_support_sub: str) -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L54-L62)

## `_resolve_default_data_dir`

```python
def _resolve_default_data_dir() -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L65-L66)

## `_resolve_default_export_dir`

```python
def _resolve_default_export_dir() -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L69-L70)

## `_normalize_blindtest_array`

```python
def _normalize_blindtest_array(arr: np.ndarray, *, name: str = "图像") -> np.ndarray
```

> Validate finiteness, non-empty dimensions, and supported channel layouts (stripping alpha).

[Source](../../../../../backend/engine/ai_blindtest.py#L100-L118)

## `_to_rgb_float`

```python
def _to_rgb_float(arr: np.ndarray) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_blindtest.py#L121-L129)

## `_align_pair_shape`

```python
def _align_pair_shape(ref: np.ndarray, other: np.ndarray) -> np.ndarray
```

> Match spatial and channel dimensionality of ``other`` to ``ref``; raise ValueError on HxW mismatch.

[Source](../../../../../backend/engine/ai_blindtest.py#L132-L142)

## `_downsample_for_preview`

```python
def _downsample_for_preview(arr: np.ndarray, max_dim: int) -> np.ndarray
```

> Downsample large arrays before STF/diff rendering to avoid 42MP float32 spikes.

[Source](../../../../../backend/engine/ai_blindtest.py#L145-L157)

## `_sanitize_roi`

```python
def _sanitize_roi(roi: dict[str, Any], w: int, h: int, idx: int) -> dict[str, Any]
```

> Validate and clamp a single ROI to exact half-open pixel bounds within [0, w) x [0, h).

[Source](../../../../../backend/engine/ai_blindtest.py#L160-L185)

## `compute_shared_stf_params`

```python
def compute_shared_stf_params(source: np.ndarray, *, strong: bool = False) -> dict[str, list[float]]
```

> Compute a single shared STF on the alpha-stripped source image so Left, Right, and Source stretch identically.

[Source](../../../../../backend/engine/ai_blindtest.py#L188-L198)

## `compute_candidate_metrics`

```python
def compute_candidate_metrics(source: np.ndarray, candidate: np.ndarray) -> dict[str, Any]
```

> Compute fast objective image metrics on linear float32 data (revealed after unblinding).

[Source](../../../../../backend/engine/ai_blindtest.py#L201-L236)

## `render_view_png`

```python
def render_view_png( arr: np.ndarray, *, stf_params: dict[str, list[float]] | None, stretch: str = "shared_stf", max_dim: int = 1600, ) -> bytes
```

> Render a float32 image using shared STF or linear scaling into a PNG byte payload.

[Source](../../../../../backend/engine/ai_blindtest.py#L239-L257)

## `render_diff_png`

```python
def render_diff_png( img_a: np.ndarray, img_b: np.ndarray, *, gain: float = 8.0, max_dim: int = 1600, diff_mode: str = "luminance", ) -> bytes
```

> Render a signed residual map ``(A - B) * gain``.
>
>     - ``luminance``: strict diverging signed luminance palette (cyan = A > B, amber = B > A, slate = equal).
>     - ``chromatic``: amplified signed RGB residual centered at 0.5 for per-channel color-shift inspection.

[Source](../../../../../backend/engine/ai_blindtest.py#L260-L302) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L340)

## `compute_rig_hash`

```python
def compute_rig_hash(rig_meta: dict[str, Any] | None, header: Mapping[str, Any] | None = None) -> str
```

> Compute a v2 hardware rig hash requiring BOTH non-empty string telescope and camera.

[Source](../../../../../backend/engine/ai_blindtest.py#L305-L316) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L1073)

## `_content_fingerprint`

```python
def _content_fingerprint(arr: np.ndarray) -> str
```

> Fast deterministic content digest of float32 pixel buffer for workspace document identity.

[Source](../../../../../backend/engine/ai_blindtest.py#L319-L325)

## `compute_candidate_identity`

```python
def compute_candidate_identity( label: str, meta: dict[str, Any] | None, *, data: np.ndarray | None = None, ) -> tuple[str, dict[str, Any]]
```

> Build a stable candidate ID & compact provenance dict with exact IEEE-754 float32 cond encoding and content identity.

[Source](../../../../../backend/engine/ai_blindtest.py#L328-L377) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L507)

## `_update_crop_header_wcs`

```python
def _update_crop_header_wcs( source_header: dict[str, Any], *, before_shape: tuple[int, ...], after_shape: tuple[int, ...], x0: int, y0: int, ) -> dict[str, Any]
```

> Translate FITS WCS cards for a crop origin (x0, y0) using image_wcs/replace_image_wcs cleanly.

[Source](../../../../../backend/engine/ai_blindtest.py#L380-L413) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L579)

## `_has_email`

```python
def _has_email(val: str) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L476-L484)

## `_redact_emails`

```python
def _redact_emails(val: str) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L487-L496)

## `_is_safe_shareable_fits_key`

```python
def _is_safe_shareable_fits_key(ku: str) -> bool
```

> Return True only for exact standard scientific/optical/exposure/WCS FITS keywords safe for anonymous case-pack export (R18-P1-03, R19-P1-03, R20-P1-04).

[Source](../../../../../backend/engine/ai_blindtest.py#L499-L505)

## `_find_relative_file_path_spans`

```python
def _find_relative_file_path_spans(text: str) -> list[tuple[int, int, int]]
```

> Return non-overlapping (start, last_slash, end) spans for relative multi-segment file paths in strictly O(N) time (R29-P1-02, R31-P1-03).

[Source](../../../../../backend/engine/ai_blindtest.py#L554-L684)

## `_has_relative_file_path`

```python
def _has_relative_file_path(text: str) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L687-L688)

## `_scrub_relative_file_paths`

```python
def _scrub_relative_file_paths(text: str) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L691-L702)

## `_unquote_twice`

```python
def _unquote_twice(val: str) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L723-L732)

## `_looks_like_local_path_no_http`

```python
def _looks_like_local_path_no_http(val: str) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L735-L759)

## `_url_has_sensitive_payload`

```python
def _url_has_sensitive_payload(url: str) -> bool
```

> Return True when an HTTP/HTTPS URL embeds credentials, emails (raw/Unicode/percent-encoded), or local filesystem paths (R22-P1-07, R23-P1-02).

[Source](../../../../../backend/engine/ai_blindtest.py#L762-L785)

## `_scrub_http_url`

```python
def _scrub_http_url(url: str) -> str
```

> Scrub embedded emails, userinfo, and local filesystem paths inside HTTP/HTTPS URL components while preserving public URLs (R22-P1-07, R23-P1-02).

[Source](../../../../../backend/engine/ai_blindtest.py#L788-L830)

## `_scrub_pct_tokens`

```python
def _scrub_pct_tokens(val: str) -> str
```

> Scrub percent-encoded emails (incl. Unicode mailboxes like %E5%BC%A0%E4%B8%89%40example.org) or encoded local paths outside URLs (R22-P1-07, R23-P1-02).

[Source](../../../../../backend/engine/ai_blindtest.py#L833-L849)

## `_scrub_pct_tokens._repl`

```python
def _repl(match: re.Match[str]) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L838-L847)

## `_looks_like_local_path`

```python
def _looks_like_local_path(val: str) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L852-L887)

## `_strip_pii_fits_header`

```python
def _strip_pii_fits_header(hdr: dict[str, Any] | None) -> dict[str, Any]
```

> Keep only allowlisted scientific/optical/exposure/WCS FITS cards and reject any value containing local paths or emails (R18-P1-03, R20-P1-04).

[Source](../../../../../backend/engine/ai_blindtest.py#L890-L906)

## `_basename_from_raw_path`

```python
def _basename_from_raw_path(raw_p: str) -> str: # Preserve unbalanced trailing punctuation (e.g. closing ')' or ',') from surrounding prose while keeping balanced parens in filenames
```

[Source](../../../../../backend/engine/ai_blindtest.py#L909-L921)

## `_safe_basename_cross_platform`

```python
def _safe_basename_cross_platform(val: str) -> str
```

> Strip file:// URIs, POSIX, Windows drive, and UNC path prefixes (including spaces/parens in directories) and emails regardless of host OS.

[Source](../../../../../backend/engine/ai_blindtest.py#L924-L941)

## `_scrub_embedded_paths`

```python
def _scrub_embedded_paths(val: str) -> str
```

> Replace embedded file://, POSIX, Windows, and UNC filesystem paths (incl. parens, angle brackets, arrows, spaces & URL queries) and emails with safe tokens.

[Source](../../../../../backend/engine/ai_blindtest.py#L944-L993) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L1473)

## `_scrub_embedded_paths._save_url_token`

```python
def _save_url_token(match: re.Match[str]) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L962-L965)

## `_scrub_embedded_paths._save_token`

```python
def _save_token(match: re.Match[str]) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L967-L969)

## `_sanitize_shareable_value`

```python
def _sanitize_shareable_value(val: Any, key_hint: str = "") -> Any
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1005-L1014)

## `_sanitize_shareable_meta`

```python
def _sanitize_shareable_meta(meta: dict[str, Any] | None) -> dict[str, Any]
```

> Recursively strip machine-specific absolute filesystem paths and emails from BOTH keys and values of shareable metadata & manifests (R24-P1-04).

[Source](../../../../../backend/engine/ai_blindtest.py#L1017-L1026)

## `_validate_rig_meta`

```python
def _validate_rig_meta(rig_meta: dict[str, Any] | None) -> dict[str, str]
```

> Validate rig_meta contains only string (or None) values and scrub paths/emails from BOTH keys and values before persisting or hashing (R7-P1-10, R24-P1-04).

[Source](../../../../../backend/engine/ai_blindtest.py#L1029-L1046)

## `_extract_celestial_wcs_versions`

```python
def _extract_celestial_wcs_versions(raw_wcs: dict[str, Any], image_shape: tuple[int, int]) -> dict[str, WCS]
```

> Extract all valid celestial WCS versions (primary ' ' plus any alternate 'A'..'Z') from a header WCS dict (R24-P1-05, R27-P0-01).

[Source](../../../../../backend/engine/ai_blindtest.py#L1052-L1083)

## `_wcs_grids_compatible`

```python
def _wcs_grids_compatible( hdr_a: dict[str, Any], hdr_b: dict[str, Any], *, image_shape: tuple[int, int] = (100, 100), rois: list[dict[str, Any]] | None = None, ) -> bool
```

> Compare full celestial WCS mappings (lookup-table payload parity, primary & alternate keys 'A'..'Z', dense 33x33 Chebyshev-Lobatto full-frame grid + exact per-pixel ROI verification) (R24-P1-05..R27-P0-03).

[Source](../../../../../backend/engine/ai_blindtest.py#L1086-L1175) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L652)

## `_wcs_grids_compatible._pair_matches`

```python
def _pair_matches(wcs_a: WCS, wcs_b: WCS) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1152-L1170)

## `_is_valid_vote_record`

```python
def _is_valid_vote_record(obj: Any) -> bool
```

> Strictly validate vote record schema (explicit boolean blind, valid winner enum, string tags) before aggregation.

[Source](../../../../../backend/engine/ai_blindtest.py#L1178-L1200)

## `_pid_is_alive`

```python
def _pid_is_alive(pid: int) -> bool
```

> Return True if a process with the given PID appears alive (OS-specific: OpenProcess on Windows, kill(0) on POSIX).

[Source](../../../../../backend/engine/ai_blindtest.py#L1203-L1235)

## `_atomic_publish_lockfile`

```python
def _atomic_publish_lockfile(target_path: Path, payload: bytes) -> int | None
```

> Atomically create target_path containing complete payload via tmp + hardlink (never leaves empty lockfile); returns st_ino or None.

[Source](../../../../../backend/engine/ai_blindtest.py#L1238-L1263)

## `_read_lock_owner_info`

```python
def _read_lock_owner_info(path: Path) -> tuple[int, str]
```

> Return (owner_pid, token_hash) from a fallback lockfile, or (-1, '') if unreadable.

[Source](../../../../../backend/engine/ai_blindtest.py#L1266-L1278) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L1081)

## `_read_lock_owner_pid`

```python
def _read_lock_owner_pid(path: Path) -> int
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1281-L1282)

## `_lock_matches`

```python
def _lock_matches(path: Path, expected_ino: int, expected_tok_hash: str) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1285-L1292)

## `_interprocess_file_lock`

```python
def _interprocess_file_lock(lock_path: Path, timeout_s: float = 15.0) -> Iterator[None]
```

> Cross-platform interprocess exclusive file lock (fcntl.flock on POSIX, msvcrt on Windows, token-verified link+reclaim fallback).

[Source](../../../../../backend/engine/ai_blindtest.py#L1296-L1398) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L765)

## `_spill_array_to_memmap`

```python
def _spill_array_to_memmap(arr: np.ndarray, swap_dir: Path, name: str) -> np.ndarray
```

> Spill a float32 array to a read-only memmap file inside swap_dir so resident heap stays bounded.

[Source](../../../../../backend/engine/ai_blindtest.py#L1401-L1409)

## `BlindTestSession.logical_nbytes`

```python
def logical_nbytes(self) -> int
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1448-L1462)

## `BlindTestSession.nbytes`

```python
def nbytes(self) -> int
```

> Resident heap byte footprint (0 for disk-backed memmap arrays).

[Source](../../../../../backend/engine/ai_blindtest.py#L1465-L1481)

## `BlindTestSession.close`

```python
def close(self) -> None
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1483-L1486)

## `BlindTestSession.left_data`

```python
def left_data(self) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1489-L1490)

## `BlindTestSession.right_data`

```python
def right_data(self) -> np.ndarray
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1493-L1494)

## `BlindTestSession.left_label`

```python
def left_label(self) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1497-L1498)

## `BlindTestSession.right_label`

```python
def right_label(self) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1501-L1502)

## `BlindTestSession.left_key`

```python
def left_key(self) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1505-L1506)

## `BlindTestSession.right_key`

```python
def right_key(self) -> str
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1509-L1510)

## `BlindTestSession.public_summary`

```python
def public_summary(self) -> dict[str, Any]
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1512-L1547) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L450)

## `BlindTestManager.__init__`

```python
def __init__( self, *, data_dir: Path | None = None, export_dir: Path | None = None, max_sessions: int = 6, max_total_bytes: int = 512 * 1024 * 1024, ) -> None
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1553-L1566)

## `BlindTestManager.data_dir`

```python
def data_dir(self) -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1569-L1570)

## `BlindTestManager.export_dir`

```python
def export_dir(self) -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1573-L1574)

## `BlindTestManager.votes_path`

```python
def votes_path(self) -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1577-L1578)

## `BlindTestManager.quarantine_path`

```python
def quarantine_path(self) -> Path
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1581-L1582)

## `BlindTestManager._evict_if_needed`

```python
def _evict_if_needed(self, incoming_bytes: int = 0) -> None
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1584-L1594)

## `BlindTestManager.close_all`

```python
def close_all(self) -> None
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1596-L1600)

## `BlindTestManager.create_session`

```python
def create_session( self, *, task: str, source_name: str, source_header: dict[str, Any], source_data: np.ndarray, candidate_a_label: str, candidate_a_data: np.ndarray, candidate_a_meta: dict[str, Any] | None, candidate_a_header: dict[str, Any] | None = None, candidate_b_label: str, candidate_b_data: np.ndarray, candidate_b_meta: dict[str, Any] | None, candidate_b_header: dict[str, Any] | None = None, blind: bool = True, rig_meta: dict[str, Any] | None = None, force_swapped: bool | None = None, take_ownership: bool = False, ) -> BlindTestSession
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1602-L1708) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L426)

## `BlindTestManager.get_session`

```python
def get_session(self, session_id: str) -> BlindTestSession
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1710-L1715)

## `BlindTestManager.delete_session`

```python
def delete_session(self, session_id: str) -> bool
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1717-L1723) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L570)

## `BlindTestManager._persist_vote_atomically`

```python
def _persist_vote_atomically(self, record: dict[str, Any]) -> str | None
```

> Crash-durable atomic JSONL persistence; returns optional durability warning if post-replace dir fsync fails.

[Source](../../../../../backend/engine/ai_blindtest.py#L1725-L1794)

## `BlindTestManager._record_vote_locked`

```python
def _record_vote_locked( self, session_id: str, *, winner: str, failure_tags: list[str] | None = None, rois: list[dict[str, Any]] | None = None, rig_meta: dict[str, Any] | None = None, notes: str = "", ) -> tuple[dict[str, Any], BlindTestSession]
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1796-L1870)

## `BlindTestManager.record_vote`

```python
def record_vote( self, session_id: str, *, winner: str, failure_tags: list[str] | None = None, rois: list[dict[str, Any]] | None = None, rig_meta: dict[str, Any] | None = None, notes: str = "", ) -> dict[str, Any]
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1872-L1891) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L445)

## `BlindTestManager.record_vote_atomic`

```python
def record_vote_atomic( self, session_id: str, *, winner: str, failure_tags: list[str] | None = None, rois: list[dict[str, Any]] | None = None, rig_meta: dict[str, Any] | None = None, notes: str = "", ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]
```

> Atomically persist vote and return (vote, session_public_summary, summary) under the manager lock.

[Source](../../../../../backend/engine/ai_blindtest.py#L1893-L1932) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L714)

## `BlindTestManager.summarize_votes`

```python
def summarize_votes(self) -> dict[str, Any]
```

> Aggregate blind-only win rates & independent-rig (strict rig_schema>=2, deduped session_id) counts.

[Source](../../../../../backend/engine/ai_blindtest.py#L1934-L2081) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L608)

## `BlindTestManager.summarize_votes._ensure_model`

```python
def _ensure_model(cid: str, display_label: str) -> dict[str, Any]
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1978-L1991)

## `BlindTestManager.summarize_votes._effective_rig_hash`

```python
def _effective_rig_hash(rec: dict[str, Any]) -> str: # Strictly require rig_schema >= RIG_SCHEMA_VERSION and valid rig_v2_<10 hex> before counting toward 3-rig gate
```

[Source](../../../../../backend/engine/ai_blindtest.py#L1993-L2006)

## `BlindTestManager.export_case_pack`

```python
def export_case_pack( self, session_id: str, *, user_consent: bool, rois: list[dict[str, Any]] | None = None, include_full_frames: bool = False, context_pad_px: int = 64, ) -> dict[str, Any]
```

> Export an explicit user-authorized failure-ROI case pack (.zip) for offline diagnosis/training.

[Source](../../../../../backend/engine/ai_blindtest.py#L2083-L2273) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L999)
