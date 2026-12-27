"""Workspace, multi-document history, parametric local masks, virtual snapshots, and mmap cache management."""

from __future__ import annotations

import atexit
from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from backend.engine.image_wcs import image_wcs, replace_image_wcs, transform_image_wcs
from backend.engine.io_handler import build_exif_card
from backend.engine.pyramid import pyramid_cache
from backend.engine.stf import compute_auto_stf

MAX_HISTORY = 20
MMAP_CACHE_DIR = Path(tempfile.mkdtemp(prefix="astrolab_mmap_"))
MMAP_THRESHOLD_BYTES = int(float(os.environ.get("ASTROLAB_MMAP_THRESHOLD_MB", "4")) * 1024 * 1024)
atexit.register(shutil.rmtree, MMAP_CACHE_DIR, ignore_errors=True)


def to_luminance(data: np.ndarray) -> np.ndarray:
    """Convert a mono (H, W), 2-channel (H, W, 2), or RGB (H, W, 3) float32 image to luminance (H, W) (R32-P1-02)."""
    if data.ndim == 2:
        return data.astype(np.float32, copy=False)
    c = int(data.shape[2])
    if c == 1:
        return data[..., 0].astype(np.float32, copy=False)
    if c == 2:
        return (0.5 * (data[..., 0] + data[..., 1])).astype(np.float32)
    return (0.2126 * data[..., 0] + 0.7152 * data[..., 1] + 0.0722 * data[..., 2]).astype(
        np.float32
    )


def _blend_exact_mask(base: np.ndarray, processed: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
    """Blend processed into base using mask_2d in [0,1] with exact bit-accurate preservation where mask == 0."""
    m_raw = mask_2d.astype(np.float32, copy=False)
    if not np.all(np.isfinite(m_raw)):
        raise ValueError("蒙版包含非有限像素 (NaN/Inf)，拒绝应用")
    m = np.clip(m_raw, 0.0, 1.0)
    if base.ndim == 3 and processed.ndim == 3:
        w = m[..., np.newaxis]
    elif base.ndim == 2 and processed.ndim == 2:
        w = m
    else:
        return np.clip(processed.astype(np.float32, copy=False), 0.0, 1.0)

    blended = base * (1.0 - w) + processed * w
    out = np.where(w <= 0.0, base, np.where(w >= 1.0, processed, blended))
    return np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)


def _safe_portable_model_name(val: str) -> str:
    """Strip POSIX, Windows drive, and UNC absolute path prefixes cross-platform (R7-P1-08)."""
    s = val.strip()
    if not s:
        return s
    is_file_uri = bool(re.match(r"^file:/+", s, re.IGNORECASE))
    is_win_abs = bool(re.match(r"^[A-Za-z]:[\\/]|^\\\\", s))
    is_posix_abs = s.startswith(("/", "~/", "~\\", "//"))
    if is_file_uri or is_win_abs or is_posix_abs or "\\" in s:
        raw_p = re.sub(r"^file:/+", "", s, flags=re.IGNORECASE) if is_file_uri else s
        parts = [p for p in re.split(r"[/\\]+", raw_p) if p]
        return parts[-1] if parts else s
    return s


def _mask_spec_has_semantic(spec: dict[str, Any] | None) -> bool:
    """Return True if spec is (or composes via intersect) a data-dependent sky/ground semantic mask."""
    if not isinstance(spec, dict) or not spec:
        return False
    k = str(spec.get("type") or spec.get("mode") or "linear_gradient").lower().strip()
    if k in ("sky_ground", "sky", "ground"):
        return True
    if k == "intersect":
        subs = spec.get("masks")
        return isinstance(subs, list) and any(_mask_spec_has_semantic(s) for s in subs)
    return False


def _has_celestial_wcs(hdr: Mapping[str, Any] | None, shape: tuple[int, ...] = (100, 100)) -> bool:
    """Return True only when hdr contains a parseable primary celestial WCS (not scale-only PIXSCALE/EQUINOX cards) (R11-P1-01)."""
    if not hdr:
        return False
    from backend.engine.astrometry import parse_wcs

    h = int(shape[0]) if len(shape) >= 2 and int(shape[0]) > 0 else 100
    w = int(shape[1]) if len(shape) >= 2 and int(shape[1]) > 0 else 100
    return parse_wcs(hdr, w, h) is not None


_ALT_WCS_BASE_PAT = (
    r"(?:WCSAXES|WCSNAME|CTYPE\d+|CUNIT\d+|CRPIX\d+|CRVAL\d+|CDELT\d+|CROTA\d+|"
    r"(?:CD|PC|PV|PS)\d+_\d+|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX)"
)


def _has_any_celestial_wcs(hdr: Mapping[str, Any] | None, shape: tuple[int, ...] = (100, 100)) -> bool:
    """Return True when hdr contains a primary celestial WCS, any valid alternate celestial WCS (e.g. CTYPE1A), or a celestial -TAB lookup WCS (R23-P0-04, R28-P0-01)."""
    if not hdr:
        return False
    if _has_celestial_wcs(hdr, shape):
        return True
    from backend.engine.astrometry import parse_wcs

    w_cards = image_wcs(hdr)
    if any(
        re.fullmatch(r"CTYPE[12][A-Z]?", k)
        and "-TAB" in str(v).upper()
        and any(str(v).upper().startswith(p) for p in ("RA--", "DEC-", "GLON", "GLAT", "ELON", "ELAT", "HLON", "HLAT"))
        for k, v in w_cards.items()
    ):
        return True
    suffixes = {k[-1] for k in w_cards if re.fullmatch(r"(?:CTYPE|CRVAL|CRPIX)[12][A-Z]", k)}
    if not suffixes:
        return False
    h = int(shape[0]) if len(shape) >= 2 and int(shape[0]) > 0 else 100
    w = int(shape[1]) if len(shape) >= 2 and int(shape[1]) > 0 else 100
    for suf in suffixes:
        pat = re.compile(_ALT_WCS_BASE_PAT + suf)
        sub = {k[:-1]: v for k, v in w_cards.items() if pat.fullmatch(k)}
        if parse_wcs(sub, w, h) is not None:
            return True
    return False


_AI_SIG_VOLATILE_KEYS = frozenset({
    "resolved_model_path",
    "pinned_replay",
    "model_sha256",
    "fallback_used",
    "engine",
    "snapshot_recovered",
    "effective_cond_vec",
})


def _normalize_sig_value(val: Any) -> Any:
    """Normalize JSON numbers (1.0 == 1, -0.0 == 0) recursively so JS JSON.stringify roundtrips preserve step signatures (R22-P0-01)."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        fv = float(val)
        if math.isfinite(fv):
            r = round(fv, 9)
            if abs(r) < 1e-12:
                return 0
            if float(r).is_integer():
                return int(round(r))
            return r
        return val
    if isinstance(val, (list, tuple)):
        return [_normalize_sig_value(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _normalize_sig_value(v) for k, v in val.items()}
    return val


def _normalize_sig_key(key: Any) -> Any:
    """Canonicalize an anchor key across Python/JavaScript JSON roundtrips (incl. embedded JSON param strings & ints/floats) (R22-P0-01)."""
    if not (isinstance(key, (list, tuple)) and len(key) == 2):
        return _normalize_sig_value(key)
    init_sh, raw_sigs = key
    if not isinstance(raw_sigs, (list, tuple)):
        return _normalize_sig_value(key)
    norm_sigs: list[Any] = []
    for sig in raw_sigs:
        if isinstance(sig, (list, tuple)) and len(sig) >= 5:
            s_list = [_normalize_sig_value(x) for x in sig]
            if isinstance(s_list[2], str) and s_list[2]:
                try:
                    parsed_p = json.loads(s_list[2])
                    s_list[2] = json.dumps(_normalize_sig_value(parsed_p), sort_keys=True, ensure_ascii=False, default=str)
                except Exception:
                    pass
            norm_sigs.append(s_list)
        else:
            norm_sigs.append(_normalize_sig_value(sig))
    return [_normalize_sig_value(init_sh), norm_sigs]


def _sanitize_calibration_header(hdr: Any) -> dict[str, Any] | None:
    """Strip non-WCS and path/email-bearing cards (e.g. FILENAME) from explicit SPCC/SPFC params['header'] (R22-P1-05)."""
    if not isinstance(hdr, Mapping):
        return None
    from backend.engine.ai_blindtest import _SAFE_WCS_KEY_RE, _looks_like_local_path

    clean: dict[str, Any] = {}
    for k, v in image_wcs(hdr).items():
        ku = str(k).strip().upper()
        if not _SAFE_WCS_KEY_RE.fullmatch(ku):
            continue
        if isinstance(v, str) and _looks_like_local_path(v):
            continue
        clean[k] = v
    return clean


def _mask_array_digest(arr: np.ndarray | None) -> str | None:
    """Compute a deterministic 64-bit digest of an applied float32 mask array for exact masked-step WCS anchoring (R22-P0-02, R24-P0-04)."""
    if arr is None:
        return None
    m = np.ascontiguousarray(arr, dtype="<f4")
    h = hashlib.blake2b(digest_size=8)
    h.update(f"{m.shape[0]}x{m.shape[1]}:".encode("ascii"))
    h.update(memoryview(m).cast("B"))
    return h.hexdigest()


def _image_content_fingerprint(arr: np.ndarray) -> str:
    """Compute a deterministic 64-bit content fingerprint of an image array so unsolved-origin recipe anchors never attach to flipped, rotated, or unrelated targets (R25-P0-02)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(f32)) or np.any(f32 == 0.0):
        f32 = np.ascontiguousarray(np.where(np.isfinite(f32), f32, np.float32(0.0)) + np.float32(0.0), dtype="<f4")
    h = hashlib.blake2b(digest_size=8)
    h.update((":".join(str(int(d)) for d in f32.shape) + ":").encode("ascii"))
    h.update(memoryview(f32).cast("B"))
    return h.hexdigest()


def _raw_pixel_transform(meta_or_pt: Any) -> list[list[float]] | None:
    """Extract exact full-precision float64 2x3 affine pixel_transform matrix without rounding so export WCS simulation matches live replay (R24-P0-03)."""
    raw = meta_or_pt.get("pixel_transform") if isinstance(meta_or_pt, Mapping) else meta_or_pt
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 3 or not np.all(np.isfinite(arr[:2, :3])):
            return None
        return [[float(v) for v in arr[r, :3]] for r in range(2)]
    except Exception:
        return None


def _canonical_pixel_transform(meta_or_pt: Any) -> list[list[float]] | None:
    """Extract canonical rounded 2x3 affine pixel_transform matrix for JS/Python JSON-invariant step signatures (R21-P0-04, R22-P0-01)."""
    raw = _raw_pixel_transform(meta_or_pt)
    if raw is None:
        return None
    return [[_normalize_sig_value(v) for v in row] for row in raw]


def _canonical_step_sig(
    enabled: bool,
    op: str,
    params: dict[str, Any] | None,
    in_shape: tuple[int, int],
    out_shape: tuple[int, int],
    *,
    pixel_transform: list[list[float]] | None = None,
    invalidate_wcs: bool = False,
    masked: bool = False,
    mask_digest: str | None = None,
) -> list[Any]:
    """Canonical JSON-serializable, path-free, JS-roundtrip-invariant signature of a single pipeline step (R18-P0-01..R24-P0-04)."""
    canon_p: dict[str, Any] = dict(params or {})
    if op == "ai_onnx":
        for vk in _AI_SIG_VOLATILE_KEYS:
            canon_p.pop(vk, None)
        if isinstance(canon_p.get("model_name"), str):
            canon_p["model_name"] = _safe_portable_model_name(canon_p["model_name"])
    if op in ("spcc", "spfc") and "header" in canon_p:
        canon_p["header"] = _sanitize_calibration_header(canon_p["header"])
    if op and enabled:
        try:
            from backend.registry import get_process

            spec = get_process(op)
            if spec.params:
                norm_p: dict[str, Any] = {}
                for pspec in spec.params:
                    raw_v = canon_p[pspec.name] if pspec.name in canon_p else pspec.default
                    try:
                        norm_p[pspec.name] = pspec.coerce(raw_v)
                    except Exception:
                        norm_p[pspec.name] = raw_v
                for k, v in canon_p.items():
                    if k not in norm_p:
                        norm_p[k] = v
                canon_p = norm_p
        except Exception:
            pass
    if op == "ai_onnx":
        for vk in _AI_SIG_VOLATILE_KEYS:
            canon_p.pop(vk, None)
        if isinstance(canon_p.get("model_name"), str):
            canon_p["model_name"] = _safe_portable_model_name(canon_p["model_name"])
    if op in ("spcc", "spfc") and "header" in canon_p:
        canon_p["header"] = _sanitize_calibration_header(canon_p["header"])
    pt = _canonical_pixel_transform(pixel_transform) if enabled else None
    inv = bool(invalidate_wcs) if enabled else False
    msk = bool(masked) if enabled else False
    md = str(mask_digest) if (msk and mask_digest) else None
    pt_sig = _normalize_sig_value({"pt": pt, "inv": inv, "m": msk, "md": md}) if (pt is not None or inv or msk) else None
    return [
        bool(enabled),
        str(op),
        json.dumps(_normalize_sig_value(canon_p), sort_keys=True, ensure_ascii=False, default=str) if enabled else "",
        [int(in_shape[0]), int(in_shape[1])],
        [int(out_shape[0]), int(out_shape[1])],
        pt_sig,
    ]


def _wcs_chain_anchor_key(history: list["HistoryEntry"], upto_index: int) -> list[Any]:
    """Full-chain pipeline signature from history[0] through history[upto_index] (R19-P0-01, R21-P0-04, R22-P0-02, R24-P0-04)."""
    sigs = [
        _canonical_step_sig(
            history[j].enabled,
            history[j].op,
            history[j].params,
            history[j - 1]._shape[:2],
            history[j]._shape[:2],
            pixel_transform=history[j].pixel_transform,
            invalidate_wcs=history[j].invalidate_wcs,
            masked=bool(history[j].mask_snapshot is not None or history[j].mask_spec is not None),
            mask_digest=history[j].mask_digest,
        )
        for j in range(1, upto_index + 1)
    ]
    return [[int(history[0]._shape[0]), int(history[0]._shape[1])], sigs]


class HistoryEntry:
    """Single immutable processing snapshot with transparent disk-backed mmap offloading."""

    def __init__(
        self,
        label: str,
        params: dict[str, Any],
        data: np.ndarray,
        op: str = "",
        enabled: bool = True,
        mask_snapshot: np.ndarray | None = None,
        mask_inverted: bool = False,
        mask_spec: dict[str, Any] | None = None,
        wcs: dict[str, Any] | None = None,
        calibration_wcs: dict[str, Any] | None = None,
        calibration_tracks_wcs: bool | None = None,
        anchored_wcs: dict[str, Any] | None = None,
        anchored_wcs_key: list[Any] | None = None,
        pixel_transform: list[list[float]] | None = None,
        invalidate_wcs: bool = False,
        mask_digest: str | None = None,
        anchored_calibration_wcs: dict[str, Any] | None = None,
        calibration_anchor_key: list[Any] | None = None,
        calibration_expected_input_wcs: dict[str, Any] | None = None,
    ) -> None:
        self.label = label
        self.params = params
        self.op = op
        self.enabled = enabled
        self.wcs = dict(wcs or {})
        self.calibration_wcs: dict[str, Any] | None = dict(calibration_wcs) if calibration_wcs is not None else None
        if calibration_tracks_wcs is None:
            self.calibration_tracks_wcs: bool = bool(self.calibration_wcs) and ("header" not in params)
        else:
            self.calibration_tracks_wcs = bool(calibration_tracks_wcs)
        self.anchored_wcs: dict[str, Any] | None = dict(anchored_wcs) if anchored_wcs is not None else None
        self.anchored_wcs_key: list[Any] | None = list(anchored_wcs_key) if anchored_wcs_key is not None else None
        self.pixel_transform: list[list[float]] | None = _raw_pixel_transform(pixel_transform)
        self.invalidate_wcs: bool = bool(invalidate_wcs)
        self.mask_digest: str | None = (
            str(mask_digest)
            if mask_digest
            else (_mask_array_digest(mask_snapshot) if mask_snapshot is not None else None)
        )
        self.anchored_calibration_wcs: dict[str, Any] | None = (
            dict(anchored_calibration_wcs) if anchored_calibration_wcs is not None else None
        )
        self.calibration_anchor_key: list[Any] | None = (
            list(calibration_anchor_key) if calibration_anchor_key is not None else None
        )
        self.calibration_expected_input_wcs: dict[str, Any] | None = (
            dict(calibration_expected_input_wcs) if calibration_expected_input_wcs is not None else None
        )
        self.mask_snapshot = mask_snapshot
        self.mask_inverted = mask_inverted
        self.mask_spec = dict(mask_spec) if mask_spec is not None else None
        self._data: np.ndarray | None = None
        self._mmap_path: Path | None = None
        self._shape: tuple[int, ...] = tuple(data.shape)
        self._dtype: np.dtype = np.dtype(np.float32)
        self.data = data

    @property
    def nbytes(self) -> int:
        if self._data is not None:
            return int(self._data.nbytes)
        if self._shape:
            n = 1
            for dim in self._shape:
                n *= int(dim)
            return n * int(self._dtype.itemsize)
        return 0

    @property
    def is_mmapped(self) -> bool:
        return self._mmap_path is not None and self._data is None

    @property
    def data(self) -> np.ndarray:
        if self._data is not None:
            return self._data
        if self._mmap_path is not None and self._mmap_path.exists():
            return np.memmap(self._mmap_path, dtype=self._dtype, mode="r", shape=self._shape)
        raise RuntimeError("历史快照 mmap 缓存文件不存在")

    @data.setter
    def data(self, value: np.ndarray) -> None:
        arr = np.ascontiguousarray(value.astype(np.float32, copy=False))
        if self._mmap_path is not None:
            self.cleanup()
        self._shape = tuple(arr.shape)
        self._dtype = arr.dtype
        self._data = arr

    def offload_to_disk(self, cache_dir: Path | None = None) -> bool:
        if self._data is None:
            return self._mmap_path is not None
        target_dir = cache_dir or MMAP_CACHE_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"hist_{uuid.uuid4().hex[:12]}.dat"
        try:
            mm = np.memmap(path, dtype=self._dtype, mode="w+", shape=self._shape)
            mm[:] = self._data
            mm.flush()
            del mm
        except OSError:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._mmap_path = path
        self._data = None
        return True

    def cleanup(self) -> None:
        if self._mmap_path is not None:
            try:
                self._mmap_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._mmap_path = None


@dataclass
class SnapshotBranch:
    """Non-destructive virtual copy / snapshot branch attached to a Document."""

    id: str
    name: str
    created_at: float
    entry: HistoryEntry
    stf_enabled: bool = True
    stf_linked: bool = True
    stf_params: dict[str, list[float]] = field(default_factory=dict)
    viewport_adjust: dict[str, float] = field(default_factory=dict)
    steps_meta: list[dict[str, Any]] = field(default_factory=list)

    @property
    def width(self) -> int:
        return int(self.entry._shape[1])

    @property
    def height(self) -> int:
        return int(self.entry._shape[0])

    @property
    def channels(self) -> int:
        return 1 if len(self.entry._shape) == 2 else int(self.entry._shape[2])

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "created_at": round(self.created_at, 3),
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "step_count": len(self.steps_meta),
            "stf_enabled": self.stf_enabled,
            "stf_linked": self.stf_linked,
            "stf_params": self.stf_params,
            "viewport_adjust": self.viewport_adjust,
        }

    def cleanup(self) -> None:
        self.entry.cleanup()


class StaleRevisionError(RuntimeError):
    """Raised when a staged mutation attempts to commit onto a document or attached mask that changed concurrently."""


class MaskMismatchError(ValueError):
    """Raised when an active attached raster mask no longer matches the target document's pixel grid."""


@contextmanager
def lock_documents(*docs: Document | None) -> Iterator[None]:
    """Acquire locks for one or more Documents in strict ascending doc.id order to eliminate ABBA deadlocks."""
    seen: dict[str, Document] = {}
    for d in docs:
        if d is not None:
            seen[d.id] = d
    ordered = [seen[k] for k in sorted(seen.keys())]
    acquired: list[Document] = []
    try:
        for d in ordered:
            d.lock.acquire()
            acquired.append(d)
        yield
    finally:
        for d in reversed(acquired):
            d.lock.release()


@dataclass
class Document:
    """Represents an open 32-bit floating-point astrophotography image."""

    id: str
    name: str
    data: np.ndarray
    header: dict[str, Any] = field(default_factory=dict)
    stf_enabled: bool = True
    stf_linked: bool = True
    stf_params: dict[str, list[float]] = field(default_factory=dict)
    stf_revision: int = 0
    mask_doc_id: str | None = None
    mask_spec: dict[str, Any] | None = None
    mask_enabled: bool = True
    mask_inverted: bool = False
    mask_show_overlay: bool = False
    history: list[HistoryEntry] = field(default_factory=list)
    history_index: int = 0
    history_truncated: bool = False
    truncated_had_wcs: bool = False
    initial_has_wcs: bool | None = None
    initial_wcs_snapshot: dict[str, Any] | None = None
    snapshots: list[SnapshotBranch] = field(default_factory=list)
    revision: int = 1
    mask_revision: int = 0
    source_path: str | None = None
    raw_source_cache_path: Path | None = None
    mmap_threshold_bytes: int | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _mask_spec_cache: tuple[str, tuple[int, int], np.ndarray] | None = field(default=None, repr=False)

    def _bump_revision(self) -> None:
        self.revision += 1
        self._mask_spec_cache = None
        pyramid_cache.invalidate_doc(self.id)

    def bump_mask_revision(self) -> None:
        self.mask_revision += 1
        self._mask_spec_cache = None

    def _sync_mmap_cache(self) -> None:
        threshold = (
            MMAP_THRESHOLD_BYTES
            if self.mmap_threshold_bytes is None
            else int(self.mmap_threshold_bytes)
        )
        for idx, entry in enumerate(self.history):
            if idx != self.history_index and entry.nbytes >= threshold:
                try:
                    entry.offload_to_disk(MMAP_CACHE_DIR)
                except OSError:
                    # Keep in RAM rather than half-committing a history mutation on ENOSPC
                    continue
        for snap in self.snapshots:
            if snap.entry.nbytes >= threshold:
                try:
                    snap.entry.offload_to_disk(MMAP_CACHE_DIR)
                except OSError:
                    continue

    def __post_init__(self) -> None:
        self.data = np.clip(self.data.astype(np.float32, copy=False), 0.0, 1.0)
        if not self.stf_params:
            self.stf_params = compute_auto_stf(self.data, linked=self.stf_linked)
        if not self.history:
            self.history = [
                HistoryEntry(label="原始图像", params={}, data=self.data.copy(), wcs=image_wcs(self.header))
            ]
            self.history_index = 0
        if self.initial_wcs_snapshot is None:
            self.initial_wcs_snapshot = dict(self.history[0].wcs)
        if self.initial_has_wcs is None:
            self.initial_has_wcs = _has_any_celestial_wcs(self.initial_wcs_snapshot, self.history[0]._shape)

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def channels(self) -> int:
        return 1 if self.data.ndim == 2 else int(self.data.shape[2])

    @property
    def has_active_mask(self) -> bool:
        return bool(self.mask_enabled and (self.mask_doc_id or self.mask_spec))

    def refresh_auto_stf(self) -> dict[str, list[float]]:
        """Recompute Auto-STF parameters from the current image data atomically under doc.lock."""
        with self.lock:
            self.stf_params = compute_auto_stf(self.data, linked=self.stf_linked)
            self.stf_revision += 1
            return self.stf_params

    def resolve_parametric_mask(self) -> np.ndarray | None:
        """Rasterize or retrieve cached 2D float32 mask for self.mask_spec."""
        if not self.mask_spec:
            return None
        from backend.engine.mask import rasterize_mask_spec

        spec_key = json.dumps(self.mask_spec, sort_keys=True, ensure_ascii=False)
        shape = (self.height, self.width)
        if self._mask_spec_cache is not None:
            c_key, c_shape, c_arr = self._mask_spec_cache
            if c_key == spec_key and c_shape == shape:
                return c_arr
        arr = rasterize_mask_spec(self.mask_spec, shape, data=self.data)
        self._mask_spec_cache = (spec_key, shape, arr)
        return arr

    def _compute_captured_wcs_and_anchors(
        self,
    ) -> tuple[
        dict[int, dict[str, Any]],
        dict[int, tuple[dict[str, Any] | None, list[Any] | None]],
        dict[int, tuple[dict[str, Any] | None, list[Any] | None, dict[str, Any] | None]],
    ]:
        """Compute pending WCS propagation across same-grid neighbors plus grid-change & calibration WCS anchors without mutating entries."""
        from backend.engine.pipeline import _wcs_dicts_equivalent

        wcs = image_wcs(self.header)
        current = self.history[self.history_index]
        if wcs == current.wcs:
            return {}, {}, {}
        updates: dict[int, dict[str, Any]] = {self.history_index: wcs.copy()}
        anchors: dict[int, tuple[dict[str, Any] | None, list[Any] | None]] = {}
        cal_anchors: dict[int, tuple[dict[str, Any] | None, list[Any] | None, dict[str, Any] | None]] = {}

        def changes_grid(index: int) -> bool:
            previous, entry = self.history[index - 1:index + 1]
            return (
                entry._shape[:2] != previous._shape[:2]
                or (entry.enabled and entry.op in {"geometry", "auto_crop"})
                or "snapshot_id" in entry.params
            )

        anchor_idx: int | None = None
        for index in range(self.history_index, 0, -1):
            if changes_grid(index):
                anchor_idx = index
                break
            updates[index - 1] = wcs.copy()
        if anchor_idx is not None:
            # Record explicit anchor for BOTH celestial edits and explicit WCS deletions ({}) on this exact grid step so identical crop edits keep user-cleared WCS & pinned SPCC/SPFC calibration (R24-P0-02)
            anchors[anchor_idx] = (wcs.copy(), _wcs_chain_anchor_key(self.history, anchor_idx))
        for index in range(self.history_index + 1, len(self.history)):
            if changes_grid(index):
                break
            updates[index] = wcs.copy()

        # Clear any superseded same-grid anchored_wcs (R23-P0-01) AND any downstream anchors created under the old upstream WCS (e.g. jumping to history 0 and injecting a new origin WCS) (R24-P0-01)
        for u_idx in updates:
            if u_idx > 0 and u_idx != anchor_idx and self.history[u_idx].anchored_wcs is not None:
                anchors[u_idx] = (None, None)
        max_updated_idx = max(updates.keys())
        for k in range(max_updated_idx + 1, len(self.history)):
            if self.history[k].anchored_wcs is not None:
                anchors[k] = (None, None)
            if self.history[k].anchored_calibration_wcs is not None or self.history[k].calibration_anchor_key is not None:
                cal_anchors[k] = (None, None, None)

        for u_idx, u_wcs in updates.items():
            if u_idx <= 0:
                continue
            ent = self.history[u_idx]
            if (
                ent.op in ("spcc", "spfc")
                and ent.calibration_wcs is not None
                and ent.calibration_tracks_wcs
                and "header" not in ent.params
                and _has_celestial_wcs(ent.calibration_wcs, ent._shape)
            ):
                if _wcs_dicts_equivalent(ent.calibration_wcs, u_wcs):
                    cal_anchors[u_idx] = (None, None, None)
                else:
                    cal_anchors[u_idx] = (
                        dict(ent.calibration_wcs),
                        _wcs_chain_anchor_key(self.history, u_idx - 1),
                        u_wcs.copy(),
                    )
        return updates, anchors, cal_anchors

    def _compute_captured_wcs_updates(self) -> dict[int, dict[str, Any]]:
        updates, _, _ = self._compute_captured_wcs_and_anchors()
        return updates

    def capture_current_wcs(self) -> None:
        updates, anchors, cal_anchors = self._compute_captured_wcs_and_anchors()
        for idx, wcs_val in updates.items():
            self.history[idx].wcs = wcs_val
        for idx, (awcs, akey) in anchors.items():
            self.history[idx].anchored_wcs = awcs
            self.history[idx].anchored_wcs_key = akey
        for idx, (cwcs, ckey, cexp) in cal_anchors.items():
            self.history[idx].anchored_calibration_wcs = cwcs
            self.history[idx].calibration_anchor_key = ckey
            self.history[idx].calibration_expected_input_wcs = cexp

    def _activate_history(self, index: int, *, refresh_stf: bool = True) -> None:
        with self.lock:
            entry = self.history[index]
            self.history_index = index
            self.data = entry.data.copy()
            self.header = replace_image_wcs(self.header, entry.wcs)
            if refresh_stf and self.stf_enabled:
                self.refresh_auto_stf()
            self._bump_revision()
            self._sync_mmap_cache()

    def push_history(
        self,
        label: str,
        params: dict[str, Any],
        new_data: np.ndarray,
        op: str = "",
        mask_snapshot: np.ndarray | None = None,
        mask_inverted: bool = False,
        mask_spec: dict[str, Any] | None = None,
        mask_digest: str | None = None,
        meta: dict[str, Any] | None = None,
        wcs: dict[str, Any] | None = None,
        calibration_wcs: dict[str, Any] | None = None,
        calibration_tracks_wcs: bool | None = None,
        anchored_calibration_wcs: dict[str, Any] | None = None,
        calibration_anchor_key: list[Any] | None = None,
        calibration_expected_input_wcs: dict[str, Any] | None = None,
    ) -> None:
        """Commit new image state atomically under doc.lock and maintain bounded undo/redo history."""
        with self.lock:
            clipped = np.clip(new_data.astype(np.float32, copy=False), 0.0, 1.0)
            self.capture_current_wcs()
            if calibration_wcs is not None:
                entry_cal_wcs: dict[str, Any] | None = dict(calibration_wcs)
                entry_tracks_wcs = (
                    bool(calibration_tracks_wcs)
                    if calibration_tracks_wcs is not None
                    else (bool(entry_cal_wcs) and "header" not in params)
                )
            elif op in ("spcc", "spfc"):
                if "header" in params:
                    src_hdr = params["header"] if isinstance(params["header"], Mapping) else {}
                    cur_iwcs = dict(image_wcs(src_hdr))
                    entry_cal_wcs = cur_iwcs if _has_celestial_wcs(cur_iwcs, self.data.shape) else {}
                    entry_tracks_wcs = False
                else:
                    src_hdr = self.header
                    cur_iwcs = dict(image_wcs(src_hdr))
                    entry_cal_wcs = cur_iwcs if _has_celestial_wcs(cur_iwcs, self.data.shape) else {}
                    entry_tracks_wcs = bool(entry_cal_wcs)
            else:
                entry_cal_wcs = None
                entry_tracks_wcs = False
            if wcs is None:
                wcs = transform_image_wcs(
                    image_wcs(self.header), self.data.shape, new_data.shape, meta,
                    masked=mask_snapshot is not None or mask_spec is not None,
                )
            if self.history_index < len(self.history) - 1:
                for stale in self.history[self.history_index + 1 :]:
                    stale.cleanup()
                self.history = self.history[: self.history_index + 1]
            self.history.append(
                HistoryEntry(
                    label=label,
                    params=dict(params),
                    data=clipped.copy(),
                    op=op,
                    mask_snapshot=mask_snapshot.copy() if mask_snapshot is not None else None,
                    mask_inverted=bool(mask_inverted),
                    mask_spec=dict(mask_spec) if mask_spec is not None else None,
                    wcs=wcs,
                    calibration_wcs=entry_cal_wcs,
                    calibration_tracks_wcs=entry_tracks_wcs,
                    pixel_transform=_raw_pixel_transform(meta),
                    invalidate_wcs=bool((meta or {}).get("invalidate_wcs", False)),
                    mask_digest=mask_digest,
                    anchored_calibration_wcs=anchored_calibration_wcs,
                    calibration_anchor_key=calibration_anchor_key,
                    calibration_expected_input_wcs=calibration_expected_input_wcs,
                )
            )
            if len(self.history) > MAX_HISTORY:
                overflow = len(self.history) - MAX_HISTORY
                old_history = self.history
                old_init_shape = [int(old_history[0]._shape[0]), int(old_history[0]._shape[1])]
                dropped_sigs = [
                    _canonical_step_sig(
                        old_history[k].enabled,
                        old_history[k].op,
                        old_history[k].params,
                        old_history[k - 1]._shape[:2],
                        old_history[k]._shape[:2],
                        pixel_transform=old_history[k].pixel_transform,
                        invalidate_wcs=old_history[k].invalidate_wcs,
                        masked=bool(old_history[k].mask_snapshot is not None or old_history[k].mask_spec is not None),
                        mask_digest=old_history[k].mask_digest,
                    )
                    for k in range(1, overflow + 1)
                ]
                for old in old_history[:overflow]:
                    if not self.truncated_had_wcs and _has_any_celestial_wcs(old.wcs, old._shape):
                        self.truncated_had_wcs = True
                    old.cleanup()
                self.history = old_history[overflow:]
                self.history_truncated = True
                new_init_shape = [int(self.history[0]._shape[0]), int(self.history[0]._shape[1])]

                def _rebase_key(old_key: list[Any] | None, expected_len: int) -> list[Any] | None:
                    norm = _normalize_sig_key(old_key)
                    if not (isinstance(norm, list) and len(norm) == 2):
                        return None
                    k_init, k_sigs = norm
                    if k_init != old_init_shape or not isinstance(k_sigs, list):
                        return None
                    if len(k_sigs) != overflow + expected_len or k_sigs[:overflow] != dropped_sigs:
                        return None
                    return [new_init_shape, list(k_sigs[overflow:])]

                # Strip ONLY the dropped prefix from surviving anchor keys so valid anchors keep working (R20-P0-04) while dormant shifted anchors NEVER resurrect (R21-P0-02)
                for j, ent in enumerate(self.history):
                    if j == 0:
                        ent.anchored_wcs = None
                        ent.anchored_wcs_key = None
                        ent.anchored_calibration_wcs = None
                        ent.calibration_anchor_key = None
                        ent.calibration_expected_input_wcs = None
                    else:
                        if ent.anchored_wcs is not None:
                            rebased = _rebase_key(ent.anchored_wcs_key, j)
                            if rebased is not None:
                                ent.anchored_wcs_key = rebased
                            else:
                                ent.anchored_wcs = None
                                ent.anchored_wcs_key = None
                        if ent.calibration_anchor_key is not None:
                            rebased_cal = _rebase_key(ent.calibration_anchor_key, j - 1)
                            if rebased_cal is not None:
                                ent.calibration_anchor_key = rebased_cal
                            else:
                                ent.anchored_calibration_wcs = None
                                ent.calibration_anchor_key = None
                                ent.calibration_expected_input_wcs = None
            self.history_index = len(self.history) - 1
            self.data = clipped
            self.header = replace_image_wcs(self.header, wcs)
            self._bump_revision()
            self._sync_mmap_cache()

    def export_recipe(self) -> dict[str, Any]:
        """Export current active enabled history chain as a shareable, lossless CLI/UI recipe JSON (preserving raster masks, stripping local paths)."""
        import base64
        import zlib

        with self.lock:
            self.capture_current_wcs()
            if self.history_truncated or (self.history and self.history[0].op):
                raise ValueError(
                    "当前文档历史栈已发生截断（超过上限丢弃原始起点），无法导出完整便携配方；请改用 .astrolab 工程保存"
                )
            steps = []
            # Simulate exact replay_wcs from initial_wcs_snapshot so origin classification, overrides, and fallbacks stay 100% consistent across all replay targets (R14-P1-01..R26-P0-01)
            from backend.engine.pipeline import _wcs_dicts_equivalent, _wcs_lookup_digest

            origin_has_wcs = bool(self.initial_has_wcs)
            origin_wcs_snapshot = (
                dict(self.initial_wcs_snapshot)
                if (origin_has_wcs and self.initial_wcs_snapshot is not None)
                else (dict(self.history[0].wcs) if (origin_has_wcs and self.history) else None)
            )
            origin_lookup_source = origin_wcs_snapshot if origin_wcs_snapshot is not None else (self.initial_wcs_snapshot or (self.history[0].wcs if self.history else None))
            origin_lookup_digest = _wcs_lookup_digest(origin_lookup_source) if origin_lookup_source is not None else None
            origin_wcs_corrected = (
                origin_has_wcs
                and bool(self.history)
                and origin_wcs_snapshot is not None
                and not _wcs_dicts_equivalent(self.history[0].wcs, origin_wcs_snapshot)
            )
            any_step_anchor = False
            enabled_chain_sigs: list[list[Any]] = []
            init_shape = [int(self.history[0]._shape[0]), int(self.history[0]._shape[1])] if self.history else [0, 0]
            _origin_fp_cache: str | None = None

            def _get_origin_fp() -> str | None:
                nonlocal _origin_fp_cache
                if _origin_fp_cache is None and self.history:
                    _origin_fp_cache = _image_content_fingerprint(self.history[0].data)
                return _origin_fp_cache

            replay_wcs: dict[str, Any] = dict(origin_wcs_snapshot) if origin_wcs_snapshot is not None else {}
            prev_shape = self.history[0]._shape[:2] if self.history else (0, 0)
            for idx_h in range(1, self.history_index + 1):
                h = self.history[idx_h]
                if not h.enabled:
                    continue
                if not h.op:
                    raise ValueError(
                        f"历史步骤「{h.label}」包含不可重放的物化快照/手工像素结果，无法无损导出为便携配方；请改用 .astrolab 工程保存"
                    )
                clean_params = dict(h.params)
                clean_label = str(h.label)
                # Build sanitized/portable params FIRST so exported anchor keys match replay params and NEVER contain local paths or explicit FILENAME cards (R21-P0-06, R21-P1-03, R22-P1-05)
                if h.op in ("spcc", "spfc"):
                    if "header" in clean_params:
                        clean_params["header"] = _sanitize_calibration_header(clean_params["header"])
                    if h.calibration_wcs is not None and not _has_celestial_wcs(h.calibration_wcs, h._shape):
                        clean_params["header"] = None
                if h.op == "ai_onnx":
                    clean_params.pop("resolved_model_path", None)
                    m_val = clean_params.get("model_name")
                    if isinstance(m_val, str):
                        clean_params["model_name"] = _safe_portable_model_name(m_val)
                    if "/" in clean_label or "\\" in clean_label or "~" in clean_label or re.search(r"[A-Za-z]:", clean_label):
                        clean_label = f"AI 推理 ({clean_params.get('model_name') or 'builtin'}:{clean_params.get('task') or 'custom'})"

                step_masked = bool(h.mask_snapshot is not None or h.mask_spec is not None)
                chain_before_sigs = list(enabled_chain_sigs)
                cur_step_sig = _canonical_step_sig(
                    True,
                    h.op,
                    clean_params,
                    prev_shape,
                    h._shape[:2],
                    pixel_transform=h.pixel_transform,
                    invalidate_wcs=h.invalidate_wcs,
                    masked=step_masked,
                    mask_digest=h.mask_digest,
                )
                enabled_chain_sigs.append(cur_step_sig)
                wcs_anchor_field: dict[str, Any] | None = None
                fallback_wcs_field: dict[str, Any] | None = None
                cal_override_field: dict[str, Any] | None = None

                # Resolve calibration override or fallback against simulated replay_wcs BEFORE step execution, stripping path/email-bearing WCS cards (e.g. WCSNAME) (R20-P1-01..R23-P1-01)
                clean_origin_wcs = (
                    _sanitize_calibration_header(origin_wcs_snapshot)
                    if origin_wcs_snapshot is not None
                    else None
                )
                if h.op in ("spcc", "spfc") and h.calibration_wcs is not None and _has_celestial_wcs(h.calibration_wcs, h._shape) and "header" not in clean_params:
                    clean_cal_wcs = _sanitize_calibration_header(h.calibration_wcs) or {}
                    clean_replay_wcs = _sanitize_calibration_header(replay_wcs) or {}
                    replay_lookup_digest = _wcs_lookup_digest(replay_wcs)
                    if origin_has_wcs and clean_origin_wcs is not None:
                        # A solved-origin document NEVER emits an unsolved-target fallback_wcs (even after SIP flip + WCS deletion) and binds expected_origin_fp so exposure-specific corrections never overwrite independent exposures (R23-P0-05, R32-P0-02)
                        if not _wcs_dicts_equivalent(h.calibration_wcs, replay_wcs):
                            cal_override_field = {
                                "wcs": clean_cal_wcs,
                                "expected_input_wcs": clean_replay_wcs,
                                "expected_origin_wcs": clean_origin_wcs,
                                "expected_origin_fp": _get_origin_fp(),
                                "key": _normalize_sig_key([init_shape, chain_before_sigs]),
                            }
                            if origin_lookup_digest is not None:
                                cal_override_field["expected_origin_lookup_digest"] = origin_lookup_digest
                            if replay_lookup_digest is not None:
                                cal_override_field["expected_input_lookup_digest"] = replay_lookup_digest
                    elif _has_celestial_wcs(replay_wcs, prev_shape):
                        if not _wcs_dicts_equivalent(h.calibration_wcs, replay_wcs):
                            cal_override_field = {
                                "wcs": clean_cal_wcs,
                                "expected_input_wcs": clean_replay_wcs,
                                "expected_origin_wcs": None,
                                "expected_origin_fp": _get_origin_fp(),
                                "key": _normalize_sig_key([init_shape, chain_before_sigs]),
                            }
                            if origin_lookup_digest is not None:
                                cal_override_field["expected_origin_lookup_digest"] = origin_lookup_digest
                            if replay_lookup_digest is not None:
                                cal_override_field["expected_input_lookup_digest"] = replay_lookup_digest
                    else:
                        fallback_wcs_field = {
                            "wcs": clean_cal_wcs,
                            "expected_origin_fp": _get_origin_fp(),
                            "key": _normalize_sig_key([init_shape, chain_before_sigs]),
                        }
                        if origin_lookup_digest is not None:
                            fallback_wcs_field["expected_origin_lookup_digest"] = origin_lookup_digest

                sim_meta = (
                    {"pixel_transform": h.pixel_transform, "invalidate_wcs": h.invalidate_wcs}
                    if (h.pixel_transform is not None or h.invalidate_wcs)
                    else None
                )
                sim_next_wcs = transform_image_wcs(replay_wcs, prev_shape, h._shape, sim_meta, masked=step_masked)

                # Emit wcs_anchor ONLY if the anchor is CURRENTLY ACTIVE on the live history chain — including full OR partial user WCS deletions (e.g. deleting celestial cards while keeping PIXSCALE/EQUINOX) whenever replay would otherwise carry celestial WCS (R21-P0-01..R28-P0-03)
                anchor_is_active = (
                    h.anchored_wcs is not None
                    and h.anchored_wcs_key is not None
                    and (
                        _has_celestial_wcs(h.anchored_wcs, h._shape)
                        or _has_any_celestial_wcs(sim_next_wcs, h._shape)
                        or (not h.anchored_wcs and bool(sim_next_wcs))
                    )
                    and _normalize_sig_key(h.anchored_wcs_key) == _normalize_sig_key(_wcs_chain_anchor_key(self.history, idx_h))
                    and _wcs_dicts_equivalent(h.wcs, h.anchored_wcs)
                )
                if anchor_is_active and h.anchored_wcs is not None:
                    from backend.engine.image_wcs import _LOOKUP, _is_active_lookup_card

                    any_step_anchor = True
                    clean_anchor_wcs = _sanitize_calibration_header(h.anchored_wcs) or {}
                    anch_has_aux = "_WCS_AUX_HDU_HASH" in h.anchored_wcs
                    sim_has_aux = "_WCS_AUX_HDU_HASH" in sim_next_wcs
                    anch_phys_lk = {k for k, v in h.anchored_wcs.items() if _is_active_lookup_card(k, v, has_aux_hdu=anch_has_aux)}
                    sim_phys_lk = {k for k, v in sim_next_wcs.items() if _is_active_lookup_card(k, v, has_aux_hdu=sim_has_aux)}
                    preserve_lk = bool(anch_phys_lk) and bool(sim_phys_lk)
                    drop_lk_keys = sorted(sim_phys_lk - anch_phys_lk) if preserve_lk else []
                    wcs_anchor_field = {
                        "wcs": clean_anchor_wcs,
                        "key": _normalize_sig_key([init_shape, list(enabled_chain_sigs)]),
                        "override": bool(origin_has_wcs),
                        "expected_origin_wcs": clean_origin_wcs if origin_has_wcs else None,
                        "expected_origin_fp": _get_origin_fp(),
                    }
                    if preserve_lk:
                        wcs_anchor_field["preserve_lookup_cards"] = True
                        if drop_lk_keys:
                            wcs_anchor_field["drop_lookup_keys"] = drop_lk_keys
                    if origin_lookup_digest is not None:
                        wcs_anchor_field["expected_origin_lookup_digest"] = origin_lookup_digest
                    replay_wcs = (
                        {**clean_anchor_wcs, **{k: v for k, v in h.anchored_wcs.items() if _LOOKUP.fullmatch(k)}}
                        if preserve_lk
                        else dict(clean_anchor_wcs)
                    )
                elif (
                    origin_wcs_corrected
                    and not any_step_anchor
                    and clean_origin_wcs is not None
                    and _has_celestial_wcs(h.wcs, h._shape)
                    and not _wcs_dicts_equivalent(h.wcs, sim_next_wcs)
                ):
                    # Preserve an origin-level WCS correction on an originally-solved document without dropping active distortion lookups (even when non-essential lookup cards like CPERR1 were edited/deleted) (R22-P0-04..R31-P0-02)
                    from backend.engine.image_wcs import _LOOKUP, _is_active_lookup_card

                    any_step_anchor = True
                    clean_h_wcs = _sanitize_calibration_header(h.wcs) or {}
                    h_has_aux = "_WCS_AUX_HDU_HASH" in h.wcs
                    sim_has_aux_h = "_WCS_AUX_HDU_HASH" in sim_next_wcs
                    h_phys_lk = {k for k, v in h.wcs.items() if _is_active_lookup_card(k, v, has_aux_hdu=h_has_aux)}
                    sim_phys_lk = {k for k, v in sim_next_wcs.items() if _is_active_lookup_card(k, v, has_aux_hdu=sim_has_aux_h)}
                    preserve_lk_h = bool(h_phys_lk) and bool(sim_phys_lk)
                    drop_lk_keys_h = sorted(sim_phys_lk - h_phys_lk) if preserve_lk_h else []
                    wcs_anchor_field = {
                        "wcs": clean_h_wcs,
                        "key": _normalize_sig_key([init_shape, list(enabled_chain_sigs)]),
                        "override": True,
                        "expected_origin_wcs": clean_origin_wcs,
                        "expected_origin_fp": _get_origin_fp(),
                    }
                    if preserve_lk_h:
                        wcs_anchor_field["preserve_lookup_cards"] = True
                        if drop_lk_keys_h:
                            wcs_anchor_field["drop_lookup_keys"] = drop_lk_keys_h
                    if origin_lookup_digest is not None:
                        wcs_anchor_field["expected_origin_lookup_digest"] = origin_lookup_digest
                    replay_wcs = (
                        {**clean_h_wcs, **{k: v for k, v in h.wcs.items() if _LOOKUP.fullmatch(k)}}
                        if preserve_lk_h
                        else dict(clean_h_wcs)
                    )
                else:
                    replay_wcs = sim_next_wcs

                item: dict[str, Any] = {"op": h.op, "label": clean_label, "params": clean_params}
                if wcs_anchor_field is not None:
                    item["wcs_anchor"] = wcs_anchor_field
                if fallback_wcs_field is not None:
                    item["fallback_wcs"] = fallback_wcs_field
                if cal_override_field is not None:
                    item["calibration_override_wcs"] = cal_override_field
                prev_shape = h._shape[:2]
                if h.mask_snapshot is not None and (
                    h.mask_spec is None
                    or _mask_spec_has_semantic(h.mask_spec)
                ):
                    # Lossless inline raster mask encoding (mask_snapshot already incorporates inversion) (P1-05)
                    m_f32 = np.ascontiguousarray(h.mask_snapshot, dtype="<f4")
                    compressed = zlib.compress(m_f32.tobytes(), level=6)
                    if len(compressed) > 16 * 1024 * 1024:
                        raise ValueError("历史步骤包含超大栅格蒙版（超过 16 MB 压缩上限），无法导出为便携配方 JSON；请改用 .astrolab 工程保存")
                    item["mask_spec"] = {
                        "type": "raster_inline",
                        "shape": [int(m_f32.shape[0]), int(m_f32.shape[1])],
                        "zlib_b64": base64.b64encode(compressed).decode("ascii"),
                    }
                    item["mask_inverted"] = False
                elif h.mask_spec:
                    item["mask_spec"] = dict(h.mask_spec)
                    item["mask_inverted"] = bool(h.mask_inverted)
                steps.append(item)
            return {
                "version": "9.0",
                "name": f"{self.name.rsplit('.', 1)[0]}_recipe",
                "steps": steps,
            }

    def _stage_replay(
        self,
        start_data: np.ndarray,
        start_wcs: dict[str, Any],
        entries: list[tuple[HistoryEntry, bool, dict[str, Any]]],
        *,
        rebuild_wcs: bool = True,
        snapshot_recovery_indices: set[int] | None = None,
        start_history_idx: int = 1,
        active_limit: int | None = None,
        recanonicalize_indices: set[int] | None = None,
        pending_anchors: dict[int, tuple[dict[str, Any] | None, list[Any] | None]] | None = None,
        pending_cal_anchors: dict[int, tuple[dict[str, Any] | None, list[Any] | None, dict[str, Any] | None]] | None = None,
    ) -> list[tuple[np.ndarray, dict[str, Any], bool, dict[str, Any] | None, dict[str, Any] | None, np.ndarray | None, bool | None, list[list[float]] | None, bool, bool, str | None]]:
        """Execute replay into staged outputs without mutating existing HistoryEntry objects or copying downstream RAM."""
        from backend.engine.ai_onnx import build_ai_replay_params
        from backend.engine.mask import rasterize_mask_spec
        from backend.engine.pipeline import _wcs_dicts_equivalent
        from backend.registry import run_registered_process

        cur = start_data.copy()
        wcs = dict(start_wcs)
        base_non_wcs_hdr = {k: v for k, v in self.header.items() if k not in image_wcs(self.header)}
        staged: list[tuple[np.ndarray, dict[str, Any], bool, dict[str, Any] | None, dict[str, Any] | None, np.ndarray | None, bool | None, list[list[float]] | None, bool, bool, str | None]] = []
        rec_set = snapshot_recovery_indices or set()
        canon_set = recanonicalize_indices or set()
        init_shape = [int(self.history[0]._shape[0]), int(self.history[0]._shape[1])] if self.history else [int(start_data.shape[0]), int(start_data.shape[1])]
        chain_sigs: list[list[Any]] = [
            _canonical_step_sig(
                self.history[j].enabled,
                self.history[j].op,
                self.history[j].params,
                self.history[j - 1]._shape[:2],
                self.history[j]._shape[:2],
                pixel_transform=self.history[j].pixel_transform,
                invalidate_wcs=self.history[j].invalidate_wcs,
                masked=bool(self.history[j].mask_snapshot is not None or self.history[j].mask_spec is not None),
                mask_digest=self.history[j].mask_digest,
            )
            for j in range(1, min(start_history_idx, len(self.history)))
        ]

        for offset, (entry, is_enabled, step_params) in enumerate(entries):
            hist_idx = start_history_idx + offset
            has_snapshot = hist_idx in rec_set
            # Undone AI steps beyond active_limit retain their saved snapshot during project load
            if active_limit is not None and hist_idx > active_limit and entry.op == "ai_onnx" and has_snapshot:
                snap_arr = entry.data.copy()
                chain_sigs.append(
                    _canonical_step_sig(
                        is_enabled,
                        entry.op,
                        step_params,
                        cur.shape[:2],
                        snap_arr.shape[:2],
                        pixel_transform=entry.pixel_transform,
                        invalidate_wcs=entry.invalidate_wcs,
                        masked=bool(entry.mask_snapshot is not None or entry.mask_spec is not None),
                        mask_digest=entry.mask_digest,
                    )
                )
                cur = snap_arr
                wcs = dict(entry.wcs)
                staged.append((snap_arr, dict(wcs), False, None, None, None, None, entry.pixel_transform, entry.invalidate_wcs, False, entry.mask_digest))
                continue

            if is_enabled and entry.op:
                eff_step_params = step_params
                used_cal_wcs: dict[str, Any] | None = None
                used_tracks_wcs: bool | None = None
                clear_cal_anchor = False
                # Pass pinned calibration WCS on load (rebuild_wcs=False), explicit params.header, or blind calibration; on upstream re-grid (rebuild_wcs=True) restore separate anchored_calibration_wcs when chain + input WCS match so toggle off/on never loses saved calibration (R7-P0-01..R22-P1-03)
                if entry.op in ("spcc", "spfc"):
                    header_edited = hist_idx in canon_set and (
                        ("header" in step_params) != ("header" in entry.params)
                        or step_params.get("header") != entry.params.get("header")
                    )
                    if header_edited:
                        clear_cal_anchor = True
                        if "header" in step_params:
                            eh = step_params["header"] if isinstance(step_params["header"], Mapping) else {}
                            iw = dict(image_wcs(eh))
                            cal_wcs = iw if _has_celestial_wcs(iw, cur.shape) else {}
                            used_tracks_wcs = False
                        else:
                            cal_wcs = dict(wcs) if _has_celestial_wcs(wcs, cur.shape) else {}
                            used_tracks_wcs = bool(cal_wcs)
                        used_cal_wcs = dict(cal_wcs)
                        eff_step_params = {**step_params, "header": {**base_non_wcs_hdr, **cal_wcs}}
                    elif entry.calibration_wcs is not None:
                        if (
                            rebuild_wcs
                            and "header" not in step_params
                            and entry.calibration_tracks_wcs
                        ):
                            if pending_cal_anchors is not None and hist_idx in pending_cal_anchors:
                                eff_cal_wcs, eff_cal_key, eff_cal_exp = pending_cal_anchors[hist_idx]
                            else:
                                eff_cal_wcs = entry.anchored_calibration_wcs
                                eff_cal_key = entry.calibration_anchor_key
                                eff_cal_exp = entry.calibration_expected_input_wcs
                            if (
                                eff_cal_wcs is not None
                                and eff_cal_key is not None
                                and _normalize_sig_key(eff_cal_key) == _normalize_sig_key([init_shape, list(chain_sigs)])
                                and _wcs_dicts_equivalent(eff_cal_exp, wcs)
                            ):
                                cal_wcs = dict(eff_cal_wcs)
                            else:
                                cal_wcs = dict(wcs) if _has_celestial_wcs(wcs, cur.shape) else {}
                        else:
                            cal_wcs = dict(entry.calibration_wcs)
                        used_cal_wcs = dict(cal_wcs)
                        eff_step_params = {**step_params, "header": {**base_non_wcs_hdr, **cal_wcs}}
                    elif "header" not in step_params:
                        cal_wcs = dict(wcs)
                        used_cal_wcs = dict(cal_wcs)
                        eff_step_params = {**step_params, "header": {**base_non_wcs_hdr, **cal_wcs}}
                try:
                    out, meta = run_registered_process(entry.op, cur, eff_step_params)
                except (FileNotFoundError, ValueError, RuntimeError):
                    if entry.op == "ai_onnx" and has_snapshot:
                        snap_arr = entry.data.copy()
                        chain_sigs.append(
                            _canonical_step_sig(
                                is_enabled,
                                entry.op,
                                step_params,
                                cur.shape[:2],
                                snap_arr.shape[:2],
                                pixel_transform=entry.pixel_transform,
                                invalidate_wcs=entry.invalidate_wcs,
                                masked=bool(entry.mask_snapshot is not None or entry.mask_spec is not None),
                                mask_digest=entry.mask_digest,
                            )
                        )
                        cur = snap_arr
                        wcs = dict(entry.wcs)
                        staged.append((snap_arr, dict(wcs), True, None, None, None, None, entry.pixel_transform, entry.invalidate_wcs, False, entry.mask_digest))
                        continue
                    raise
                updated_params: dict[str, Any] | None = None
                if entry.op == "ai_onnx" and (hist_idx in canon_set or not step_params.get("pinned_replay")):
                    updated_params = build_ai_replay_params(step_params, meta)
                out_f = np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)
                mask_arr: np.ndarray | None = None
                updated_mask_snap: np.ndarray | None = None
                if cur.shape[:2] == out_f.shape[:2]:
                    if entry.mask_snapshot is not None and entry.mask_snapshot.shape[:2] == cur.shape[:2]:
                        mask_arr = entry.mask_snapshot
                    elif entry.mask_spec is not None:
                        # Fall back to valid parametric/semantic mask_spec when upstream geometry changed or legacy archive carries a stale snapshot (R14-P1-02)
                        mask_arr = rasterize_mask_spec(entry.mask_spec, cur.shape[:2], data=cur)
                        if entry.mask_inverted:
                            mask_arr = np.where(mask_arr >= 1.0, 0.0, np.where(mask_arr <= 0.0, 1.0, 1.0 - mask_arr)).astype(np.float32)
                        if entry.mask_snapshot is not None:
                            updated_mask_snap = mask_arr.copy()
                    elif entry.mask_snapshot is not None:
                        raise ValueError(
                            f"历史步骤「{entry.label}」的栅格蒙版尺寸 ({entry.mask_snapshot.shape[1]}x{entry.mask_snapshot.shape[0]}) "
                            f"与当前图像网格 ({cur.shape[1]}x{cur.shape[0]}) 不一致，已阻止忽略蒙版执行全局重放"
                        )

                masked = mask_arr is not None and cur.shape[:2] == out_f.shape[:2]
                step_md = _mask_array_digest(mask_arr) if masked else None
                if masked:
                    out_f = _blend_exact_mask(cur, out_f, mask_arr)
                step_pt = _raw_pixel_transform(meta)
                step_inv = bool((meta or {}).get("invalidate_wcs", False))
                chain_sigs.append(
                    _canonical_step_sig(
                        True,
                        entry.op,
                        step_params,
                        cur.shape[:2],
                        out_f.shape[:2],
                        pixel_transform=step_pt,
                        invalidate_wcs=step_inv,
                        masked=masked,
                        mask_digest=step_md,
                    )
                )
                if rebuild_wcs:
                    wcs = transform_image_wcs(wcs, cur.shape, out_f.shape, meta, masked=masked)
                    # Restore mid-pipeline user-injected/corrected/cleared WCS ONLY when the ENTIRE upstream pipeline chain + pixel transforms + mask digest match the exact anchored chain (R18-P0-01..R24-P0-04)
                    if pending_anchors is not None and hist_idx in pending_anchors:
                        eff_awcs, eff_akey = pending_anchors[hist_idx]
                    else:
                        eff_awcs, eff_akey = entry.anchored_wcs, entry.anchored_wcs_key
                    if (
                        eff_awcs is not None
                        and eff_akey is not None
                        and _normalize_sig_key(eff_akey) == _normalize_sig_key([init_shape, list(chain_sigs)])
                    ):
                        wcs = dict(eff_awcs)
                else:
                    wcs = dict(entry.wcs)
                cur = np.clip(out_f.astype(np.float32, copy=False), 0.0, 1.0)
                staged.append((cur.copy(), dict(wcs), False, updated_params, used_cal_wcs, updated_mask_snap, used_tracks_wcs, step_pt, step_inv, clear_cal_anchor, step_md))
            elif not is_enabled:
                chain_sigs.append(_canonical_step_sig(False, entry.op, step_params, cur.shape[:2], cur.shape[:2]))
                if not rebuild_wcs:
                    wcs = dict(wcs)
                staged.append((cur.copy(), dict(wcs), False, None, None, None, None, entry.pixel_transform, entry.invalidate_wcs, False, entry.mask_digest))
            else:
                chain_sigs.append(
                    _canonical_step_sig(
                        is_enabled,
                        entry.op,
                        step_params,
                        cur.shape[:2],
                        entry.data.shape[:2],
                        pixel_transform=entry.pixel_transform,
                        invalidate_wcs=entry.invalidate_wcs,
                        masked=bool(entry.mask_snapshot is not None or entry.mask_spec is not None),
                        mask_digest=entry.mask_digest,
                    )
                )
                cur = entry.data.copy()
                wcs = dict(entry.wcs)
                staged.append((cur, dict(wcs), False, None, None, None, None, entry.pixel_transform, entry.invalidate_wcs, False, entry.mask_digest))
        return staged

    def replay_pipeline(
        self,
        start: int = 1,
        *,
        rebuild_wcs: bool = True,
        snapshot_recovery_indices: set[int] | None = None,
        active_limit: int | None = None,
        refresh_stf: bool = True,
    ) -> None:
        """Re-execute all enabled steps from history[start - 1] transactionally so failed replays leave state intact."""
        with self.lock:
            base_rev = self.revision
            entries = [(e, e.enabled, e.params) for e in self.history[start:]]
            start_data = self.history[start - 1].data.copy()
            start_wcs = dict(self.history[start - 1].wcs)
        staged = self._stage_replay(
            start_data,
            start_wcs,
            entries,
            rebuild_wcs=rebuild_wcs,
            snapshot_recovery_indices=snapshot_recovery_indices,
            start_history_idx=start,
            active_limit=active_limit,
        )
        with self.lock:
            if self.revision != base_rev:
                raise RuntimeError("文档在管线重放期间被并发修改，已中止提交")
            for entry, (new_data, new_wcs, recovered, canon_params, used_cal_wcs, new_mask_snap, used_tracks_wcs, step_pt, step_inv, clear_cal_anchor, step_md) in zip(self.history[start:], staged):
                entry.data = new_data
                entry.pixel_transform = step_pt
                entry.invalidate_wcs = step_inv
                if step_md is not None:
                    entry.mask_digest = step_md
                if rebuild_wcs:
                    entry.wcs = new_wcs
                    if used_cal_wcs is not None:
                        entry.calibration_wcs = used_cal_wcs
                    if used_tracks_wcs is not None:
                        entry.calibration_tracks_wcs = used_tracks_wcs
                    if clear_cal_anchor:
                        entry.anchored_calibration_wcs = None
                        entry.calibration_anchor_key = None
                        entry.calibration_expected_input_wcs = None
                if new_mask_snap is not None:
                    entry.mask_snapshot = new_mask_snap
                if canon_params is not None:
                    entry.params = canon_params
                if recovered:
                    entry.params = {**entry.params, "snapshot_recovered": True}
            self._activate_history(self.history_index, refresh_stf=refresh_stf)

    def toggle_step(self, index: int) -> bool:
        """Mute/unmute a step >= 1 and recompute downstream snapshots transactionally with concurrency revision check."""
        with self.lock:
            if index <= 0 or index >= len(self.history):
                return False
            if not self.history[index].op:
                return False
            base_rev = self.revision
            wcs_updates, anchor_updates, cal_anchor_updates = self._compute_captured_wcs_and_anchors()
            start_data = self.history[index - 1].data.copy()
            start_wcs = dict(wcs_updates.get(index - 1, self.history[index - 1].wcs))
            new_enabled = not self.history[index].enabled
            entries = [
                (e, (new_enabled if i == 0 else e.enabled), e.params)
                for i, e in enumerate(self.history[index:])
            ]
        staged = self._stage_replay(
            start_data,
            start_wcs,
            entries,
            rebuild_wcs=True,
            start_history_idx=index,
            pending_anchors=anchor_updates,
            pending_cal_anchors=cal_anchor_updates,
        )
        with self.lock:
            if self.revision != base_rev or index >= len(self.history):
                raise RuntimeError("文档在切换历史步骤期间被并发修改，已中止提交")
            for w_idx, w_val in wcs_updates.items():
                if w_idx < len(self.history):
                    self.history[w_idx].wcs = w_val
            for a_idx, (awcs, akey) in anchor_updates.items():
                if a_idx < len(self.history):
                    self.history[a_idx].anchored_wcs = awcs
                    self.history[a_idx].anchored_wcs_key = akey
            for c_idx, (cwcs, ckey, cexp) in cal_anchor_updates.items():
                if c_idx < len(self.history):
                    self.history[c_idx].anchored_calibration_wcs = cwcs
                    self.history[c_idx].calibration_anchor_key = ckey
                    self.history[c_idx].calibration_expected_input_wcs = cexp
            self.history[index].enabled = new_enabled
            for entry, (new_data, new_wcs, _, canon_params, used_cal_wcs, new_mask_snap, used_tracks_wcs, step_pt, step_inv, clear_cal_anchor, step_md) in zip(self.history[index:], staged):
                entry.data = new_data
                entry.wcs = new_wcs
                entry.pixel_transform = step_pt
                entry.invalidate_wcs = step_inv
                if step_md is not None:
                    entry.mask_digest = step_md
                if used_cal_wcs is not None:
                    entry.calibration_wcs = used_cal_wcs
                if used_tracks_wcs is not None:
                    entry.calibration_tracks_wcs = used_tracks_wcs
                if clear_cal_anchor:
                    entry.anchored_calibration_wcs = None
                    entry.calibration_anchor_key = None
                    entry.calibration_expected_input_wcs = None
                if new_mask_snap is not None:
                    entry.mask_snapshot = new_mask_snap
                if canon_params is not None:
                    entry.params = canon_params
            self._activate_history(self.history_index)
        return True

    def edit_step(self, index: int, new_params: dict[str, Any]) -> bool:
        """Update parameters of an earlier step transactionally (preserving & recanonicalizing AI replay pins)."""
        with self.lock:
            if index <= 0 or index >= len(self.history):
                return False
            if not self.history[index].op:
                return False
            base_rev = self.revision
            wcs_updates, anchor_updates, cal_anchor_updates = self._compute_captured_wcs_and_anchors()
            start_data = self.history[index - 1].data.copy()
            start_wcs = dict(wcs_updates.get(index - 1, self.history[index - 1].wcs))
            target_entry = self.history[index]
            if target_entry.op == "ai_onnx":
                old_p = target_entry.params
                merged_params = dict(old_p)
                profile_changed = "profile" in new_params and new_params["profile"] != old_p.get("profile")
                model_changed = "model_name" in new_params and new_params["model_name"] != old_p.get("model_name")
                pin_keys = ("model_sha256", "fallback_used", "engine", "resolved_model_path", "pinned_replay")
                if profile_changed:
                    # Drop ALL stale profile-derived keys unless explicitly changed to a new value (handles full-form UI edits too, R7-P1-03)
                    profile_derived = (
                        "model_name", "task", "tile_size", "overlap", "guard_margin",
                        "pre_stretch", "target_bg", "auto_linear_norm", "rgb_mode",
                        "domain_mode", "two_stage_residual", "cond_vec", "effective_cond_vec",
                    )
                    explicit_overrides: dict[str, Any] = {}
                    for k, v in new_params.items():
                        if k in pin_keys:
                            continue
                        if k in profile_derived and v == old_p.get(k):
                            continue
                        explicit_overrides[k] = v
                    for stale_k in (*profile_derived, *pin_keys):
                        merged_params.pop(stale_k, None)
                    merged_params.update(explicit_overrides)
                    if "model_name" not in explicit_overrides:
                        merged_params["model_name"] = "builtin"
                else:
                    merged_params.update(new_params)
                    if model_changed:
                        for pin_k in pin_keys:
                            merged_params.pop(pin_k, None)
                params_copy = merged_params
            else:
                params_copy = dict(new_params)
            entries = [
                (e, (True if i == 0 else e.enabled), (params_copy if i == 0 else e.params))
                for i, e in enumerate(self.history[index:])
            ]
        staged = self._stage_replay(
            start_data,
            start_wcs,
            entries,
            rebuild_wcs=True,
            start_history_idx=index,
            recanonicalize_indices={index},
            pending_anchors=anchor_updates,
            pending_cal_anchors=cal_anchor_updates,
        )
        with self.lock:
            if self.revision != base_rev or index >= len(self.history):
                raise RuntimeError("文档在编辑历史步骤期间被并发修改，已中止提交")
            for w_idx, w_val in wcs_updates.items():
                if w_idx < len(self.history):
                    self.history[w_idx].wcs = w_val
            for a_idx, (awcs, akey) in anchor_updates.items():
                if a_idx < len(self.history):
                    self.history[a_idx].anchored_wcs = awcs
                    self.history[a_idx].anchored_wcs_key = akey
            for c_idx, (cwcs, ckey, cexp) in cal_anchor_updates.items():
                if c_idx < len(self.history):
                    self.history[c_idx].anchored_calibration_wcs = cwcs
                    self.history[c_idx].calibration_anchor_key = ckey
                    self.history[c_idx].calibration_expected_input_wcs = cexp
            self.history[index].params = staged[0][3] if staged and staged[0][3] is not None else params_copy
            self.history[index].enabled = True
            for i_off, (entry, (new_data, new_wcs, _, canon_params, used_cal_wcs, new_mask_snap, used_tracks_wcs, step_pt, step_inv, clear_cal_anchor, step_md)) in enumerate(zip(self.history[index:], staged)):
                entry.data = new_data
                entry.wcs = new_wcs
                entry.pixel_transform = step_pt
                entry.invalidate_wcs = step_inv
                if step_md is not None:
                    entry.mask_digest = step_md
                if used_cal_wcs is not None:
                    entry.calibration_wcs = used_cal_wcs
                if used_tracks_wcs is not None:
                    entry.calibration_tracks_wcs = used_tracks_wcs
                if clear_cal_anchor:
                    entry.anchored_calibration_wcs = None
                    entry.calibration_anchor_key = None
                    entry.calibration_expected_input_wcs = None
                if new_mask_snap is not None:
                    entry.mask_snapshot = new_mask_snap
                if i_off > 0 and canon_params is not None:
                    entry.params = canon_params
            self._activate_history(self.history_index)
        return True

    def delete_step(self, index: int) -> bool:
        """Delete a step >= 1 transactionally with concurrency revision check (concurrent double-delete rejected)."""
        with self.lock:
            if index <= 0 or index >= len(self.history):
                return False
            base_rev = self.revision
            wcs_updates = self._compute_captured_wcs_updates()
            start_data = self.history[index - 1].data.copy()
            start_wcs = dict(wcs_updates.get(index - 1, self.history[index - 1].wcs))
            remaining = [(e, e.enabled, e.params) for e in self.history[index + 1 :]]
        staged = self._stage_replay(
            start_data,
            start_wcs,
            remaining,
            rebuild_wcs=True,
            start_history_idx=index,
        )
        with self.lock:
            if self.revision != base_rev or index >= len(self.history):
                raise RuntimeError("文档在删除历史步骤期间被并发修改，已中止重复删除")
            for w_idx, w_val in wcs_updates.items():
                if w_idx < len(self.history):
                    self.history[w_idx].wcs = w_val
            removed = self.history.pop(index)
            removed.cleanup()
            for entry, (new_data, new_wcs, _, canon_params, used_cal_wcs, new_mask_snap, used_tracks_wcs, step_pt, step_inv, clear_cal_anchor, step_md) in zip(self.history[index:], staged):
                entry.data = new_data
                entry.wcs = new_wcs
                entry.pixel_transform = step_pt
                entry.invalidate_wcs = step_inv
                if step_md is not None:
                    entry.mask_digest = step_md
                if used_cal_wcs is not None:
                    entry.calibration_wcs = used_cal_wcs
                if used_tracks_wcs is not None:
                    entry.calibration_tracks_wcs = used_tracks_wcs
                if clear_cal_anchor:
                    entry.anchored_calibration_wcs = None
                    entry.calibration_anchor_key = None
                    entry.calibration_expected_input_wcs = None
                if new_mask_snap is not None:
                    entry.mask_snapshot = new_mask_snap
                if canon_params is not None:
                    entry.params = canon_params
            if self.history_index >= index:
                self.history_index = max(index - 1, self.history_index - 1)
            self._activate_history(self.history_index)
        return True

    def create_snapshot(
        self,
        name: str | None = None,
        viewport_adjust: dict[str, float] | None = None,
    ) -> SnapshotBranch:
        """Save a non-destructive virtual copy / snapshot branch of the current state."""
        with self.lock:
            snap_id = uuid.uuid4().hex[:8]
            label_name = (name or "").strip() or f"快照 #{len(self.snapshots) + 1}"
            steps_meta = [
                {
                    "label": h.label,
                    "op": h.op,
                    "params": dict(h.params),
                    "enabled": h.enabled,
                    "mask_inverted": h.mask_inverted,
                    "mask_spec": dict(h.mask_spec) if h.mask_spec else None,
                }
                for h in self.history[1 : self.history_index + 1]
            ]
            snap_entry = HistoryEntry(label=label_name, params={}, data=self.data.copy(), wcs=image_wcs(self.header))
            snap = SnapshotBranch(
                id=snap_id,
                name=label_name,
                created_at=time.time(),
                entry=snap_entry,
                stf_enabled=self.stf_enabled,
                stf_linked=self.stf_linked,
                stf_params={k: list(v) for k, v in (self.stf_params or {}).items()},
                viewport_adjust=dict(viewport_adjust or {}),
                steps_meta=steps_meta,
            )
            self.snapshots.append(snap)
            self._sync_mmap_cache()
            return snap

    def get_snapshot(self, snap_id: str) -> SnapshotBranch:
        with self.lock:
            for s in self.snapshots:
                if s.id == snap_id:
                    return s
        raise KeyError(f"快照不存在: {snap_id}")

    def restore_snapshot(self, snap_id: str) -> SnapshotBranch:
        """Switch current document state to the target snapshot branch."""
        with self.lock:
            snap = self.get_snapshot(snap_id)
            self.stf_enabled = snap.stf_enabled
            self.stf_linked = snap.stf_linked
            self.stf_params = {k: list(v) for k, v in snap.stf_params.items()}
            self.stf_revision += 1
            self.push_history(
                label=f"切换快照「{snap.name}」",
                params={"snapshot_id": snap.id, "snapshot_name": snap.name},
                new_data=snap.entry.data.copy(),
                wcs=snap.entry.wcs,
            )
            return snap

    def delete_snapshot(self, snap_id: str) -> bool:
        with self.lock:
            for i, s in enumerate(self.snapshots):
                if s.id == snap_id:
                    s.cleanup()
                    del self.snapshots[i]
                    return True
            return False

    def get_version_data(self, version: str = "current") -> np.ndarray:
        """Return the current, previous, initial, historical, or snapshot image array."""
        if version == "initial":
            return self.history[0].data
        if version == "previous":
            idx = max(0, self.history_index - 1)
            return self.history[idx].data
        if version.startswith("history:"):
            try:
                idx = int(version.removeprefix("history:"))
            except ValueError:
                raise KeyError(version) from None
            if not 0 <= idx < len(self.history):
                raise KeyError(version)
            return self.history[idx].data
        if version.startswith("snap:"):
            sid = version.split(":", 1)[1]
            return self.get_snapshot(sid).entry.data
        return self.data

    def undo(self) -> bool:
        with self.lock:
            if self.history_index <= 0:
                return False
            self.capture_current_wcs()
            self._activate_history(self.history_index - 1)
            return True

    def redo(self) -> bool:
        with self.lock:
            if self.history_index >= len(self.history) - 1:
                return False
            self.capture_current_wcs()
            self._activate_history(self.history_index + 1)
            return True

    def jump_history(self, index: int) -> bool:
        with self.lock:
            if index < 0 or index >= len(self.history):
                return False
            self.capture_current_wcs()
            self._activate_history(index)
            return True

    def cleanup_all(self) -> None:
        for entry in self.history:
            entry.cleanup()
        for snap in self.snapshots:
            snap.cleanup()
        if self.raw_source_cache_path is not None:
            try:
                self.raw_source_cache_path.unlink(missing_ok=True)
            except Exception:
                pass
            self.raw_source_cache_path = None
        pyramid_cache.invalidate_doc(self.id)

    def summary(self) -> dict[str, Any]:
        keep_hdr_keys = (
            "OBJECT",
            "CRVAL1",
            "CRVAL2",
            "CD1_1",
            "CD2_2",
            "CTYPE1",
            "CTYPE2",
            "PIXSCALE",
            "FOCALLEN",
            "FOCAL35",
            "XPIXSZ",
            "EXIF_SCALE",
            "MAKE",
            "MODEL",
            "INSTRUME",
            "LENS",
            "APERTURE",
            "EXPTIME",
            "EXPSHUT",
            "ISOSPEED",
            "RAW_MODE",
            "BAYERPAT",
            "CAMWB",
        )
        m_doc_ref = workspace.documents.get(self.mask_doc_id) if self.mask_doc_id else None
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "revision": self.revision,
            "mask_revision": self.mask_revision,
            "mask_doc_revision": int(m_doc_ref.revision) if m_doc_ref is not None else 0,
            "has_wcs": ("CRVAL1" in self.header and "CRVAL2" in self.header),
            "can_redecode_raw": bool(self.source_path or (self.raw_source_cache_path and self.raw_source_cache_path.exists())),
            "header": {k: self.header[k] for k in keep_hdr_keys if k in self.header},
            "exif": build_exif_card(self.header, self.width, self.height),
            "stf_enabled": self.stf_enabled,
            "stf_linked": self.stf_linked,
            "stf_params": self.stf_params,
            "mask_doc_id": self.mask_doc_id,
            "mask_spec": self.mask_spec,
            "has_active_mask": self.has_active_mask,
            "mask_enabled": self.mask_enabled,
            "mask_inverted": self.mask_inverted,
            "mask_show_overlay": self.mask_show_overlay,
            "history_index": self.history_index,
            "history": [
                {
                    "index": i,
                    "label": h.label,
                    "op": h.op,
                    "params": h.params,
                    "enabled": h.enabled,
                    "has_mask": bool(h.mask_snapshot is not None or h.mask_spec is not None),
                    "mask_spec": h.mask_spec,
                }
                for i, h in enumerate(self.history)
            ],
            "snapshots": [s.summary() for s in self.snapshots],
        }


class WorkspaceState:
    """In-memory registry of open AstroLab documents."""

    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}
        self.mmap_threshold_bytes: int = MMAP_THRESHOLD_BYTES

    def cache_stats(self) -> dict[str, Any]:
        mmap_entries = 0
        mmap_bytes = 0
        ram_entries = 0
        ram_bytes = 0
        for doc in self.documents.values():
            for entry in doc.history:
                if entry.is_mmapped:
                    mmap_entries += 1
                    mmap_bytes += entry.nbytes
                else:
                    ram_entries += 1
                    ram_bytes += entry.nbytes
            for snap in doc.snapshots:
                if snap.entry.is_mmapped:
                    mmap_entries += 1
                    mmap_bytes += snap.entry.nbytes
                else:
                    ram_entries += 1
                    ram_bytes += snap.entry.nbytes
        return {
            "mmap_entries": mmap_entries,
            "mmap_bytes": mmap_bytes,
            "ram_entries": ram_entries,
            "ram_bytes": ram_bytes,
            "cached_frames": mmap_entries + ram_entries,
            "threshold_bytes": self.mmap_threshold_bytes,
            "cache_dir": str(MMAP_CACHE_DIR),
        }

    def create_document(
        self,
        name: str,
        data: np.ndarray,
        header: dict[str, Any] | None = None,
        stf_enabled: bool = True,
        stf_linked: bool = True,
        source_path: str | None = None,
        raw_bytes_for_redecode: bytes | None = None,
    ) -> Document:
        doc_id = uuid.uuid4().hex[:10]
        raw_cache_path: Path | None = None
        if raw_bytes_for_redecode is not None:
            ext = os.path.splitext(name)[1].lower() or ".raw"
            MMAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            raw_cache_path = MMAP_CACHE_DIR / f"rawsrc_{doc_id}{ext}"
            raw_cache_path.write_bytes(raw_bytes_for_redecode)

        doc = Document(
            id=doc_id,
            name=name,
            data=data,
            header=header or {},
            stf_enabled=stf_enabled,
            stf_linked=stf_linked,
            source_path=source_path,
            raw_source_cache_path=raw_cache_path,
            mmap_threshold_bytes=self.mmap_threshold_bytes,
        )
        self.documents[doc_id] = doc
        return doc

    def get_doc(self, doc_id: str) -> Document:
        doc = self.documents.get(doc_id)
        if doc is None:
            raise KeyError(f"文档不存在: {doc_id}")
        return doc

    def delete_doc(self, doc_id: str) -> None:
        doc = self.documents.get(doc_id)
        if doc is None:
            raise KeyError(f"文档不存在: {doc_id}")
        # Phase 1: Detach from referencing documents under canonical lock order BEFORE removing from registry (R8-P1-02)
        for other in list(self.documents.values()):
            if other is doc:
                continue
            with lock_documents(other, doc):
                if other.mask_doc_id == doc_id:
                    other.mask_doc_id = None
                    other.mask_show_overlay = False
                    other.bump_mask_revision()
        # Phase 2: Acquire doc.lock before popping & releasing mmap files so no in-flight masked write reads freed state
        with doc.lock:
            popped = self.documents.pop(doc_id, None)
            if popped is None:
                raise KeyError(f"文档不存在: {doc_id}")
            popped.cleanup_all()
        # Phase 3: Sweep in case a concurrent mask attach raced between Phase 1 and Phase 2
        for other in list(self.documents.values()):
            with other.lock:
                if other.mask_doc_id == doc_id:
                    other.mask_doc_id = None
                    other.mask_show_overlay = False
                    other.bump_mask_revision()
        from backend.engine.memory_guard import release_os_heap_arenas
        release_os_heap_arenas()

    @contextmanager
    def lock_with_mask(self, doc: Document) -> Iterator[Document | None]:
        """Acquire locks on doc and its currently attached mask_doc (if any) in canonical doc.id order (deadlock-free)."""
        while True:
            mask_id = doc.mask_doc_id
            m_doc = self.documents.get(mask_id) if mask_id else None
            with lock_documents(doc, m_doc):
                cur_mask_id = doc.mask_doc_id
                cur_m_doc = self.documents.get(cur_mask_id) if cur_mask_id else None
                if cur_m_doc is m_doc:
                    yield m_doc
                    return

    def _resolve_mask_locked(self, doc: Document, mask_doc: Document | None, *, strict: bool = True) -> np.ndarray | None:
        """Resolve active 2D float32 mask while caller ALREADY holds workspace.lock_with_mask(doc)."""
        if not doc.mask_enabled:
            return None

        if doc.mask_spec is not None:
            try:
                m = doc.resolve_parametric_mask()
            except ValueError as exc:
                if strict:
                    raise MaskMismatchError(str(exc)) from exc
                return None
            if m is not None:
                if m.shape[:2] != (doc.height, doc.width):
                    if strict:
                        raise MaskMismatchError(
                            f"参数化蒙版尺寸 ({m.shape[1]}x{m.shape[0]}) 与目标图像 ({doc.width}x{doc.height}) 不一致"
                        )
                    return None
                if doc.mask_inverted:
                    m = np.where(m >= 1.0, 0.0, np.where(m <= 0.0, 1.0, 1.0 - m)).astype(np.float32)
                return np.clip(m, 0.0, 1.0)

        if not doc.mask_doc_id:
            return None
        if mask_doc is None:
            if strict:
                raise StaleRevisionError("关联蒙版文档已被并发删除，已中止无蒙版覆盖提交")
            return None
        if mask_doc.height != doc.height or mask_doc.width != doc.width:
            if strict:
                raise MaskMismatchError(
                    f"关联栅格蒙版「{mask_doc.name}」尺寸 ({mask_doc.width}x{mask_doc.height}) "
                    f"与目标图像 ({doc.width}x{doc.height}) 不一致，请先卸除或调整蒙版尺寸"
                )
            return None
        m = to_luminance(mask_doc.data)
        if doc.mask_inverted:
            m = np.where(m >= 1.0, 0.0, np.where(m <= 0.0, 1.0, 1.0 - m)).astype(np.float32)
        return np.clip(m, 0.0, 1.0)

    def resolve_mask(self, doc: Document, *, strict: bool = True) -> np.ndarray | None:
        """Return active 2D float32 mask array matching doc's dimensions; raises MaskMismatchError on grid mismatch when strict=True."""
        with self.lock_with_mask(doc) as mask_doc:
            return self._resolve_mask_locked(doc, mask_doc, strict=strict)

    def effective_mask_state(self, doc: Document) -> tuple[int, str | None, int | None]:
        """Return (doc.mask_revision, doc.mask_doc_id, attached_mask_doc.revision) atomically under ordered doc+mask locks."""
        with self.lock_with_mask(doc) as m_doc:
            m_rev = int(m_doc.revision) if m_doc is not None else None
            return (int(doc.mask_revision), doc.mask_doc_id, m_rev)

    def snapshot_for_mutation(self, doc: Document) -> tuple[np.ndarray, int, tuple[int, str | None, int | None]]:
        """Atomically capture (data_copy, revision, effective_mask_state) under ordered doc+mask locks."""
        with self.lock_with_mask(doc) as m_doc:
            m_rev = int(m_doc.revision) if m_doc is not None else None
            return doc.data.copy(), int(doc.revision), (int(doc.mask_revision), doc.mask_doc_id, m_rev)

    def apply_with_mask(
        self,
        doc: Document,
        label: str,
        params: dict[str, Any],
        new_data: np.ndarray,
        respect_mask: bool = True,
        op: str = "",
        meta: dict[str, Any] | None = None,
        expected_revision: int | None = None,
        expected_mask_state: tuple[int, str | None, int | None] | None = None,
    ) -> Document:
        """Blend new_data with doc.data if a mask is active (exact 0-delta outside mask), synchronized under ordered doc+mask locks."""
        with self.lock_with_mask(doc) as m_doc:
            if expected_revision is not None and int(doc.revision) != int(expected_revision):
                raise StaleRevisionError(
                    f"文档在操作执行期间被并发修改 (rev {expected_revision} -> {doc.revision})，已中止覆盖提交"
                )
            cur_mask_state = (int(doc.mask_revision), doc.mask_doc_id, int(m_doc.revision) if m_doc is not None else None)
            if expected_mask_state is not None and cur_mask_state != expected_mask_state:
                raise StaleRevisionError("关联蒙版在操作执行期间被并发修改，已中止覆盖提交")
            out = np.clip(new_data.astype(np.float32, copy=False), 0.0, 1.0)
            applied_mask: np.ndarray | None = None
            applied_spec: dict[str, Any] | None = None
            used_inverted = False

            applied_mask_digest: str | None = None
            if respect_mask:
                mask = self._resolve_mask_locked(doc, m_doc, strict=True)
                if mask is not None and out.shape[:2] == doc.data.shape[:2]:
                    out = _blend_exact_mask(doc.data, out, mask)
                    applied_mask_digest = _mask_array_digest(mask)
                    used_inverted = bool(doc.mask_inverted)
                    if doc.mask_spec is not None:
                        applied_spec = dict(doc.mask_spec)
                        # For purely geometric masks (gradient/radial/intersect), parametric spec alone reproduces exact float32 mask!
                        # For data-dependent semantic masks (sky_ground, incl. nested in intersect), keep snapshot so downstream changes never shift horizon.
                        if _mask_spec_has_semantic(doc.mask_spec):
                            applied_mask = mask.copy()
                    else:
                        applied_mask = mask.copy()

            doc.push_history(
                label,
                params,
                out,
                op=op,
                mask_snapshot=applied_mask,
                mask_inverted=used_inverted,
                mask_spec=applied_spec,
                mask_digest=applied_mask_digest,
                meta=meta,
            )
        return doc


workspace = WorkspaceState()
