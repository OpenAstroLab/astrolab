"""Anonymous A/B blind-test, synchronized stretch/diff rendering, and failure-ROI case-pack engine."""

from __future__ import annotations

import atexit
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import threading
import time
from typing import Any, Iterator
import uuid
import zipfile

try:
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

import numpy as np
from PIL import Image, ImageDraw

from backend.engine.ai_blindtest_media import (  # noqa: F401
    _align_pair_shape,
    _content_fingerprint,
    _downsample_for_preview,
    _extract_celestial_wcs_versions,
    _normalize_blindtest_array,
    _sanitize_roi,
    _to_rgb_float,
    _update_crop_header_wcs,
    _wcs_grids_compatible,
    compute_candidate_identity,
    compute_candidate_metrics,
    compute_rig_hash,
    compute_shared_stf_params,
    render_diff_png,
    render_view_png,
)
from backend.engine.ai_blindtest_privacy import (  # noqa: F401
    _BASENAME_META_KEYS,
    _NAXIS_NUM_RE,
    _SAFE_SHAREABLE_FITS_KEYS,
    _SAFE_WCS_KEY_RE,
    _SECRET_META_KEYS,
    _basename_from_raw_path,
    _find_relative_file_path_spans,
    _has_email,
    _has_relative_file_path,
    _is_safe_shareable_fits_key,
    _looks_like_local_path,
    _looks_like_local_path_no_http,
    _redact_emails,
    _safe_basename_cross_platform,
    _sanitize_shareable_meta,
    _sanitize_shareable_value,
    _scrub_embedded_paths,
    _scrub_http_url,
    _scrub_pct_tokens,
    _scrub_relative_file_paths,
    _strip_pii_fits_header,
    _unquote_twice,
    _url_has_sensitive_payload,
    _validate_rig_meta,
)
from backend.engine.io_handler import export_image_bytes

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _resolve_writable_dir(sub_rel: str, app_support_sub: str) -> Path:
    user_dir = os.environ.get("ASTROLAB_USER_DATA_DIR")
    if user_dir:
        return Path(user_dir).expanduser().resolve() / app_support_sub
    repo_dir = ROOT_DIR / sub_rel
    probe = repo_dir if repo_dir.exists() else repo_dir.parent
    if os.access(probe, os.W_OK):
        return repo_dir
    return Path.home() / "Library" / "Application Support" / "AstroLab" / app_support_sub


def _resolve_default_data_dir() -> Path:
    return _resolve_writable_dir("data/blindtest_sessions", "blindtest_sessions")


def _resolve_default_export_dir() -> Path:
    return _resolve_writable_dir("exports/blindtest_cases", "blindtest_cases")


DEFAULT_BLINDTEST_DATA_DIR = _resolve_default_data_dir()
DEFAULT_CASE_EXPORT_DIR = _resolve_default_export_dir()

FAILURE_TAG_CATALOG: list[dict[str, str]] = [
    {"id": "halo_ring", "label": "亮星大光环/反射环"},
    {"id": "diffraction_spike", "label": "长衍射芒残留"},
    {"id": "dark_crater", "label": "暗坑洞/负值黑环"},
    {"id": "galaxy_core_damage", "label": "星系核/亮星云误伤"},
    {"id": "corner_coma", "label": "边角彗差/像散未修净"},
    {"id": "color_shift", "label": "星色偏/通道漂移"},
    {"id": "banding_mottle", "label": "CMOS 条纹/拖纹/斑驳"},
    {"id": "star_attenuation", "label": "暗星吞噬/通量衰减"},
    {"id": "false_stars", "label": "假星/背景过锐化噪点"},
    {"id": "seam_artifact", "label": "分块拼缝/边缘异常"},
    {"id": "other", "label": "其他问题"},
]
VALID_FAILURE_TAGS = {item["id"] for item in FAILURE_TAG_CATALOG}
VALID_WINNERS = ("left", "right", "tie", "both_bad")
VALID_TASKS = ("deconv", "starless", "denoise")
VALID_DIFF_MODES = ("luminance", "chromatic")
RIG_SCHEMA_VERSION = 2
_RIG_V2_RE = re.compile(r"^rig_v2_[0-9a-f]{10}$")


class VoteConflictError(ValueError):
    """Raised when a blind-test session already has a persisted vote."""


def _is_valid_vote_record(obj: Any) -> bool:
    """Strictly validate vote record schema (explicit boolean blind, valid winner enum, string tags) before aggregation."""
    if not isinstance(obj, dict):
        return False
    sid = obj.get("session_id")
    if not isinstance(sid, str) or not sid.strip():
        return False
    wk = obj.get("winner_key")
    if not isinstance(wk, str) or wk not in ("candidate_a", "candidate_b", "tie", "both_bad"):
        return False
    if "blind" not in obj or not isinstance(obj["blind"], bool):
        return False
    if "rig_schema" in obj and (isinstance(obj["rig_schema"], bool) or not isinstance(obj["rig_schema"], int)):
        return False
    tags = obj.get("failure_tags")
    if tags is not None:
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            return False
    rm = obj.get("rig_meta")
    if rm is not None:
        if not isinstance(rm, dict) or not all(isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in rm.items()):
            return False
    return True


def _pid_is_alive(pid: int) -> bool:
    """Return True if a process with the given PID appears alive (OS-specific: OpenProcess on Windows, kill(0) on POSIX)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                err = kernel32.GetLastError()
                return err == 5  # ERROR_ACCESS_DENIED => process exists
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def _atomic_publish_lockfile(target_path: Path, payload: bytes) -> int | None:
    """Atomically create target_path containing complete payload via tmp + hardlink (never leaves empty lockfile); returns st_ino or None."""
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    fd: int | None = None
    try:
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.write(fd, payload)
        os.fsync(fd)
        ino = os.fstat(fd).st_ino
        os.close(fd)
        fd = None
        try:
            os.link(str(tmp_path), str(target_path))
            return ino
        except FileExistsError:
            return None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _read_lock_owner_info(path: Path) -> tuple[int, str]:
    """Return (owner_pid, token_hash) from a fallback lockfile, or (-1, '') if unreadable."""
    try:
        txt = path.read_text(encoding="ascii", errors="ignore").strip()
        if not txt:
            return -1, ""
        parts = txt.split(":", 1)
        pid = int(parts[0])
        tok = parts[1] if len(parts) > 1 else ""
        tok_hash = hashlib.sha256(tok.encode("ascii", errors="ignore")).hexdigest()[:12]
        return pid, tok_hash
    except (OSError, ValueError):
        return -1, ""


def _read_lock_owner_pid(path: Path) -> int:
    return _read_lock_owner_info(path)[0]


def _lock_matches(path: Path, expected_ino: int, expected_tok_hash: str) -> bool:
    try:
        if int(os.stat(path).st_ino) != expected_ino:
            return False
        _, cur_tok = _read_lock_owner_info(path)
        return cur_tok == expected_tok_hash
    except OSError:
        return False


@contextmanager
def _interprocess_file_lock(lock_path: Path, timeout_s: float = 15.0) -> Iterator[None]:
    """Cross-platform interprocess exclusive file lock (fcntl.flock on POSIX, msvcrt on Windows, token-verified link+reclaim fallback)."""
    if fcntl is not None:
        with lock_path.open("a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        return

    if msvcrt is not None:
        deadline = time.monotonic() + timeout_s
        with lock_path.open("a+b") as lock_fh:
            lock_fh.seek(0)
            while True:
                try:
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"等待投票文件锁超时: {lock_path}")
                    time.sleep(0.01)
            try:
                yield
            finally:
                try:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        return

    excl_path = lock_path.with_name(f"{lock_path.name}.excl")
    my_token = uuid.uuid4().hex
    my_tok_hash = hashlib.sha256(my_token.encode("ascii")).hexdigest()[:12]
    payload = f"{os.getpid()}:{my_token}\n".encode("ascii")
    deadline = time.monotonic() + timeout_s
    my_ino: int | None = None
    while True:
        my_ino = _atomic_publish_lockfile(excl_path, payload)
        if my_ino is not None:
            break
        # Per-(ino, token) reclaim mutex: unlinks excl_path BEFORE releasing reclaim_mutex so no live lockfile can ever be unlinked (R7-P1-09)
        try:
            excl_ino = int(os.stat(excl_path).st_ino)
        except OSError:
            continue
        owner_pid, excl_tok = _read_lock_owner_info(excl_path)
        if owner_pid > 0 and not _pid_is_alive(owner_pid):
            reclaim_mutex = lock_path.with_name(f"{lock_path.name}.reclaim.{excl_ino}.{excl_tok}")
            rm_ino = _atomic_publish_lockfile(reclaim_mutex, payload)
            if rm_ino is not None:
                try:
                    if _lock_matches(excl_path, excl_ino, excl_tok) and not _pid_is_alive(_read_lock_owner_pid(excl_path)):
                        excl_path.unlink(missing_ok=True)
                finally:
                    if _lock_matches(reclaim_mutex, rm_ino, my_tok_hash):
                        try:
                            reclaim_mutex.unlink(missing_ok=True)
                        except OSError:
                            pass
                continue
            else:
                try:
                    rm_stale_ino = int(os.stat(reclaim_mutex).st_ino)
                except OSError:
                    continue
                rm_pid, rm_tok = _read_lock_owner_info(reclaim_mutex)
                if rm_pid > 0 and not _pid_is_alive(rm_pid):
                    reclaim2 = lock_path.with_name(f"{lock_path.name}.reclaim2.{excl_ino}.{excl_tok}.{rm_stale_ino}.{rm_tok}")
                    r2_ino = _atomic_publish_lockfile(reclaim2, payload)
                    if r2_ino is not None:
                        try:
                            # CRITICAL ORDER: remove dead excl_path FIRST, and ONLY THEN remove stale reclaim_mutex!
                            if _lock_matches(excl_path, excl_ino, excl_tok) and not _pid_is_alive(_read_lock_owner_pid(excl_path)):
                                try:
                                    excl_path.unlink(missing_ok=True)
                                except OSError:
                                    pass
                            if _lock_matches(reclaim_mutex, rm_stale_ino, rm_tok) and not _pid_is_alive(_read_lock_owner_pid(reclaim_mutex)):
                                try:
                                    reclaim_mutex.unlink(missing_ok=True)
                                except OSError:
                                    pass
                        finally:
                            if _lock_matches(reclaim2, r2_ino, my_tok_hash):
                                try:
                                    reclaim2.unlink(missing_ok=True)
                                except OSError:
                                    pass
                        continue
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待投票文件锁超时: {excl_path}")
        time.sleep(0.01)
    try:
        yield
    finally:
        if my_ino is not None and _lock_matches(excl_path, my_ino, my_tok_hash):
            try:
                excl_path.unlink(missing_ok=True)
            except OSError:
                pass


def _spill_array_to_memmap(arr: np.ndarray, swap_dir: Path, name: str) -> np.ndarray:
    """Spill a float32 array to a read-only memmap file inside swap_dir so resident heap stays bounded."""
    swap_dir.mkdir(parents=True, exist_ok=True)
    path = swap_dir / f"{name}.f32"
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm
    return np.memmap(path, dtype=np.float32, mode="r", shape=arr.shape)


@dataclass
class BlindTestSession:
    """In-memory or disk-spilled anonymous A/B comparison session backed by float32 arrays."""

    session_id: str
    created_at: float
    task: str
    source_name: str
    source_header: dict[str, Any]
    source_data: np.ndarray
    candidate_a_label: str
    candidate_a_data: np.ndarray
    candidate_a_orig_data: np.ndarray
    candidate_a_header: dict[str, Any]
    candidate_a_meta: dict[str, Any]
    candidate_a_id: str
    candidate_a_provenance: dict[str, Any]
    candidate_b_label: str
    candidate_b_data: np.ndarray
    candidate_b_orig_data: np.ndarray
    candidate_b_header: dict[str, Any]
    candidate_b_meta: dict[str, Any]
    candidate_b_id: str
    candidate_b_provenance: dict[str, Any]
    blind: bool
    swapped: bool  # False => Left=A, Right=B; True => Left=B, Right=A
    stf_shared: dict[str, list[float]]
    stf_strong: dict[str, list[float]]
    rig_meta: dict[str, Any] = field(default_factory=dict)
    metrics_a: dict[str, Any] = field(default_factory=dict)
    metrics_b: dict[str, Any] = field(default_factory=dict)
    vote_record: dict[str, Any] | None = None
    disk_backed: bool = False
    swap_dir: Path | None = None

    @property
    def logical_nbytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for arr in (
            self.source_data,
            self.candidate_a_data,
            self.candidate_a_orig_data,
            self.candidate_b_data,
            self.candidate_b_orig_data,
        ):
            aid = id(arr)
            if aid not in seen:
                seen.add(aid)
                total += int(arr.nbytes)
        return total

    @property
    def nbytes(self) -> int:
        """Resident heap byte footprint (0 for disk-backed memmap arrays)."""
        seen: set[int] = set()
        total = 0
        for arr in (
            self.source_data,
            self.candidate_a_data,
            self.candidate_a_orig_data,
            self.candidate_b_data,
            self.candidate_b_orig_data,
        ):
            aid = id(arr)
            if aid not in seen:
                seen.add(aid)
                if not isinstance(arr, np.memmap):
                    total += int(arr.nbytes)
        return total

    def close(self) -> None:
        if self.swap_dir is not None and self.swap_dir.exists():
            shutil.rmtree(self.swap_dir, ignore_errors=True)
            self.swap_dir = None

    @property
    def left_data(self) -> np.ndarray:
        return self.candidate_b_orig_data if self.swapped else self.candidate_a_orig_data

    @property
    def right_data(self) -> np.ndarray:
        return self.candidate_a_orig_data if self.swapped else self.candidate_b_orig_data

    @property
    def left_label(self) -> str:
        return self.candidate_b_label if self.swapped else self.candidate_a_label

    @property
    def right_label(self) -> str:
        return self.candidate_a_label if self.swapped else self.candidate_b_label

    @property
    def left_key(self) -> str:
        return "candidate_b" if self.swapped else "candidate_a"

    @property
    def right_key(self) -> str:
        return "candidate_a" if self.swapped else "candidate_b"

    def public_summary(self) -> dict[str, Any]:
        h, w = self.source_data.shape[:2]
        channels = int(self.source_data.shape[2]) if self.source_data.ndim == 3 else 1
        unblinded = (not self.blind) or (self.vote_record is not None)
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "task": self.task,
            "source_name": self.source_name,
            "width": int(w),
            "height": int(h),
            "channels": channels,
            "blind": self.blind,
            "unblinded": unblinded,
            "rig_meta": dict(self.rig_meta),
            "failure_tag_catalog": FAILURE_TAG_CATALOG,
            "voted": self.vote_record is not None,
        }
        if unblinded:
            out["reveal"] = {
                "left_label": self.left_label,
                "right_label": self.right_label,
                "left_key": self.left_key,
                "right_key": self.right_key,
                "candidate_a_label": self.candidate_a_label,
                "candidate_b_label": self.candidate_b_label,
                "candidate_a_id": self.candidate_a_id,
                "candidate_b_id": self.candidate_b_id,
                "metrics_left": self.metrics_b if self.swapped else self.metrics_a,
                "metrics_right": self.metrics_a if self.swapped else self.metrics_b,
                "meta_left": self.candidate_b_meta if self.swapped else self.candidate_a_meta,
                "meta_right": self.candidate_a_meta if self.swapped else self.candidate_b_meta,
            }
            if self.vote_record is not None:
                out["vote"] = dict(self.vote_record)
        return out


class BlindTestManager:
    """Manages active blind-test sessions, atomic JSONL vote persistence, and ROI case-pack exports."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        export_dir: Path | None = None,
        max_sessions: int = 6,
        max_total_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self._explicit_data_dir = Path(data_dir) if data_dir is not None else None
        self._explicit_export_dir = Path(export_dir) if export_dir is not None else None
        self.max_sessions = max(1, int(max_sessions))
        self.max_total_bytes = max(32 * 1024 * 1024, int(max_total_bytes))
        self._sessions: OrderedDict[str, BlindTestSession] = OrderedDict()
        self._lock = threading.RLock()

    @property
    def data_dir(self) -> Path:
        return self._explicit_data_dir if self._explicit_data_dir is not None else _resolve_default_data_dir()

    @property
    def export_dir(self) -> Path:
        return self._explicit_export_dir if self._explicit_export_dir is not None else _resolve_default_export_dir()

    @property
    def votes_path(self) -> Path:
        return self.data_dir / "votes.jsonl"

    @property
    def quarantine_path(self) -> Path:
        return self.data_dir / "votes.quarantine.jsonl"

    def _evict_if_needed(self, incoming_bytes: int = 0) -> None:
        total_bytes = sum(s.nbytes for s in self._sessions.values()) + max(0, int(incoming_bytes))
        while self._sessions and (
            len(self._sessions) > self.max_sessions
            or total_bytes > self.max_total_bytes
        ):
            if incoming_bytes == 0 and len(self._sessions) <= 1 and total_bytes <= self.max_total_bytes:
                break
            _, evicted = self._sessions.popitem(last=False)
            total_bytes -= evicted.nbytes
            evicted.close()

    def close_all(self) -> None:
        with self._lock:
            while self._sessions:
                _, s = self._sessions.popitem(last=False)
                s.close()

    def create_session(
        self,
        *,
        task: str,
        source_name: str,
        source_header: dict[str, Any],
        source_data: np.ndarray,
        candidate_a_label: str,
        candidate_a_data: np.ndarray,
        candidate_a_meta: dict[str, Any] | None,
        candidate_a_header: dict[str, Any] | None = None,
        candidate_b_label: str,
        candidate_b_data: np.ndarray,
        candidate_b_meta: dict[str, Any] | None,
        candidate_b_header: dict[str, Any] | None = None,
        blind: bool = True,
        rig_meta: dict[str, Any] | None = None,
        force_swapped: bool | None = None,
        take_ownership: bool = False,
    ) -> BlindTestSession:
        src_norm = _normalize_blindtest_array(source_data, name="基准图像")
        ca_norm = _normalize_blindtest_array(candidate_a_data, name="候选 A")
        cb_norm = _normalize_blindtest_array(candidate_b_data, name="候选 B")

        clean_source_name = _safe_basename_cross_platform(str(source_name or ""))
        lbl_a = _safe_basename_cross_platform(candidate_a_label.strip() or "Candidate A")
        lbl_b = _safe_basename_cross_platform(candidate_b_label.strip() or "Candidate B")
        cid_a, prov_a = compute_candidate_identity(lbl_a, candidate_a_meta, data=ca_norm)
        cid_b, prov_b = compute_candidate_identity(lbl_b, candidate_b_meta, data=cb_norm)
        if cid_a == cid_b:
            raise ValueError("方案 A 与方案 B 的有效身份完全相同，禁止自我盲测对比（请切换模型、修改参数或选择另一张图像）")

        src = src_norm if take_ownership else src_norm.copy()
        ca_orig = ca_norm if take_ownership else ca_norm.copy()
        cb_orig = cb_norm if take_ownership else cb_norm.copy()
        ca = _align_pair_shape(src, ca_orig)
        cb = _align_pair_shape(src, cb_orig)

        stf_shared = compute_shared_stf_params(src, strong=False)
        stf_strong = compute_shared_stf_params(src, strong=True)
        metrics_a = compute_candidate_metrics(src, ca)
        metrics_b = compute_candidate_metrics(src, cb)

        # Estimate resident footprint and spill oversized single sessions to read-only memmap swap files
        seen_ids: set[int] = set()
        est_bytes = 0
        for arr in (src, ca_orig, ca, cb_orig, cb):
            if id(arr) not in seen_ids:
                seen_ids.add(id(arr))
                est_bytes += int(arr.nbytes)

        session_id = f"bt_{uuid.uuid4().hex[:10]}"
        disk_backed = False
        swap_dir: Path | None = None
        if est_bytes > self.max_total_bytes:
            swap_dir = Path(tempfile.mkdtemp(prefix=f"astrolab_{session_id}_"))
            try:
                ca_same = ca is ca_orig
                cb_same = cb is cb_orig
                src = _spill_array_to_memmap(src, swap_dir, "source")
                ca_orig = _spill_array_to_memmap(ca_orig, swap_dir, "cand_a_orig")
                ca = ca_orig if ca_same else _spill_array_to_memmap(ca, swap_dir, "cand_a")
                cb_orig = _spill_array_to_memmap(cb_orig, swap_dir, "cand_b_orig")
                cb = cb_orig if cb_same else _spill_array_to_memmap(cb, swap_dir, "cand_b")
                disk_backed = True
            except Exception:
                shutil.rmtree(swap_dir, ignore_errors=True)
                raise

        clean_rig_meta = _validate_rig_meta(rig_meta)
        swapped = bool(secrets.randbits(1)) if (blind and force_swapped is None) else bool(force_swapped or False)
        sess = BlindTestSession(
            session_id=session_id,
            created_at=time.time(),
            task=str(task or "deconv").strip().lower(),
            source_name=clean_source_name,
            source_header=dict(source_header or {}),
            source_data=src,
            candidate_a_label=lbl_a,
            candidate_a_data=ca,
            candidate_a_orig_data=ca_orig,
            candidate_a_header=dict(candidate_a_header if candidate_a_header is not None else (source_header or {})),
            candidate_a_meta=_sanitize_shareable_meta(candidate_a_meta),
            candidate_a_id=cid_a,
            candidate_a_provenance=_sanitize_shareable_meta(prov_a),
            candidate_b_label=lbl_b,
            candidate_b_data=cb,
            candidate_b_orig_data=cb_orig,
            candidate_b_header=dict(candidate_b_header if candidate_b_header is not None else (source_header or {})),
            candidate_b_meta=_sanitize_shareable_meta(candidate_b_meta),
            candidate_b_id=cid_b,
            candidate_b_provenance=_sanitize_shareable_meta(prov_b),
            blind=bool(blind),
            swapped=swapped,
            stf_shared=stf_shared,
            stf_strong=stf_strong,
            rig_meta=clean_rig_meta,
            metrics_a=metrics_a,
            metrics_b=metrics_b,
            disk_backed=disk_backed,
            swap_dir=swap_dir,
        )
        with self._lock:
            self._evict_if_needed(incoming_bytes=sess.nbytes)
            self._sessions[sess.session_id] = sess
            self._evict_if_needed(incoming_bytes=0)
        return sess

    def get_session(self, session_id: str) -> BlindTestSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"盲测会话不存在或已过期: {session_id}")
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            sess = self._sessions.pop(session_id, None)
            if sess is None:
                return False
            sess.close()
            return True

    def _persist_vote_atomically(self, record: dict[str, Any]) -> str | None:
        """Crash-durable atomic JSONL persistence; returns optional durability warning if post-replace dir fsync fails."""
        serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.data_dir / ".votes.lock"
        with _interprocess_file_lock(lock_path):
            valid_lines: list[str] = []
            malformed_lines: list[str] = []
            seen_sessions: set[str] = set()
            vpath = self.votes_path
            if vpath.exists():
                with vpath.open("rb") as fh:
                    for raw_bytes in fh.read().split(b"\n"):
                        stripped_b = raw_bytes.rstrip(b"\r")
                        if not stripped_b.strip():
                            continue
                        try:
                            line = stripped_b.decode("utf-8")
                            parsed = json.loads(line)
                            if not _is_valid_vote_record(parsed):
                                malformed_lines.append(line)
                                continue
                            sid = str(parsed.get("session_id") or "").strip()
                            if sid in seen_sessions:
                                malformed_lines.append(line)
                                continue
                            seen_sessions.add(sid)
                            valid_lines.append(line)
                        except Exception:
                            malformed_lines.append(stripped_b.decode("utf-8", errors="backslashreplace"))

            if str(record.get("session_id") or "") in seen_sessions:
                raise VoteConflictError("该盲测会话已有持久化投票记录，拒绝重复写入")

            if malformed_lines:
                qpath = self.quarantine_path
                with qpath.open("a", encoding="utf-8", newline="\n") as qfh:
                    for bad in malformed_lines:
                        qfh.write(bad + "\n")
                    qfh.flush()
                    os.fsync(qfh.fileno())

            tmp_path = self.data_dir / f".votes.jsonl.{uuid.uuid4().hex[:8]}.tmp"
            try:
                with tmp_path.open("w", encoding="utf-8", newline="\n") as tfh:
                    for ln in valid_lines:
                        tfh.write(ln + "\n")
                    tfh.write(serialized + "\n")
                    tfh.flush()
                    os.fsync(tfh.fileno())
                os.replace(tmp_path, vpath)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

            # Vote is now replaced on disk: reconcile post-replace directory fsync failure idempotently with explicit warning
            try:
                dir_fd = os.open(str(self.data_dir), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EROFS, errno.EPERM, errno.ENOSYS, getattr(errno, "ENOTSUP", -1)):
                    return f"投票已写入磁盘但目录同步失败（errno={exc.errno}，断电持久性未完全确认）"
            return None

    def _record_vote_locked(
        self,
        session_id: str,
        *,
        winner: str,
        failure_tags: list[str] | None = None,
        rois: list[dict[str, Any]] | None = None,
        rig_meta: dict[str, Any] | None = None,
        notes: str = "",
    ) -> tuple[dict[str, Any], BlindTestSession]:
        sess = self.get_session(session_id)
        if sess.vote_record is not None:
            raise VoteConflictError("该盲测会话已完成投票并揭盲，不能重复投票或修改结果")

        w_norm = winner.strip().lower()
        if w_norm not in VALID_WINNERS:
            raise ValueError(f"无效投票选项 {winner!r}，允许: {VALID_WINNERS}")

        merged_rig_meta = _validate_rig_meta(sess.rig_meta)
        if rig_meta is not None:
            _validate_rig_meta(rig_meta)
            merged_rig_meta.update(_validate_rig_meta({k: v for k, v in rig_meta.items() if v is not None}))

        clean_tags = sorted({t for t in (failure_tags or []) if t in VALID_FAILURE_TAGS})
        h, w = sess.source_data.shape[:2]
        clean_rois = [_sanitize_roi(r, w, h, idx) for idx, r in enumerate(rois or [])]

        if w_norm == "left":
            winner_label = sess.left_label
            winner_side_key = sess.left_key
            winner_id = sess.candidate_b_id if sess.swapped else sess.candidate_a_id
        elif w_norm == "right":
            winner_label = sess.right_label
            winner_side_key = sess.right_key
            winner_id = sess.candidate_a_id if sess.swapped else sess.candidate_b_id
        else:
            winner_label = w_norm
            winner_side_key = w_norm
            winner_id = w_norm

        rig_hash = compute_rig_hash(merged_rig_meta, sess.source_header)
        record: dict[str, Any] = {
            "vote_id": f"vote_{uuid.uuid4().hex[:10]}",
            "session_id": sess.session_id,
            "timestamp": time.time(),
            "task": sess.task,
            "source_name": _safe_basename_cross_platform(sess.source_name),
            "rig_schema": RIG_SCHEMA_VERSION,
            "rig_hash": rig_hash,
            "rig_meta": merged_rig_meta,
            "blind": sess.blind,
            "swapped": sess.swapped,
            "winner_side": w_norm,
            "winner_key": winner_side_key,
            "winner_id": winner_id,
            "winner_label": _safe_basename_cross_platform(winner_label),
            "candidate_a_id": sess.candidate_a_id,
            "candidate_b_id": sess.candidate_b_id,
            "candidate_a_label": _safe_basename_cross_platform(sess.candidate_a_label),
            "candidate_b_label": _safe_basename_cross_platform(sess.candidate_b_label),
            "candidate_a_provenance": _sanitize_shareable_meta(sess.candidate_a_provenance),
            "candidate_b_provenance": _sanitize_shareable_meta(sess.candidate_b_provenance),
            "failure_tags": clean_tags,
            "rois": clean_rois,
            "notes": _scrub_embedded_paths(str(notes or "")[:500]),
            "metrics_a": sess.metrics_a,
            "metrics_b": sess.metrics_b,
        }
        # Persist atomically BEFORE publishing vote_record in memory so failed writes keep session blinded
        durability_warning = self._persist_vote_atomically(record)
        if durability_warning:
            record["durability_warning"] = durability_warning
        sess.rig_meta = merged_rig_meta
        sess.vote_record = record
        return record, sess

    def record_vote(
        self,
        session_id: str,
        *,
        winner: str,
        failure_tags: list[str] | None = None,
        rois: list[dict[str, Any]] | None = None,
        rig_meta: dict[str, Any] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            record, _ = self._record_vote_locked(
                session_id,
                winner=winner,
                failure_tags=failure_tags,
                rois=rois,
                rig_meta=rig_meta,
                notes=notes,
            )
            return record

    def record_vote_atomic(
        self,
        session_id: str,
        *,
        winner: str,
        failure_tags: list[str] | None = None,
        rois: list[dict[str, Any]] | None = None,
        rig_meta: dict[str, Any] | None = None,
        notes: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Atomically persist vote and return (vote, session_public_summary, summary) under the manager lock."""
        with self._lock:
            record, sess = self._record_vote_locked(
                session_id,
                winner=winner,
                failure_tags=failure_tags,
                rois=rois,
                rig_meta=rig_meta,
                notes=notes,
            )
            pub = sess.public_summary()
            try:
                summary = self.summarize_votes()
            except Exception as exc:
                summary = {
                    "total_votes": 0,
                    "non_blind_votes": 0,
                    "malformed_records": 0,
                    "quarantined_records": 0,
                    "distinct_rigs": 0,
                    "tie_count": 0,
                    "both_bad_count": 0,
                    "leaderboard": [],
                    "failure_breakdown": [],
                    "retrain_ready_tags": [],
                    "retrain_threshold_rigs": 3,
                    "summary_unavailable": True,
                    "summary_warning": f"投票已提交并揭盲，但刷新全局汇总失败（{type(exc).__name__}）",
                }
            return record, pub, summary

    def summarize_votes(self) -> dict[str, Any]:
        """Aggregate blind-only win rates & independent-rig (strict rig_schema>=2, deduped session_id) counts."""
        records: list[dict[str, Any]] = []
        seen_sids: set[str] = set()
        malformed_records = 0
        quarantined_records = 0
        with self._lock:
            vpath = self.votes_path
            if vpath.exists():
                with vpath.open("rb") as fh:
                    for raw_bytes in fh.read().split(b"\n"):
                        stripped_b = raw_bytes.rstrip(b"\r")
                        if not stripped_b.strip():
                            continue
                        try:
                            line = stripped_b.decode("utf-8")
                            parsed = json.loads(line)
                            if _is_valid_vote_record(parsed):
                                sid = str(parsed["session_id"]).strip()
                                if sid in seen_sids:
                                    malformed_records += 1
                                else:
                                    seen_sids.add(sid)
                                    records.append(parsed)
                            else:
                                malformed_records += 1
                        except Exception:
                            malformed_records += 1
            qpath = self.quarantine_path
            if qpath.exists():
                with qpath.open("rb") as qfh:
                    for raw_bytes in qfh.read().split(b"\n"):
                        if raw_bytes.strip():
                            quarantined_records += 1

        model_stats: dict[str, dict[str, Any]] = {}
        tag_rigs: dict[str, set[str]] = {}
        tag_counts: dict[str, int] = {}
        both_bad_count = 0
        tie_count = 0
        blind_votes = 0
        non_blind_votes = 0
        distinct_rigs: set[str] = set()

        def _ensure_model(cid: str, display_label: str) -> dict[str, Any]:
            st = model_stats.get(cid)
            if st is None:
                st = {
                    "candidate_id": cid,
                    "label": display_label,
                    "wins": 0,
                    "losses": 0,
                    "ties": 0,
                    "both_bad": 0,
                    "total": 0,
                }
                model_stats[cid] = st
            return st

        def _effective_rig_hash(rec: dict[str, Any]) -> str:
            # Strictly require rig_schema >= RIG_SCHEMA_VERSION and valid rig_v2_<10 hex> before counting toward 3-rig gate
            schema_v = rec.get("rig_schema")
            if isinstance(schema_v, bool) or not isinstance(schema_v, int) or schema_v < RIG_SCHEMA_VERSION:
                return "rig_unspecified"
            rh = rec.get("rig_hash")
            if isinstance(rh, str) and _RIG_V2_RE.fullmatch(rh):
                return rh
            raw_rm = rec.get("rig_meta")
            if isinstance(raw_rm, dict) and raw_rm:
                recomputed = compute_rig_hash(raw_rm)
                if _RIG_V2_RE.fullmatch(recomputed):
                    return recomputed
            return "rig_unspecified"

        for rec in records:
            if rec.get("blind") is not True:
                non_blind_votes += 1
                continue
            blind_votes += 1

            rig_h = _effective_rig_hash(rec)
            distinct_rigs.add(rig_h)
            la = str(rec.get("candidate_a_label") or "Candidate A")
            lb = str(rec.get("candidate_b_label") or "Candidate B")
            cid_a = str(rec.get("candidate_a_id") or f"label:{la}")
            cid_b = str(rec.get("candidate_b_id") or f"label:{lb}")
            sa = _ensure_model(cid_a, la)
            sb = _ensure_model(cid_b, lb)
            sa["total"] += 1
            sb["total"] += 1

            wk = str(rec.get("winner_key") or "")
            if wk == "candidate_a":
                sa["wins"] += 1
                sb["losses"] += 1
            elif wk == "candidate_b":
                sb["wins"] += 1
                sa["losses"] += 1
            elif wk == "tie":
                sa["ties"] += 1
                sb["ties"] += 1
                tie_count += 1
            elif wk == "both_bad":
                sa["both_bad"] += 1
                sb["both_bad"] += 1
                both_bad_count += 1

            for tag in rec.get("failure_tags") or []:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
                tag_rigs.setdefault(tag, set()).add(rig_h)

        leaderboard = []
        for _, st in sorted(model_stats.items(), key=lambda kv: (-kv[1]["wins"], -kv[1]["total"], kv[1]["label"], kv[0])):
            tot = max(int(st["total"]), 1)
            leaderboard.append({
                **st,
                "win_rate_pct": round(100.0 * int(st["wins"]) / tot, 1),
            })

        failure_breakdown = []
        retrain_ready_tags = []
        for tag, cnt in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            rigs = sorted(tag_rigs.get(tag, set()))
            n_named_rigs = len([r for r in rigs if r.startswith("rig_v2_")])
            retrain_ready = n_named_rigs >= 3
            if retrain_ready:
                retrain_ready_tags.append(tag)
            failure_breakdown.append({
                "tag": tag,
                "count": cnt,
                "independent_rigs": n_named_rigs,
                "total_rig_buckets": len(rigs),
                "retrain_gate_met": retrain_ready,
            })

        return {
            "total_votes": blind_votes,
            "non_blind_votes": non_blind_votes,
            "malformed_records": malformed_records,
            "quarantined_records": quarantined_records,
            "distinct_rigs": len([r for r in distinct_rigs if r.startswith("rig_v2_")]),
            "tie_count": tie_count,
            "both_bad_count": both_bad_count,
            "leaderboard": leaderboard,
            "failure_breakdown": failure_breakdown,
            "retrain_ready_tags": retrain_ready_tags,
            "retrain_threshold_rigs": 3,
        }

    def export_case_pack(
        self,
        session_id: str,
        *,
        user_consent: bool,
        rois: list[dict[str, Any]] | None = None,
        include_full_frames: bool = False,
        context_pad_px: int = 64,
    ) -> dict[str, Any]:
        """Export an explicit user-authorized failure-ROI case pack (.zip) for offline diagnosis/training."""
        if not user_consent:
            raise ValueError("必须由用户明确勾选授权（user_consent=True）才能导出失败案例包")

        with self._lock:
            sess = self.get_session(session_id)
            if sess.blind and sess.vote_record is None:
                raise ValueError("匿名盲测会话需先完成投票揭盲后，才可导出含模型身份的失败案例包")
            vote_snapshot = dict(sess.vote_record) if sess.vote_record is not None else None
            if vote_snapshot is not None:
                for wk in ("durability_warning", "summary_warning"):
                    if isinstance(vote_snapshot.get(wk), str) and _looks_like_local_path(vote_snapshot[wk]):
                        vote_snapshot[wk] = "已脱敏本地存储警告"
            rig_snapshot = dict(sess.rig_meta)

        h, w = sess.source_data.shape[:2]
        if rois is None:
            raw_rois = list((vote_snapshot.get("rois") if vote_snapshot else []) or [])
        else:
            raw_rois = list(rois)

        if not raw_rois:
            cw, ch = min(w, 512), min(h, 512)
            raw_rois = [{"x": (w - cw) // 2, "y": (h - ch) // 2, "w": cw, "h": ch, "label": "Center ROI"}]

        clean_rois = [_sanitize_roi(r, w, h, idx) for idx, r in enumerate(raw_rois)]
        pad = max(0, min(256, int(context_pad_px)))

        case_id = f"case_{time.strftime('%Y%m%d_%H%M%S')}_{sess.session_id}_{uuid.uuid4().hex[:6]}"
        self.export_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.export_dir / f"{case_id}.zip"
        tmp_zip_path = self.export_dir / f".{case_id}.zip.tmp"

        padded_rois = [
            {
                "x": max(0, int(r["x"]) - pad),
                "y": max(0, int(r["y"]) - pad),
                "w": min(w, int(r["x"]) + int(r["w"]) + pad) - max(0, int(r["x"]) - pad),
                "h": min(h, int(r["y"]) + int(r["h"]) + pad) - max(0, int(r["y"]) - pad),
            }
            for r in clean_rois
        ]
        wcs_match_a = _wcs_grids_compatible(sess.source_header, sess.candidate_a_header, image_shape=(h, w), rois=padded_rois)
        wcs_match_b = _wcs_grids_compatible(sess.source_header, sess.candidate_b_header, image_shape=(h, w), rois=padded_rois)

        rig_hash = compute_rig_hash(rig_snapshot, sess.source_header)
        manifest: dict[str, Any] = {
            "schema_version": "astrolab-blindtest-case-v1",
            "case_id": case_id,
            "exported_at": time.time(),
            "user_consent": True,
            "session_id": sess.session_id,
            "task": sess.task,
            "source_name": _safe_basename_cross_platform(sess.source_name),
            "image_shape": [int(d) for d in sess.source_data.shape],
            "rig_schema": RIG_SCHEMA_VERSION,
            "rig_hash": rig_hash,
            "rig_meta": _sanitize_shareable_meta(rig_snapshot),
            "candidate_a": {
                "id": sess.candidate_a_id,
                "label": _safe_basename_cross_platform(sess.candidate_a_label),
                "provenance": _sanitize_shareable_meta(sess.candidate_a_provenance),
                "meta": _sanitize_shareable_meta(sess.candidate_a_meta),
                "metrics": sess.metrics_a,
                "wcs_grid_mismatch": not wcs_match_a,
            },
            "candidate_b": {
                "id": sess.candidate_b_id,
                "label": _safe_basename_cross_platform(sess.candidate_b_label),
                "provenance": _sanitize_shareable_meta(sess.candidate_b_provenance),
                "meta": _sanitize_shareable_meta(sess.candidate_b_meta),
                "metrics": sess.metrics_b,
                "wcs_grid_mismatch": not wcs_match_b,
            },
            "vote": _sanitize_shareable_meta(vote_snapshot) if isinstance(vote_snapshot, dict) else vote_snapshot,
            "rois": [],
            "include_full_frames": bool(include_full_frames),
        }

        try:
            with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for r in clean_rois:
                    rx, ry, rw, rh = r["x"], r["y"], r["w"], r["h"]
                    x0 = max(0, rx - pad)
                    y0 = max(0, ry - pad)
                    x1 = min(w, rx + rw + pad)
                    y1 = min(h, ry + rh + pad)
                    # Canonical server-generated ROI ID used consistently across vote, manifest, and archive members
                    roi_id = str(r["id"])
                    manifest["rois"].append({
                        "id": roi_id,
                        "label": _safe_basename_cross_platform(str(r["label"])),
                        "box_xywh": [rx, ry, rw, rh],
                        "crop_with_context_xyxy": [x0, y0, x1, y1],
                        "members": {
                            "source": f"{roi_id}_source.fits",
                            "candidate_a": f"{roi_id}_candidate_a.fits",
                            "candidate_b": f"{roi_id}_candidate_b.fits",
                            "comparison_strip": f"{roi_id}_comparison_strip.png",
                        },
                    })

                    src_crop = np.array(sess.source_data[y0:y1, x0:x1], dtype=np.float32, copy=False)
                    ca_crop_orig = np.array(sess.candidate_a_orig_data[y0:y1, x0:x1], dtype=np.float32, copy=False)
                    cb_crop_orig = np.array(sess.candidate_b_orig_data[y0:y1, x0:x1], dtype=np.float32, copy=False)

                    crop_hdr_src = _strip_pii_fits_header(
                        _update_crop_header_wcs(
                            sess.source_header,
                            before_shape=sess.source_data.shape[:2],
                            after_shape=src_crop.shape[:2],
                            x0=x0,
                            y0=y0,
                        )
                    )
                    crop_hdr_a = _strip_pii_fits_header(
                        _update_crop_header_wcs(
                            sess.candidate_a_header,
                            before_shape=sess.candidate_a_orig_data.shape[:2],
                            after_shape=ca_crop_orig.shape[:2],
                            x0=x0,
                            y0=y0,
                        )
                    )
                    crop_hdr_b = _strip_pii_fits_header(
                        _update_crop_header_wcs(
                            sess.candidate_b_header,
                            before_shape=sess.candidate_b_orig_data.shape[:2],
                            after_shape=cb_crop_orig.shape[:2],
                            x0=x0,
                            y0=y0,
                        )
                    )
                    zf.writestr(f"{roi_id}_source.fits", export_image_bytes(src_crop, crop_hdr_src, fmt="fits")[0])
                    zf.writestr(f"{roi_id}_candidate_a.fits", export_image_bytes(ca_crop_orig, crop_hdr_a, fmt="fits")[0])
                    zf.writestr(f"{roi_id}_candidate_b.fits", export_image_bytes(cb_crop_orig, crop_hdr_b, fmt="fits")[0])

                    # Render comparison strip from the EXACT same original arrays used in live preview views
                    p_src = Image.open(io.BytesIO(render_view_png(src_crop, stf_params=sess.stf_shared, stretch="shared_stf", max_dim=512)))
                    p_ca = Image.open(io.BytesIO(render_view_png(ca_crop_orig, stf_params=sess.stf_shared, stretch="shared_stf", max_dim=512)))
                    p_cb = Image.open(io.BytesIO(render_view_png(cb_crop_orig, stf_params=sess.stf_shared, stretch="shared_stf", max_dim=512)))
                    p_df = Image.open(io.BytesIO(render_diff_png(ca_crop_orig, cb_crop_orig, gain=8.0, max_dim=512, diff_mode="luminance")))
                    tw, th = p_src.size
                    strip = Image.new("RGB", (tw * 4, th + 24), (16, 20, 28))
                    draw = ImageDraw.Draw(strip)
                    safe_a_lbl = _safe_basename_cross_platform(sess.candidate_a_label)
                    safe_b_lbl = _safe_basename_cross_platform(sess.candidate_b_label)
                    for col_i, (im, title) in enumerate([
                        (p_src, "Source"),
                        (p_ca, f"A: {safe_a_lbl[:26]}"),
                        (p_cb, f"B: {safe_b_lbl[:26]}"),
                        (p_df, "Diff (A-B) x8"),
                    ]):
                        strip.paste(im, (col_i * tw, 24))
                        draw.text((col_i * tw + 6, 6), title, fill=(224, 232, 244))
                    sbuf = io.BytesIO()
                    strip.save(sbuf, format="PNG")
                    zf.writestr(f"{roi_id}_comparison_strip.png", sbuf.getvalue())

                if include_full_frames:
                    zf.writestr("full_source.fits", export_image_bytes(np.asarray(sess.source_data, dtype=np.float32), _strip_pii_fits_header(sess.source_header), fmt="fits")[0])
                    zf.writestr("full_candidate_a.fits", export_image_bytes(np.asarray(sess.candidate_a_orig_data, dtype=np.float32), _strip_pii_fits_header(sess.candidate_a_header), fmt="fits")[0])
                    zf.writestr("full_candidate_b.fits", export_image_bytes(np.asarray(sess.candidate_b_orig_data, dtype=np.float32), _strip_pii_fits_header(sess.candidate_b_header), fmt="fits")[0])

                zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
            os.replace(tmp_zip_path, zip_path)
        except Exception:
            if tmp_zip_path.exists():
                try:
                    tmp_zip_path.unlink()
                except OSError:
                    pass
            raise

        return {
            "case_id": case_id,
            "zip_path": str(zip_path),
            "size_bytes": int(zip_path.stat().st_size),
            "n_rois": len(manifest["rois"]),
            "rig_hash": rig_hash,
            "download_url": f"/api/ai/blindtest/case/{case_id}/download",
        }


blindtest_manager = BlindTestManager()
atexit.register(blindtest_manager.close_all)
