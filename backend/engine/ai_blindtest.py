"""Anonymous A/B blind-test, synchronized stretch/diff rendering, and failure-ROI case-pack engine."""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import errno
import hashlib
import io
import json
import math
import os
import re
import secrets
import shutil
import struct
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import uuid
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

from astropy.io import fits
from astropy.wcs import WCS
import cv2
import numpy as np
from PIL import Image, ImageDraw

from backend.engine.ai_onnx import estimate_psf_field_hwc
from backend.engine.image_wcs import _parse_fits_float, fits_wcs_card_value, image_wcs, replace_image_wcs, transform_image_wcs
from backend.engine.io_handler import export_image_bytes
from backend.engine.stf import apply_stf_params, compute_auto_stf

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


class VoteConflictError(ValueError):
    """Raised when a blind-test session already has a persisted vote."""


def _normalize_blindtest_array(arr: np.ndarray, *, name: str = "图像") -> np.ndarray:
    """Validate finiteness, non-empty dimensions, and supported channel layouts (stripping alpha)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0 or any(int(d) <= 0 for d in a.shape):
        raise ValueError(f"{name}尺寸为空: {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}包含非有限像素 (NaN/Inf)")
    if a.ndim == 2:
        return np.ascontiguousarray(a)
    if a.ndim == 3:
        c = int(a.shape[2])
        if c == 1:
            return np.ascontiguousarray(a[..., 0])
        if c == 3:
            return np.ascontiguousarray(a)
        if c == 4:
            return np.ascontiguousarray(a[..., :3])
        raise ValueError(f"{name}通道数不支持: {c} (仅支持 1/3/4 通道)")
    raise ValueError(f"{name}维度不支持: {a.shape}")


def _to_rgb_float(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return np.repeat(a[..., np.newaxis], 3, axis=2)
    if a.ndim == 3 and a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    if a.ndim == 3 and a.shape[2] >= 3:
        return a[..., :3]
    raise ValueError(f"无法将 shape={a.shape} 转换为 RGB 图像")


def _align_pair_shape(ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Match spatial and channel dimensionality of ``other`` to ``ref``; raise ValueError on HxW mismatch."""
    r = _normalize_blindtest_array(ref, name="基准图像")
    o = _normalize_blindtest_array(other, name="候选图像")
    if r.shape[:2] != o.shape[:2]:
        raise ValueError(f"图像分辨率不一致：基准 {r.shape[1]}x{r.shape[0]} vs 候选 {o.shape[1]}x{o.shape[0]}")
    if r.ndim == 3 and o.ndim == 2:
        return np.ascontiguousarray(np.repeat(o[..., np.newaxis], r.shape[2], axis=2))
    if r.ndim == 2 and o.ndim == 3:
        return np.ascontiguousarray((0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2]).astype(np.float32))
    return o


def _downsample_for_preview(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Downsample large arrays before STF/diff rendering to avoid 42MP float32 spikes."""
    a = np.asarray(arr, dtype=np.float32)
    if max_dim <= 0:
        return a
    h, w = a.shape[:2]
    m = max(h, w)
    if m <= max_dim:
        return a
    scale = float(max_dim) / float(m)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)


def _sanitize_roi(roi: dict[str, Any], w: int, h: int, idx: int) -> dict[str, Any]:
    """Validate and clamp a single ROI to exact half-open pixel bounds within [0, w) x [0, h)."""
    try:
        fx = float(roi["x"])
        fy = float(roi["y"])
        fw = float(roi["w"])
        fh = float(roi["h"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"ROI #{idx + 1} 坐标格式无效") from exc
    if not all(math.isfinite(v) for v in (fx, fy, fw, fh)):
        raise ValueError(f"ROI #{idx + 1} 坐标包含非有限数值")
    min_w = min(8, w)
    min_h = min(8, h)
    rw = max(min_w, min(w, int(round(fw))))
    rh = max(min_h, min(h, int(round(fh))))
    rx = max(0, min(w - rw, int(round(fx))))
    ry = max(0, min(h - rh, int(round(fy))))
    raw_lbl = str(roi.get("label") or f"ROI #{idx + 1}")
    return {
        "id": f"roi_{idx + 1:02d}",
        "x": rx,
        "y": ry,
        "w": rw,
        "h": rh,
        "label": _safe_basename_cross_platform(raw_lbl)[:80],
    }


def compute_shared_stf_params(source: np.ndarray, *, strong: bool = False) -> dict[str, list[float]]:
    """Compute a single shared STF on the alpha-stripped source image so Left, Right, and Source stretch identically."""
    clean = _normalize_blindtest_array(source, name="基准图像")
    target_bg = 0.34 if strong else 0.22
    shadows_clip = -2.2 if strong else -2.8
    return compute_auto_stf(
        clean,
        linked=True,
        target_bg=target_bg,
        shadows_clipping=shadows_clip,
    )


def compute_candidate_metrics(source: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Compute fast objective image metrics on linear float32 data (revealed after unblinding)."""
    src = _to_rgb_float(_normalize_blindtest_array(source, name="基准图像"))
    cand = _to_rgb_float(_align_pair_shape(source, candidate))
    lum_src = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
    lum_cand = 0.2126 * cand[..., 0] + 0.7152 * cand[..., 1] + 0.0722 * cand[..., 2]

    med = float(np.median(lum_cand))
    mad = float(np.median(np.abs(lum_cand - med)))
    sky_sigma = max(1.4826 * mad, 1e-8)

    src_med = float(np.median(lum_src))
    src_mad = float(np.median(np.abs(lum_src - src_med)))
    src_sigma = max(1.4826 * src_mad, 1e-6)

    diff = lum_cand - lum_src
    rms_diff = float(np.sqrt(np.mean(diff * diff)))
    neg_frac = float(np.mean(lum_cand < (src_med - 3.0 * src_sigma)))

    metrics: dict[str, Any] = {
        "sky_median": round(med, 6),
        "sky_sigma": round(sky_sigma, 6),
        "rms_diff_vs_source": round(rms_diff, 6),
        "dark_undershoot_pct": round(neg_frac * 100.0, 4),
    }
    try:
        _, psf_info = estimate_psf_field_hwc(lum_cand)
        if psf_info and int(psf_info.get("n_stars_used", 0)) >= 1:
            metrics["n_stars"] = int(psf_info["n_stars_used"])
            metrics["median_fwhm_px"] = round(float(psf_info["median_fwhm_px"]), 3)
            metrics["median_ellipticity"] = round(float(psf_info["median_ellipticity"]), 4)
            if "corner_ellipticity" in psf_info:
                metrics["corner_ellipticity"] = round(float(psf_info["corner_ellipticity"]), 4)
    except Exception:
        pass
    return metrics


def render_view_png(
    arr: np.ndarray,
    *,
    stf_params: dict[str, list[float]] | None,
    stretch: str = "shared_stf",
    max_dim: int = 1600,
) -> bytes:
    """Render a float32 image using shared STF or linear scaling into a PNG byte payload."""
    img = _downsample_for_preview(_normalize_blindtest_array(arr, name="视图图像"), max_dim)
    if stretch != "linear" and stf_params is not None:
        disp = apply_stf_params(img, stf_params)
    else:
        disp = np.clip(img, 0.0, 1.0)
    rgb = _to_rgb_float(disp)
    u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def render_diff_png(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    gain: float = 8.0,
    max_dim: int = 1600,
    diff_mode: str = "luminance",
) -> bytes:
    """Render a signed residual map ``(A - B) * gain``.

    - ``luminance``: strict diverging signed luminance palette (cyan = A > B, amber = B > A, slate = equal).
    - ``chromatic``: amplified signed RGB residual centered at 0.5 for per-channel color-shift inspection.
    """
    a_full = _normalize_blindtest_array(img_a, name="差分图 A")
    b_full = _normalize_blindtest_array(img_b, name="差分图 B")
    if a_full.shape[:2] != b_full.shape[:2]:
        raise ValueError(f"图像分辨率不一致：基准 {a_full.shape[1]}x{a_full.shape[0]} vs 候选 {b_full.shape[1]}x{b_full.shape[0]}")
    a = _to_rgb_float(_downsample_for_preview(a_full, max_dim))
    b = _to_rgb_float(_downsample_for_preview(b_full, max_dim))
    eff_gain = float(np.clip(gain, 0.5, 50.0))
    diff = (a - b) * eff_gain

    mode_low = (diff_mode or "luminance").strip().lower()
    if mode_low == "chromatic":
        out = np.clip(0.5 + diff, 0.0, 1.0).astype(np.float32)
    else:
        # Strict signed luminance diverging palette with a hue-neutral dark gray base (#1c1c1c):
        # Zero bluish dead-zone and zero contradictory RGB channel bleed:
        # Neutral (#1c1c1c) -> cyan (#24d4f5) when A > B, amber (#f59e24) when B > A.
        lum_d = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
        pos = np.clip(lum_d, 0.0, 1.0)
        neg = np.clip(-lum_d, 0.0, 1.0)
        base = 0.11
        out = np.empty_like(a, dtype=np.float32)
        out[..., 0] = np.clip(base + pos * (0.14 - base) + neg * (0.96 - base), 0.0, 1.0)
        out[..., 1] = np.clip(base + pos * (0.83 - base) + neg * (0.62 - base), 0.0, 1.0)
        out[..., 2] = np.clip(base + pos * (0.96 - base) + neg * (0.14 - base), 0.0, 1.0)

    u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def compute_rig_hash(rig_meta: dict[str, Any] | None, header: Mapping[str, Any] | None = None) -> str:
    """Compute a v2 hardware rig hash requiring BOTH non-empty string telescope and camera."""
    rm = rig_meta if isinstance(rig_meta, dict) else {}
    hdr = header if isinstance(header, Mapping) else {}
    raw_t = rm.get("telescope") if isinstance(rm.get("telescope"), str) else (hdr.get("TELESCOP") if isinstance(hdr.get("TELESCOP"), str) else "")
    raw_c = rm.get("camera") if isinstance(rm.get("camera"), str) else (hdr.get("INSTRUME") if isinstance(hdr.get("INSTRUME"), str) else "")
    telescope = raw_t.strip().lower()
    camera = raw_c.strip().lower()
    if not telescope or not camera:
        return "rig_unspecified"
    key = f"{telescope}|{camera}"
    return "rig_v2_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]


def _content_fingerprint(arr: np.ndarray) -> str:
    """Fast deterministic content digest of float32 pixel buffer for workspace document identity."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    h = hashlib.blake2b(digest_size=8)
    h.update(str(a.shape).encode("ascii"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def compute_candidate_identity(
    label: str,
    meta: dict[str, Any] | None,
    *,
    data: np.ndarray | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a stable candidate ID & compact provenance dict with exact IEEE-754 float32 cond encoding and content identity."""
    m = _sanitize_shareable_meta(meta)
    src_type = str(m.get("source_type") or "unknown")
    if src_type == "openastroai_profile":
        profile = str(m.get("profile") or "")
        model_name = str(m.get("model_name") or "")
        sha = str(m.get("model_sha256") or "")[:12]
        cond = m.get("cond_vec")
        if isinstance(cond, (list, tuple)):
            cond_f32: list[float] | None = [0.0 if float(np.float32(v)) == 0.0 else float(np.float32(v)) for v in cond]
            cond_key = ",".join(struct.pack("!f", v).hex() for v in cond_f32)
        else:
            cond_f32 = None
            cond_key = ""
        cid = f"openastroai:{profile}:{model_name}:{sha}:{cond_key}"
        prov = {
            "source_type": src_type,
            "profile": profile,
            "engine": m.get("engine"),
            "model_name": model_name,
            "model_sha256": m.get("model_sha256"),
            "cond_vec": cond_f32,
            "rgb_mode": m.get("rgb_mode"),
        }
        return cid, prov
    if src_type == "workspace_doc":
        doc_id = str(m.get("doc_id") or "")
        doc_name = str(m.get("doc_name") or label)
        doc_rev = m.get("doc_revision")
        content_hash = str(m.get("content_hash") or (_content_fingerprint(data) if data is not None else ""))
        rev_part = f":r{doc_rev}" if doc_rev is not None else ""
        hash_part = f":{content_hash}" if content_hash else ""
        cid = f"doc:{doc_id}{rev_part}{hash_part}" if doc_id else f"doc:{doc_name}{hash_part}"
        prov = {
            "source_type": src_type,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "doc_revision": doc_rev,
            "content_hash": content_hash or None,
        }
        return cid, prov
    content_hash = _content_fingerprint(data) if data is not None else ""
    cid = f"{src_type}:{label.strip() or 'unnamed'}" + (f":{content_hash}" if content_hash else "")
    return cid, {"source_type": src_type, "content_hash": content_hash or None}


def _update_crop_header_wcs(
    source_header: dict[str, Any],
    *,
    before_shape: tuple[int, ...],
    after_shape: tuple[int, ...],
    x0: int,
    y0: int,
) -> dict[str, Any]:
    """Translate FITS WCS cards for a crop origin (x0, y0) using image_wcs/replace_image_wcs cleanly."""
    base_hdr = dict(source_header or {})
    wcs_only = image_wcs(base_hdr)
    if not wcs_only:
        return base_hdr
    updated = transform_image_wcs(
        wcs_only,
        before=before_shape,
        after=after_shape,
        meta={"pixel_transform": [[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]]},
    )
    if updated:
        return replace_image_wcs(base_hdr, updated)
    # Handle scale-only headers (PIXSCALE + FOV_ARCM without full celestial axes) cleanly (including Fortran 'D' notation)
    has_celestial = any(k not in ("PIXSCALE", "FOV_ARCM") for k in wcs_only)
    if not has_celestial and "PIXSCALE" in wcs_only:
        try:
            scale = _parse_fits_float(wcs_only["PIXSCALE"])
            if math.isfinite(scale) and scale > 0.0:
                scale_only: dict[str, Any] = {"PIXSCALE": scale}
                if "FOV_ARCM" in wcs_only:
                    scale_only["FOV_ARCM"] = f"{after_shape[1] * scale / 60.0:.2f}x{after_shape[0] * scale / 60.0:.2f}"
                return replace_image_wcs(base_hdr, scale_only)
        except (TypeError, ValueError):
            pass
    return replace_image_wcs(base_hdr, {})


# Strict scientific allowlist for shareable anonymized FITS headers (fail-closed privacy: all unknown/site/observer/GPS/email/path cards are excluded by default) (R18-P1-03)
_SAFE_SHAREABLE_FITS_KEYS = frozenset({
    # Structural & pixel format
    "SIMPLE", "BITPIX", "NAXIS", "EXTEND", "BUNIT", "BZERO", "BSCALE", "DATAMIN", "DATAMAX",
    "FORMAT", "SAMPLEFMT", "RAW_MODE", "BAYERPAT", "XBAYROFF", "YBAYROFF", "ROWORDER", "COLORTYP", "DEBAYER",
    # Target & observation timing
    "OBJECT", "OBJCTRA", "OBJCTDEC", "RA", "DEC", "OBJCTALT", "OBJCTAZ", "AIRMASS",
    "DATE-OBS", "MJD-OBS", "JD-OBS", "JD", "HJD", "BJD", "EPOCH",
    "EXPTIME", "EXPOSURE", "EXP", "TOTEXP", "LIVETIME", "STACKCNT", "NCOMBINE",
    "IMAGETYP", "FRAMETYP", "OBSMODE", "OBSTYPE",
    # Optics, filter & camera rig class (non-identifying)
    "TELESCOP", "INSTRUME", "CAMERA", "DETECTOR", "LENS", "FILTER", "FILTERS",
    "FOCALLEN", "FOCAL35", "FOCRATIO", "FOCALRAT", "APTDIA", "APERTURE",
    "XPIXSZ", "YPIXSZ", "PIXSIZE1", "PIXSIZE2", "XBINNING", "YBINNING", "BINNING",
    "GAIN", "EGAIN", "OFFSET", "ISOSPEED", "ISO", "READNOIS", "CCD-TEMP", "SET-TEMP", "TEMPERAT",
    "CAMWB", "EXPSHUT", "EXIF_SCALE", "MAKE", "MODEL",
    # Photometry & blind-test metadata
    "PEDESTAL", "SKYBG", "FWHM", "HFR", "ECCENT", "SNR", "CALSTAT",
    "SPCC_R", "SPCC_G", "SPCC_B", "SPCC_BG", "SPFC_R", "SPFC_G", "SPFC_B", "SPFC_BG",
    "ASTROLAB", "BLIND_ID", "CASE_ID", "WCS_MIS", "ROI_X", "ROI_Y", "ROI_W", "ROI_H",
})
_NAXIS_NUM_RE = re.compile(r"^NAXIS[1-9]\d*$")
# Strict standard celestial WCS allowlist (no arbitrary dotted DP1.*/DQ1.* lookup suffixes that could carry PII like DP1.USER/DP1.SITE) (R20-P1-04)
_SAFE_WCS_KEY_RE = re.compile(
    r"^(?:"
    r"(?:WCSAXES|WCSNAME|CTYPE\d+|CUNIT\d+|CRPIX\d+|CRVAL\d+|CDELT\d+|CROTA\d+|"
    r"(?:CD|PC|PV|PS)\d+_\d+|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX)[A-Z]?"
    r"|(?:A|B|AP|BP)_(?:ORDER|DMAX|\d+_\d+)"
    r"|PIXSCALE|FOV_ARCM"
    r")$"
)
_UNI_DOMAIN_CHAR = r"(?:[A-Za-z0-9-]|[^\x00-\x7f\s\W_]|[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f])"
_UNI_WORD_CHAR = r"(?:[A-Za-z0-9]|[^\x00-\x7f\s\W_]|[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f])"
_DOMAIN_AND_TLD_RE = (
    r"(?:"
    + _UNI_DOMAIN_CHAR + r"+(?:\." + _UNI_DOMAIN_CHAR + r"+)*\."
    + r"(?:"
    + r"[Xx][Nn]--[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?![A-Za-z0-9-])"
    + r"|[A-Za-z]{2,}(?![A-Za-z0-9])"
    + r"|[^\x00-\x7f\s\W_]{2,}(?![A-Za-z0-9-])"
    + r")"
    + r"|\[(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[Ii][Pp][Vv]6:[0-9A-Fa-f:.]+)\]"
    + r")"
)
# RFC 5322 quoted-string local-part matcher (allows spaces, embedded '@', and escaped quotes, e.g. '"Alice Smith"@example.org', '"alice@lab"@example.org') (R24-P1-02, R25-P1-01)
_QUOTED_EMAIL_RE = re.compile(r'"(?:[^"\\\r\n]|\\.){1,128}"@' + _DOMAIN_AND_TLD_RE)
# Primary ASCII RFC 5322 local-part email matcher (full atext '!#$%&*+=?^_`{|}~-' + internal/trailing apostrophe, preserving single-quoted wrappers like "'alice!@example.org'" & "'alice'@example.org'") (R19-P1-03..R30-P1-03)
_EMAIL_ATEXT_NOQ = r"[A-Za-z0-9.!#$%&*+=?^_`{|}~-]"
_EMAIL_ATEXT_ALL = r"[A-Za-z0-9.!#$%&'*+=?^_`{|}~-]"
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9.!#$%&*+=?^_`{|}~-])"
    + _EMAIL_ATEXT_NOQ + _EMAIL_ATEXT_ALL + r"*@" + _DOMAIN_AND_TLD_RE
)
# Secondary Unicode/EAI local-part email matcher (catches RFC 6531 mailboxes like "张三@example.org" or "张三@例子.中国") (R23-P1-02)
_UNI_LOCAL_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[^\s@<>\"'()\[\]{},;:!?。，；：！？]+@" + _DOMAIN_AND_TLD_RE
)
_PCT_TOKEN_RE = re.compile(r"[^\s'\"<>()\[\]{}&=;]*%[0-9A-Fa-f]{2}[^\s'\"<>()\[\]{}&=;]*")


def _has_email(val: str) -> bool:
    if "@" not in val:
        return False
    if _QUOTED_EMAIL_RE.search(val) or _EMAIL_RE.search(val) or _UNI_LOCAL_EMAIL_RE.search(val):
        return True
    nfc = unicodedata.normalize("NFC", val)
    if nfc != val:
        return bool(_QUOTED_EMAIL_RE.search(nfc) or _EMAIL_RE.search(nfc) or _UNI_LOCAL_EMAIL_RE.search(nfc))
    return False


def _redact_emails(val: str) -> str:
    if "@" not in val:
        return val
    out = unicodedata.normalize("NFC", val) if any(unicodedata.combining(ch) for ch in val) else val
    out = _QUOTED_EMAIL_RE.sub("[redacted]", out)
    if "@" in out:
        out = _EMAIL_RE.sub("[redacted]", out)
    if "@" in out:
        out = _UNI_LOCAL_EMAIL_RE.sub("[redacted]", out)
    return out


def _is_safe_shareable_fits_key(ku: str) -> bool:
    """Return True only for exact standard scientific/optical/exposure/WCS FITS keywords safe for anonymous case-pack export (R18-P1-03, R19-P1-03, R20-P1-04)."""
    if ku in _SAFE_SHAREABLE_FITS_KEYS:
        return True
    if _SAFE_WCS_KEY_RE.fullmatch(ku) or _NAXIS_NUM_RE.fullmatch(ku):
        return True
    return False


_FILE_EXT_PAT = (
    r"\.(?:fits|fit|fts|xisf|astrolab|tiff|tif|png|jpg|jpeg|webp|bmp|heic|svg|json|csv|tsv|txt|zip|tar|gz|7z|onnx"
    r"|raw|dng|arw|srf|sr2|nef|nrw|cr2|cr3|crw|orf|rw2|rwl|pef|srw|raf|3fr|fff|iiq|erf|mrw|dcr|kdc|mef|mos|x3f|gpr"
    r"|ser|wcs|npy|npz|h5|hdf5|pt|pth|ckpt|safetensors"
    r"|py|js|md|log|pdf|xml|yaml|yml|toml|ini|cfg|db|sqlite|html|htm|bin|dat)"
)
_PATH_WORD_RE = r"[^\s/\\'\"<>|\r\n]+(?:'[^\s/\\'\"<>|\r\n]+)*"
_DIR_SINGLE_SEG_RE = r"[^\s/\\\"<>|\r\n]+[/\\]+"
_DIR_WORD_ANY_RE = r"'?[^\s/\\'\"<>|\r\n]+(?:'[^\s/\\'\"<>|\r\n]*)*"
_FIRST_DIR_SEG_RE = (
    r"(?:" + _DIR_SINGLE_SEG_RE
    + r"|" + _DIR_WORD_ANY_RE + r"(?:[ \t\u00a0\u3000]+" + _DIR_WORD_ANY_RE + r"){1,12}[/\\]+)"
)
_CONT_DIR_FIRST_WORD_RE = (
    r"(?:(?!" + _DIR_WORD_ANY_RE + _FILE_EXT_PAT + r"'?[ \t\u00a0\u3000]+(?:and|or|vs|with|to|from|in|on|at|for|by)\b)"
    + _DIR_WORD_ANY_RE + r")"
)
_DIR_SEG_RE = (
    r"(?:" + _DIR_SINGLE_SEG_RE
    + r"|" + _CONT_DIR_FIRST_WORD_RE + r"(?:[ \t\u00a0\u3000]+" + _DIR_WORD_ANY_RE + r"){1,12}[/\\]+)"
)
_LAST_SEG_RE = _PATH_WORD_RE
_KNOWN_ROOT_SEG_RE = r"(?:Users|home|Volumes|mnt|media|private|var|tmp|opt|srv|etc|root|Library|Applications|Desktop|Documents|Downloads|data|work|scratch|projects?|storage|datasets?|backup|archive|shared|exports?)"
_CLI_OR_DELIM_LB = r"(?:(?<![A-Za-z0-9_.\u4e00-\u9fff/])|(?<=-[A-Za-z]))"
_ANGLE_FILE_URI_RE = re.compile(r"<(file:/+[^<>\r\n]+)>", re.IGNORECASE)
_DQUOTED_FILE_URI_RE = re.compile(r'"(file:/+[^"\r\n]+)"', re.IGNORECASE)
_SQUOTED_FILE_URI_RE = re.compile(
    r"'(file:/+(?:[^'\r\n]|'(?=[\w/\\])|'(?=[ \t]+[^'/\r\n]*[^\s'/\r\n][/\\]))+)'",
    re.IGNORECASE,
)
_FILE_URI_RE = re.compile(r"file:/+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_WIN_PATH_RE = re.compile(_CLI_OR_DELIM_LB + r"[A-Za-z]:[\\/]+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_UNC_PATH_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:\\\\|//)[A-Za-z0-9._-]+[/\\]+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_TILDE_PATH_RE = re.compile(_CLI_OR_DELIM_LB + r"~[/\\]+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_POSIX_PATH_RE = re.compile(
    r"(?:"
    + _CLI_OR_DELIM_LB + r"/+" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*" + _LAST_SEG_RE
    + r"|" + _CLI_OR_DELIM_LB + r"/+" + _KNOWN_ROOT_SEG_RE + r"\b(?:" + _PATH_WORD_RE + r")?"
    r")",
    re.IGNORECASE,
)
# Strictly linear-time O(N) backward-anchored scanner for multi-segment relative file paths (2+ '/' or '\' ending in .ext) covering numeric-leading extensions (.3fr, .7z), directory dots (Bob.v2/), long spaced filenames, 'vs' inside filenames, adjacent/spaced commas ('Smith,Jane/', 'M42, L.fits'), ISO-8601 timestamps ('2026-02-01T00:23:00Z/'), parens & brackets, apostrophes, and CJK spaces while sparing benign labels ('窄带/单通道', 'L/R/G/B', 'Ha/OIII vs bob/b.fits') (R25-P1-02..R31-P1-03)
_REL_EXT_RE = re.compile(r"\.(?:[A-Za-z][A-Za-z0-9]{1,10}|[0-9]{1,2}[A-Za-z][A-Za-z0-9]{0,8})\b")
_REL_HARD_STOP_CHARS = frozenset('"<>\r\n')


def _find_relative_file_path_spans(text: str) -> list[tuple[int, int, int]]:
    """Return non-overlapping (start, last_slash, end) spans for relative multi-segment file paths in strictly O(N) time (R29-P1-02, R31-P1-03)."""
    if (text.count("/") + text.count("\\")) < 2 or "." not in text:
        return []
    spans: list[tuple[int, int, int]] = []
    min_bound = 0
    for m in _REL_EXT_RE.finditer(text):
        ext_start, ext_end = m.start(), m.end()
        if ext_start < min_bound:
            continue
        if ext_end < len(text) and text[ext_end] in "/\\":
            continue
        limit = max(min_bound, ext_start - 512)
        i = ext_start - 1
        last_slash = -1
        slashes: list[int] = []
        paren_depth = 0
        brack_depth = 0
        cur_seg_words = 0
        word_buf: list[str] = []
        best_start = -1
        while i >= limit:
            ch = text[i]
            if ch in _REL_HARD_STOP_CHARS:
                break
            if ch == ")":
                paren_depth += 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch == "(":
                if paren_depth == 0:
                    break
                paren_depth -= 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch == "]":
                brack_depth += 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch == "[":
                if brack_depth == 0:
                    break
                brack_depth -= 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch in ":;":
                # Always stop at URI/drive prefixes ('://', 'C:/'); once 2+ slashes are already captured
                # (outside ISO HH:MM:SS digits), stop at outer 'note; raw/...' / 'note: raw/...' / 'path:raw/...'
                # prefixes (no parent slash left of ':'/';'), while allowing ':' and ';' (with or without
                # trailing space) inside filenames ('M42; Ha.fits', 'M42: Ha.fits') and directory segments
                # ('raw/Alice; Bob/M42.fits', 'raw/Alice; Bob/sub/M42.fits') (R33-P1-03, R34-P1-02).
                if ch == ":" and i + 1 < ext_start and text[i + 1] in "/\\":
                    break
                is_iso_digit = ch == ":" and i > 0 and i + 1 < ext_start and text[i - 1].isdigit() and text[i + 1].isdigit()
                if len(slashes) >= 2 and not is_iso_digit:
                    j = i - 1
                    has_parent_sep = False
                    while j >= limit and text[j] not in " \t\u00a0\u3000\"<>\r\n":
                        if text[j] in "/\\":
                            has_parent_sep = True
                            break
                        j -= 1
                    if not has_parent_sep:
                        break
                word_buf.append(ch)
                i -= 1
                continue
            if ch in "/\\":
                if paren_depth != 0 or brack_depth != 0:
                    break
                # Collapse repeated path separators inside relative paths (e.g. 'raw/Alice//M42.fits'),
                # while stopping at leading UNC '//server' or URI 'http://' prefixes (R32-P1-03).
                run_start = i
                while run_start > limit and text[run_start - 1] == ch:
                    run_start -= 1
                if run_start < i:
                    if run_start == 0 or text[run_start - 1] in ' \t\u00a0\u3000:\'"([<;':
                        break
                if last_slash == -1:
                    if i + 1 >= ext_start:
                        break
                    last_slash = i
                slashes.append(run_start)
                cur_seg_words = 0
                word_buf.clear()
                i = run_start - 1
                continue
            if ch in " \t\u00a0\u3000":
                if paren_depth != 0 or brack_depth != 0:
                    word_buf.append(ch)
                    i -= 1
                    continue
                word_str = "".join(reversed(word_buf)).strip(",'")
                if slashes:
                    if len(slashes) >= 2 and cur_seg_words == 0 and word_str:
                        cand = i + 1
                        while cand < slashes[-1] and text[cand] in "'\"([":
                            cand += 1
                        if cand < slashes[-1]:
                            best_start = cand
                    if cur_seg_words >= 12:
                        break
                    cur_seg_words += 1
                    word_buf.clear()
                    i -= 1
                    continue
                if cur_seg_words >= 12:
                    break
                cur_seg_words += 1
                word_buf.clear()
                i -= 1
                continue
            word_buf.append(ch)
            i -= 1

        if len(slashes) >= 2 and last_slash != -1 and paren_depth == 0 and brack_depth == 0:
            if cur_seg_words == 0 and word_buf:
                cand = i + 1
                while cand < slashes[-1] and text[cand] in "'\"([":
                    cand += 1
                if cand < slashes[-1]:
                    best_start = cand
            if best_start != -1 and best_start < slashes[-1]:
                if best_start == 0 or text[best_start - 1] not in "/\\":
                    spans.append((best_start, last_slash, ext_end))
                    min_bound = ext_end
    return spans


def _has_relative_file_path(text: str) -> bool:
    return bool(_find_relative_file_path_spans(text))


def _scrub_relative_file_paths(text: str) -> str:
    spans = _find_relative_file_path_spans(text)
    if not spans:
        return text
    out: list[str] = []
    pos = 0
    for start, last_slash, end in spans:
        out.append(text[pos:start])
        out.append(text[last_slash + 1 : end])
        pos = end
    out.append(text[pos:])
    return "".join(out)
# Fallback matcher for CJK/underscore-prefixed nested paths without a known file extension (e.g. '拍摄路径/data/alice/obs' or '拍摄路径/资料/张三/天文') (R24-P1-03, R25-P1-02)
_POSIX_NESTED_PATH_RE = re.compile(
    r"(?:"
    + r"(?<![A-Za-z0-9./])/+" + _KNOWN_ROOT_SEG_RE + r"[/\\]+(?:" + _DIR_SEG_RE + r")*" + _LAST_SEG_RE
    + r"|(?<![A-Za-z0-9./])/+(?:[^\s/\\'\"<>|\r\n:]+/){2,}" + _LAST_SEG_RE
    + r")",
    re.IGNORECASE,
)
_HTTP_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_SAFE_SLASH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_/])(?:[Ff]/\d+(?:\.\d+)?|\d{4}/\d{1,2}/\d{1,2})\b"
)


_URL_KNOWN_ROOT_RE = re.compile(
    r"(?:^|/)" + _KNOWN_ROOT_SEG_RE + r"(?:/|$)|[A-Za-z]:[\\/]|file:/+|~[/\\]",
    re.IGNORECASE,
)


def _unquote_twice(val: str) -> str:
    cur = val
    for _ in range(2):
        if "%" not in cur:
            break
        nxt = urllib.parse.unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _looks_like_local_path_no_http(val: str) -> bool:
    s = val.strip()
    if not s:
        return False
    if bool(re.match(r"^file:/+", s, re.IGNORECASE)):
        return True
    if s.startswith(("/", "~/", "~\\", "\\\\", "//")) or bool(re.match(r"^[A-Za-z]:[\\/]", s)):
        return True
    if "\\" in s and len(s) >= 3:
        return True
    masked = _SAFE_SLASH_TOKEN_RE.sub("__SAFE__", s)
    return any(
        rx.search(masked)
        for rx in (
            _ANGLE_FILE_URI_RE,
            _DQUOTED_FILE_URI_RE,
            _SQUOTED_FILE_URI_RE,
            _FILE_URI_RE,
            _WIN_PATH_RE,
            _UNC_PATH_RE,
            _TILDE_PATH_RE,
            _POSIX_PATH_RE,
            _POSIX_NESTED_PATH_RE,
        )
    ) or _has_relative_file_path(masked)


def _url_has_sensitive_payload(url: str) -> bool:
    """Return True when an HTTP/HTTPS URL embeds credentials, emails (raw/Unicode/percent-encoded), or local filesystem paths (R22-P1-07, R23-P1-02)."""
    dec_full = _unquote_twice(url)
    if _has_email(url) or _has_email(dec_full):
        return True
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return True
    if "@" in _unquote_twice(parsed.netloc):
        return True
    if _URL_KNOWN_ROOT_RE.search(_unquote_twice(parsed.path)):
        return True
    if parsed.query:
        for part in parsed.query.split("&"):
            _, sep, qv = part.partition("=")
            target = _unquote_twice(qv if sep else part)
            if _has_email(target) or _looks_like_local_path_no_http(target):
                return True
    if parsed.fragment:
        frag_dec = _unquote_twice(parsed.fragment)
        if _has_email(frag_dec) or _looks_like_local_path_no_http(frag_dec):
            return True
    return False


def _scrub_http_url(url: str) -> str:
    """Scrub embedded emails, userinfo, and local filesystem paths inside HTTP/HTTPS URL components while preserving public URLs (R22-P1-07, R23-P1-02)."""
    if not _url_has_sensitive_payload(url):
        return url
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return "[redacted]"
    netloc = parsed.netloc
    dec_netloc = _unquote_twice(netloc)
    if "@" in dec_netloc:
        _, host_part = dec_netloc.rsplit("@", 1)
        netloc = f"[redacted]@{host_part}" if host_part else "[redacted]"
    path = parsed.path
    dec_path = _unquote_twice(path)
    if _has_email(dec_path) or _URL_KNOWN_ROOT_RE.search(dec_path):
        scrubbed_p = _scrub_embedded_paths(dec_path)
        path = scrubbed_p if scrubbed_p.startswith("/") else f"/{scrubbed_p}"
    query = parsed.query
    if query:
        new_parts: list[str] = []
        for part in query.split("&"):
            if "=" in part:
                qk, qv = part.split("=", 1)
                qk_dec = _unquote_twice(qk)
                if _has_email(qk_dec):
                    qk = _redact_emails(qk_dec)
                qv_dec = _unquote_twice(qv)
                if _has_email(qv_dec) or _looks_like_local_path_no_http(qv_dec):
                    qv = _scrub_embedded_paths(qv_dec)
                new_parts.append(f"{qk}={qv}")
            else:
                p_dec = _unquote_twice(part)
                if _has_email(p_dec) or _looks_like_local_path_no_http(p_dec):
                    part = _scrub_embedded_paths(p_dec)
                new_parts.append(part)
        query = "&".join(new_parts)
    fragment = parsed.fragment
    if fragment:
        frag_dec = _unquote_twice(fragment)
        if _has_email(frag_dec) or _looks_like_local_path_no_http(frag_dec):
            fragment = _scrub_embedded_paths(frag_dec)
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, query, fragment))


def _scrub_pct_tokens(val: str) -> str:
    """Scrub percent-encoded emails (incl. Unicode mailboxes like %E5%BC%A0%E4%B8%89%40example.org) or encoded local paths outside URLs (R22-P1-07, R23-P1-02)."""
    if "%" not in val:
        return val

    def _repl(match: re.Match[str]) -> str:
        raw_tok = match.group(0)
        dec = _unquote_twice(raw_tok)
        if dec == raw_tok:
            return raw_tok
        if _has_email(dec):
            return _redact_emails(dec)
        if _looks_like_local_path_no_http(dec):
            return _scrub_embedded_paths(dec)
        return raw_tok

    return _PCT_TOKEN_RE.sub(_repl, val)


def _looks_like_local_path(val: str) -> bool:
    s = val.strip()
    if not s:
        return False
    if bool(re.match(r"^file:/+", s, re.IGNORECASE)):
        return True
    if s.startswith(("/", "~/", "~\\", "\\\\", "//")) or bool(re.match(r"^[A-Za-z]:[\\/]", s)):
        return True
    if "\\" in s and len(s) >= 3:
        return True
    # Detect raw, CJK-adjacent, Unicode-mailbox, or percent-encoded emails BEFORE masking URLs (R21-P1-04, R22-P1-07, R23-P1-02)
    if _has_email(s):
        return True
    if "%" in s:
        dec = _unquote_twice(s)
        if _has_email(dec) or _looks_like_local_path_no_http(_HTTP_URL_RE.sub("", dec)):
            return True
    # Also inspect HTTP/HTTPS URLs for embedded emails, credentials, or local filesystem paths in queries/fragments/paths (R22-P1-07)
    for m in _HTTP_URL_RE.finditer(s):
        if _url_has_sensitive_payload(m.group(0)):
            return True
    masked = _SAFE_SLASH_TOKEN_RE.sub("__SAFE__", _HTTP_URL_RE.sub("", s))
    return any(
        rx.search(masked)
        for rx in (
            _ANGLE_FILE_URI_RE,
            _DQUOTED_FILE_URI_RE,
            _SQUOTED_FILE_URI_RE,
            _FILE_URI_RE,
            _WIN_PATH_RE,
            _UNC_PATH_RE,
            _TILDE_PATH_RE,
            _POSIX_PATH_RE,
            _POSIX_NESTED_PATH_RE,
        )
    ) or _has_relative_file_path(masked)


def _strip_pii_fits_header(hdr: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only allowlisted scientific/optical/exposure/WCS FITS cards and reject any value containing local paths or emails (R18-P1-03, R20-P1-04)."""
    raw = dict(hdr or {})
    out: dict[str, Any] = {}
    for k, v in raw.items():
        ku = str(k).strip().upper()
        if not _is_safe_shareable_fits_key(ku):
            continue
        if isinstance(v, str) and _looks_like_local_path(v):
            continue
        if isinstance(v, (list, tuple)):
            kept = [item for item in v if not (isinstance(item, str) and _looks_like_local_path(item))]
            if kept:
                out[k] = kept
            continue
        out[k] = v
    return out


def _basename_from_raw_path(raw_p: str) -> str:
    # Preserve unbalanced trailing punctuation (e.g. closing ')' or ',') from surrounding prose while keeping balanced parens in filenames
    trail = ""
    while raw_p and raw_p[-1] in ",;)]}":
        ch = raw_p[-1]
        pair = {")": "(", "]": "[", "}": "{"}.get(ch)
        if pair and raw_p.count(pair) >= raw_p.count(ch):
            break
        trail = ch + trail
        raw_p = raw_p[:-1]
    cleaned = re.sub(r"^file:/+", "", raw_p, flags=re.IGNORECASE) if raw_p.lower().startswith("file:/") else raw_p
    parts = [p for p in re.split(r"[/\\]+", cleaned) if p]
    return (parts[-1] if parts else raw_p) + trail


def _safe_basename_cross_platform(val: str) -> str:
    """Strip file:// URIs, POSIX, Windows drive, and UNC path prefixes (including spaces/parens in directories) and emails regardless of host OS."""
    s = val.strip()
    if not s:
        return s
    if (
        (
            bool(re.match(r"^file:/+", s, re.IGNORECASE))
            or s.startswith(("/", "~/", "~\\", "\\\\", "//"))
            or bool(re.match(r"^[A-Za-z]:[\\/]", s))
        )
        and not any(ch in s for ch in "<>\"'@")
        and not any(ch.isspace() for ch in s)
    ):
        return _basename_from_raw_path(s)
    if _looks_like_local_path(s) or "\\" in s:
        return _scrub_embedded_paths(s)
    return _scrub_pct_tokens(_redact_emails(s))


def _scrub_embedded_paths(val: str) -> str:
    """Replace embedded file://, POSIX, Windows, and UNC filesystem paths (incl. parens, angle brackets, arrows, spaces & URL queries) and emails with safe tokens."""
    if not val or not _looks_like_local_path(val):
        return _scrub_pct_tokens(_redact_emails(val)) if val else val
    s = val.strip()
    if (
        (
            bool(re.match(r"^file:/+", s, re.IGNORECASE))
            or s.startswith(("/", "~/", "~\\", "\\\\", "//"))
            or bool(re.match(r"^[A-Za-z]:[\\/]", s))
        )
        and not any(ch in s for ch in "<>\"'@%")
        and not any(ch.isspace() for ch in s)
    ):
        return _basename_from_raw_path(s)

    protected: list[str] = []

    def _save_url_token(match: re.Match[str]) -> str:
        tok = _scrub_http_url(match.group(0))
        protected.append(tok)
        return f"__ASTROLAB_SAFE_TOK_{len(protected) - 1}__"

    def _save_token(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"__ASTROLAB_SAFE_TOK_{len(protected) - 1}__"

    cleaned = _HTTP_URL_RE.sub(_save_url_token, val)
    cleaned = _SAFE_SLASH_TOKEN_RE.sub(_save_token, cleaned)
    cleaned = _ANGLE_FILE_URI_RE.sub(lambda m: f"<{_basename_from_raw_path(m.group(1))}>", cleaned)
    cleaned = _DQUOTED_FILE_URI_RE.sub(lambda m: f'"{_basename_from_raw_path(m.group(1))}"', cleaned)
    cleaned = _SQUOTED_FILE_URI_RE.sub(lambda m: f"'{_basename_from_raw_path(m.group(1))}'", cleaned)
    cleaned = _FILE_URI_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _WIN_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _UNC_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _TILDE_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _POSIX_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _scrub_relative_file_paths(cleaned)
    cleaned = _POSIX_NESTED_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _redact_emails(cleaned)
    cleaned = _scrub_pct_tokens(cleaned)
    if "\\" in cleaned:
        cleaned = re.sub(
            r"(?:[A-Za-z]:)?(?:" + _PATH_WORD_RE + r"(?:[ \t]+" + _PATH_WORD_RE + r"){0,12})?\\[^\s'\"<>|\r\n]+",
            lambda m: _basename_from_raw_path(m.group(0)),
            cleaned,
        )
    for idx, tok in enumerate(protected):
        cleaned = cleaned.replace(f"__ASTROLAB_SAFE_TOK_{idx}__", tok)
    return cleaned


_SECRET_META_KEYS = frozenset({
    "resolved_model_path", "local_path", "source_path", "onnx_path", "onnx_file", "model_path",
})
_BASENAME_META_KEYS = frozenset({
    "model_name", "filename", "doc_name", "source_name", "label", "name",
    "candidate_a_label", "candidate_b_label",
})


def _sanitize_shareable_value(val: Any, key_hint: str = "") -> Any:
    if isinstance(val, dict):
        return _sanitize_shareable_meta(val)
    if isinstance(val, list):
        return [_sanitize_shareable_value(item) for item in val]
    if isinstance(val, str):
        if key_hint in _BASENAME_META_KEYS:
            return _safe_basename_cross_platform(val)
        return _scrub_embedded_paths(val)
    return val


def _sanitize_shareable_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively strip machine-specific absolute filesystem paths and emails from BOTH keys and values of shareable metadata & manifests (R24-P1-04)."""
    out: dict[str, Any] = {}
    for k, v in dict(meta or {}).items():
        if k in _SECRET_META_KEYS:
            continue
        k_str = str(k)
        clean_k = _scrub_embedded_paths(k_str)
        out[clean_k] = _sanitize_shareable_value(v, key_hint=k_str)
    return out


def _validate_rig_meta(rig_meta: dict[str, Any] | None) -> dict[str, str]:
    """Validate rig_meta contains only string (or None) values and scrub paths/emails from BOTH keys and values before persisting or hashing (R7-P1-10, R24-P1-04)."""
    if rig_meta is None:
        return {}
    if not isinstance(rig_meta, dict):
        raise ValueError("rig_meta 必须为对象字典")
    clean: dict[str, str] = {}
    for k, v in rig_meta.items():
        if not isinstance(k, str):
            raise ValueError("rig_meta 键名必须为字符串")
        clean_k = _scrub_embedded_paths(k)
        if v is None:
            clean[clean_k] = ""
        elif isinstance(v, str):
            clean[clean_k] = _scrub_embedded_paths(v)
        else:
            raise ValueError(f"rig_meta.{k} 必须为字符串，收到 {type(v).__name__}")
    return clean


_RIG_V2_RE = re.compile(r"^rig_v2_[0-9a-f]{10}$")


def _extract_celestial_wcs_versions(raw_wcs: dict[str, Any], image_shape: tuple[int, int]) -> dict[str, WCS]:
    """Extract all valid celestial WCS versions (primary ' ' plus any alternate 'A'..'Z') from a header WCS dict (R24-P1-05, R27-P0-01)."""
    from backend.engine.image_wcs import _LOOKUP

    h, w = max(2, int(image_shape[0])), max(2, int(image_shape[1]))
    fh = fits.Header()
    fh["NAXIS"] = 2
    fh["NAXIS1"] = w
    fh["NAXIS2"] = h
    for k, v in raw_wcs.items():
        if _LOOKUP.fullmatch(k):
            continue
        try:
            fh[k] = fits_wcs_card_value(k, v)
        except Exception:
            continue
    candidate_keys: list[str] = [" "]
    alt_suffixes = sorted({k[-1] for k in raw_wcs if re.fullmatch(r"(?:CTYPE|CRVAL|CRPIX)[12][A-Z]", k)})
    candidate_keys.extend(alt_suffixes)
    found: dict[str, WCS] = {}
    for key_id in candidate_keys:
        sfx = "" if key_id == " " else key_id
        has_key_cards = any(k in raw_wcs for k in (f"CTYPE1{sfx}", f"CTYPE2{sfx}", f"CRVAL1{sfx}", f"CRVAL2{sfx}"))
        try:
            w_obj = WCS(fh, key=key_id, naxis=2)
            if w_obj.has_celestial:
                found[key_id] = w_obj
        except Exception:
            if has_key_cards:
                raise
            continue
    return found


def _wcs_grids_compatible(
    hdr_a: dict[str, Any],
    hdr_b: dict[str, Any],
    *,
    image_shape: tuple[int, int] = (100, 100),
    rois: list[dict[str, Any]] | None = None,
) -> bool:
    """Compare full celestial WCS mappings (lookup-table payload parity, primary & alternate keys 'A'..'Z', dense 33x33 Chebyshev-Lobatto full-frame grid + exact per-pixel ROI verification) (R24-P1-05..R27-P0-03)."""
    from backend.engine.pipeline import _WCS_LABEL_KEY_RE, _wcs_lookup_digest

    wa = image_wcs(hdr_a)
    wb = image_wcs(hdr_b)
    raw_a = {k: v for k, v in wa.items() if k not in ("PIXSCALE", "FOV_ARCM")}
    raw_b = {k: v for k, v in wb.items() if k not in ("PIXSCALE", "FOV_ARCM")}
    if not raw_a or not raw_b:
        return True
    if _wcs_lookup_digest(wa) != _wcs_lookup_digest(wb):
        return False
    try:
        map_a = _extract_celestial_wcs_versions(raw_a, image_shape)
        map_b = _extract_celestial_wcs_versions(raw_b, image_shape)
        if not map_a or not map_b:
            return True
    except Exception:
        return False
    # Exact zero-tolerance fast path only (never skip Astropy pixel verification on any numeric difference, e.g. fine-scale CRVAL shift) (R27-P0-03)
    da_cmp = {k: fits_wcs_card_value(k, v) for k, v in raw_a.items() if not _WCS_LABEL_KEY_RE.fullmatch(k)}
    db_cmp = {k: fits_wcs_card_value(k, v) for k, v in raw_b.items() if not _WCS_LABEL_KEY_RE.fullmatch(k)}
    if da_cmp.keys() == db_cmp.keys() and all(
        (float(da_cmp[k]) == float(db_cmp[k]))
        if isinstance(da_cmp[k], (int, float)) and isinstance(db_cmp[k], (int, float))
        else (str(da_cmp[k]).strip() == str(db_cmp[k]).strip())
        for k in da_cmp
    ):
        return True

    h, w = max(2, int(image_shape[0])), max(2, int(image_shape[1]))
    # 33x33 Chebyshev-Lobatto grid covers corners, edges, and high-order SIP oscillations up to degree 32 across the full frame (R26-P0-04)
    cheb = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 33, dtype=np.float64)))
    gx, gy = np.meshgrid(cheb * float(w - 1), cheb * float(h - 1))
    xs_list = [gx.ravel()]
    ys_list = [gy.ravel()]
    if rois:
        for r in rois:
            rx0 = max(0, min(w - 1, int(r.get("x", 0))))
            ry0 = max(0, min(h - 1, int(r.get("y", 0))))
            rx1 = max(rx0 + 1, min(w, int(r.get("x", 0)) + max(1, int(r.get("w", 1)))))
            ry1 = max(ry0 + 1, min(h, int(r.get("y", 0)) + max(1, int(r.get("h", 1)))))
            rw_eff = rx1 - rx0
            rh_eff = ry1 - ry0
            if rw_eff * rh_eff <= 65536:
                # Exact pixel-by-pixel verification of every pixel in the exported ROI (zero false negatives possible!) (R26-P0-04)
                rgx, rgy = np.meshgrid(
                    np.arange(rx0, rx1, dtype=np.float64),
                    np.arange(ry0, ry1, dtype=np.float64),
                )
            else:
                rgx, rgy = np.meshgrid(
                    np.linspace(float(rx0), float(rx1 - 1), 65, dtype=np.float64),
                    np.linspace(float(ry0), float(ry1 - 1), 65, dtype=np.float64),
                )
            xs_list.append(rgx.ravel())
            ys_list.append(rgy.ravel())
    xs = np.concatenate(xs_list)
    ys = np.concatenate(ys_list)

    def _pair_matches(wcs_a: WCS, wcs_b: WCS) -> bool:
        try:
            sky_a = wcs_a.pixel_to_world(xs, ys)
            bx, by = wcs_b.world_to_pixel(sky_a)
            bx_arr = np.asarray(bx, dtype=np.float64)
            by_arr = np.asarray(by, dtype=np.float64)
            if not (np.all(np.isfinite(bx_arr)) and np.all(np.isfinite(by_arr))):
                return False
            if float(np.max(np.hypot(bx_arr - xs, by_arr - ys))) > 0.25:
                return False
            sky_b = wcs_b.pixel_to_world(xs, ys)
            ax, ay = wcs_a.world_to_pixel(sky_b)
            ax_arr = np.asarray(ax, dtype=np.float64)
            ay_arr = np.asarray(ay, dtype=np.float64)
            if not (np.all(np.isfinite(ax_arr)) and np.all(np.isfinite(ay_arr))):
                return False
            return float(np.max(np.hypot(ax_arr - xs, ay_arr - ys))) <= 0.25
        except Exception:
            return False

    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if common_keys:
        return all(_pair_matches(map_a[k], map_b[k]) for k in common_keys)
    return _pair_matches(next(iter(map_a.values())), next(iter(map_b.values())))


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
