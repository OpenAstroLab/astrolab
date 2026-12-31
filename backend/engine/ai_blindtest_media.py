"""Blind-test array normalization, shared STF/diff PNG rendering, metrics, identity, and WCS compatibility."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import io
import math
import re
import struct
from typing import Any

from astropy.io import fits
from astropy.wcs import WCS
import cv2
import numpy as np
from PIL import Image

from backend.engine.ai_blindtest_privacy import (
    _safe_basename_cross_platform,
    _sanitize_shareable_meta,
)
from backend.engine.ai_onnx import estimate_psf_field_hwc
from backend.engine.image_wcs import _parse_fits_float, fits_wcs_card_value, image_wcs, replace_image_wcs, transform_image_wcs
from backend.engine.stf import apply_stf_params, compute_auto_stf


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
    return cv2.resize(a, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)


def _sanitize_roi(roi: dict[str, Any], w: int, h: int, idx: int) -> dict[str, Any]:
    """Validate and clamp a single ROI to exact half-open pixel bounds within [0, w) x [0, h)."""
    try:
        fx, fy, fw, fh = float(roi["x"]), float(roi["y"]), float(roi["w"]), float(roi["h"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"ROI #{idx + 1} 坐标格式无效") from exc
    if not all(math.isfinite(v) for v in (fx, fy, fw, fh)):
        raise ValueError(f"ROI #{idx + 1} 坐标包含非有限数值")
    rw = max(min(8, w), min(w, int(round(fw))))
    rh = max(min(8, h), min(h, int(round(fh))))
    rx = max(0, min(w - rw, int(round(fx))))
    ry = max(0, min(h - rh, int(round(fy))))
    raw_lbl = str(roi.get("label") or f"ROI #{idx + 1}")
    return {"id": f"roi_{idx + 1:02d}", "x": rx, "y": ry, "w": rw, "h": rh, "label": _safe_basename_cross_platform(raw_lbl)[:80]}


def compute_shared_stf_params(source: np.ndarray, *, strong: bool = False) -> dict[str, list[float]]:
    """Compute a single shared STF on the alpha-stripped source image so Left, Right, and Source stretch identically."""
    clean = _normalize_blindtest_array(source, name="基准图像")
    return compute_auto_stf(clean, linked=True, target_bg=(0.34 if strong else 0.22), shadows_clipping=(-2.2 if strong else -2.8))


def compute_candidate_metrics(source: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Compute fast objective image metrics on linear float32 data (revealed after unblinding)."""
    src = _to_rgb_float(_normalize_blindtest_array(source, name="基准图像"))
    cand = _to_rgb_float(_align_pair_shape(source, candidate))
    lum_src = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
    lum_cand = 0.2126 * cand[..., 0] + 0.7152 * cand[..., 1] + 0.0722 * cand[..., 2]

    med = float(np.median(lum_cand))
    sky_sigma = max(1.4826 * float(np.median(np.abs(lum_cand - med))), 1e-8)
    src_med = float(np.median(lum_src))
    src_sigma = max(1.4826 * float(np.median(np.abs(lum_src - src_med))), 1e-6)

    diff = lum_cand - lum_src
    metrics: dict[str, Any] = {
        "sky_median": round(med, 6),
        "sky_sigma": round(sky_sigma, 6),
        "rms_diff_vs_source": round(float(np.sqrt(np.mean(diff * diff))), 6),
        "dark_undershoot_pct": round(float(np.mean(lum_cand < (src_med - 3.0 * src_sigma))) * 100.0, 4),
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
    disp = apply_stf_params(img, stf_params) if (stretch != "linear" and stf_params is not None) else np.clip(img, 0.0, 1.0)
    u8 = np.clip(np.rint(_to_rgb_float(disp) * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def render_diff_png(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    gain: float = 8.0,
    max_dim: int = 1600,
    diff_mode: str = "luminance",
) -> bytes:
    """Render a signed residual map ``(A - B) * gain`` (luminance diverging or chromatic centered at 0.5)."""
    a_full = _normalize_blindtest_array(img_a, name="差分图 A")
    b_full = _normalize_blindtest_array(img_b, name="差分图 B")
    if a_full.shape[:2] != b_full.shape[:2]:
        raise ValueError(f"图像分辨率不一致：基准 {a_full.shape[1]}x{a_full.shape[0]} vs 候选 {b_full.shape[1]}x{b_full.shape[0]}")
    a = _to_rgb_float(_downsample_for_preview(a_full, max_dim))
    b = _to_rgb_float(_downsample_for_preview(b_full, max_dim))
    diff = (a - b) * float(np.clip(gain, 0.5, 50.0))

    if (diff_mode or "luminance").strip().lower() == "chromatic":
        out = np.clip(0.5 + diff, 0.0, 1.0).astype(np.float32)
    else:
        lum_d = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
        pos = np.clip(lum_d, 0.0, 1.0)
        neg = np.clip(-lum_d, 0.0, 1.0)
        base = 0.11
        out = np.empty_like(a, dtype=np.float32)
        out[..., 0] = np.clip(base + pos * (0.14 - base) + neg * (0.96 - base), 0.0, 1.0)
        out[..., 1] = np.clip(base + pos * (0.83 - base) + neg * (0.62 - base), 0.0, 1.0)
        out[..., 2] = np.clip(base + pos * (0.96 - base) + neg * (0.14 - base), 0.0, 1.0)

    u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def compute_rig_hash(rig_meta: dict[str, Any] | None, header: Mapping[str, Any] | None = None) -> str:
    """Compute a v2 hardware rig hash requiring BOTH non-empty string telescope and camera."""
    rm = rig_meta if isinstance(rig_meta, dict) else {}
    hdr = header if isinstance(header, Mapping) else {}
    raw_t = rm.get("telescope") if isinstance(rm.get("telescope"), str) else (hdr.get("TELESCOP") if isinstance(hdr.get("TELESCOP"), str) else "")
    raw_c = rm.get("camera") if isinstance(rm.get("camera"), str) else (hdr.get("INSTRUME") if isinstance(hdr.get("INSTRUME"), str) else "")
    telescope, camera = raw_t.strip().lower(), raw_c.strip().lower()
    if not telescope or not camera:
        return "rig_unspecified"
    return "rig_v2_" + hashlib.sha256(f"{telescope}|{camera}".encode("utf-8")).hexdigest()[:10]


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
    """Build a stable candidate ID & compact provenance dict with exact IEEE-754 float32 cond encoding."""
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
            cond_f32, cond_key = None, ""
        cid = f"openastroai:{profile}:{model_name}:{sha}:{cond_key}"
        return cid, {
            "source_type": src_type,
            "profile": profile,
            "engine": m.get("engine"),
            "model_name": model_name,
            "model_sha256": m.get("model_sha256"),
            "cond_vec": cond_f32,
            "rgb_mode": m.get("rgb_mode"),
        }
    if src_type == "workspace_doc":
        doc_id = str(m.get("doc_id") or "")
        doc_name = str(m.get("doc_name") or label)
        doc_rev = m.get("doc_revision")
        content_hash = str(m.get("content_hash") or (_content_fingerprint(data) if data is not None else ""))
        rev_part = f":r{doc_rev}" if doc_rev is not None else ""
        hash_part = f":{content_hash}" if content_hash else ""
        cid = f"doc:{doc_id}{rev_part}{hash_part}" if doc_id else f"doc:{doc_name}{hash_part}"
        return cid, {
            "source_type": src_type,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "doc_revision": doc_rev,
            "content_hash": content_hash or None,
        }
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


def _extract_celestial_wcs_versions(raw_wcs: dict[str, Any], image_shape: tuple[int, int]) -> dict[str, WCS]:
    """Extract all valid celestial WCS versions (primary ' ' plus any alternate 'A'..'Z') from a header WCS dict."""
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
    candidate_keys: list[str] = [" "] + sorted({k[-1] for k in raw_wcs if re.fullmatch(r"(?:CTYPE|CRVAL|CRPIX)[12][A-Z]", k)})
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
    """Compare full celestial WCS mappings across 33x33 Chebyshev-Lobatto grid + exact per-pixel ROI verification."""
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
            if (rx1 - rx0) * (ry1 - ry0) <= 65536:
                rgx, rgy = np.meshgrid(np.arange(rx0, rx1, dtype=np.float64), np.arange(ry0, ry1, dtype=np.float64))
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
            bx, by = wcs_b.world_to_pixel(wcs_a.pixel_to_world(xs, ys))
            bx_arr, by_arr = np.asarray(bx, dtype=np.float64), np.asarray(by, dtype=np.float64)
            if not (np.all(np.isfinite(bx_arr)) and np.all(np.isfinite(by_arr))) or float(np.max(np.hypot(bx_arr - xs, by_arr - ys))) > 0.25:
                return False
            ax, ay = wcs_a.world_to_pixel(wcs_b.pixel_to_world(xs, ys))
            ax_arr, ay_arr = np.asarray(ax, dtype=np.float64), np.asarray(ay, dtype=np.float64)
            if not (np.all(np.isfinite(ax_arr)) and np.all(np.isfinite(ay_arr))):
                return False
            return float(np.max(np.hypot(ax_arr - xs, ay_arr - ys))) <= 0.25
        except Exception:
            return False

    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if common_keys:
        return all(_pair_matches(map_a[k], map_b[k]) for k in common_keys)
    return _pair_matches(next(iter(map_a.values())), next(iter(map_b.values())))
