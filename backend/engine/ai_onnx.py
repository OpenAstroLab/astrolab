"""Local ONNX Runtime / CoreML Tiled Blending Inference Host for AstroLab v6.0."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence
from scipy.ndimage import median_filter

import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore[assignment]

try:
    import coremltools as ct
except Exception:  # pragma: no cover
    ct = None  # type: ignore[assignment]

import os

def _resolve_model_dir() -> Path:
    user_dir = os.environ.get("ASTROLAB_USER_DATA_DIR")
    if user_dir:
        return Path(user_dir).expanduser().resolve() / "models"
    repo_models = Path(__file__).resolve().parents[2] / "models"
    if os.access(repo_models if repo_models.exists() else repo_models.parent, os.W_OK):
        return repo_models
    return Path.home() / "Library" / "Application Support" / "AstroLab" / "models"

MODEL_DIR = _resolve_model_dir()

AI_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "custom": {
        "label": "自定义 ONNX 模型直通",
        "task": "custom",
        "tile_size": 256,
        "overlap": 32,
        "pre_stretch": False,
        "target_bg": 0.22,
    },
    "starnet_v2": {
        "label": "StarNet++ v2 线性预拉伸去星",
        "task": "starless",
        "tile_size": 256,
        "overlap": 32,
        "pre_stretch": True,
        "target_bg": 0.22,
    },
    "graxpert_denoise": {
        "label": "GraXpert AI Denoise 降噪",
        "task": "denoise",
        "tile_size": 256,
        "overlap": 32,
        "pre_stretch": True,
        "target_bg": 0.20,
    },
    "graxpert_bg": {
        "label": "GraXpert AI Background 去光害",
        "task": "bg_extract",
        "tile_size": 256,
        "overlap": 32,
        "pre_stretch": False,
        "target_bg": 0.20,
    },
    "cosmic_clarity_denoise": {
        "label": "Seti Astro CosmicClarity Denoise 降噪",
        "task": "denoise",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.21,
    },
    "cosmic_clarity_sharpen": {
        "label": "Seti Astro CosmicClarity Sharpen 锐化",
        "task": "sharpen",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.21,
    },
    "cosmic_clarity_starless": {
        "label": "Seti Astro CosmicClarity StarRemoval 去星",
        "task": "starless",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.22,
    },
    "two_stage_starless": {
        "label": "Two-Stage Residual Starless 两阶段残差去星",
        "task": "starless",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.22,
        "two_stage_residual": True,
    },
    "openastroai_denoise": {
        "label": "OpenAstroAI Denoise v2.1 (测光保真降噪)",
        "task": "denoise",
        "tile_size": 512,
        "overlap": 32,
        "guard_margin": 0,
        "pre_stretch": False,
        "auto_linear_norm": True,
        "rgb_mode": "linked",
        "cond_input_name": "cond",
        "default_cond": [1.0, 0.65],
        "cond_labels": ["降噪强度", "细节保留"],
        "prefer_coreml_ep": False,
        "default_filename": "AstroDenoiseNAFNet_fp32.onnx",
        "coreml_filename": "AstroDenoiseNAFNet_fp16.mlpackage",
        "coreml_tile_size": 512,
        "coreml_overlap": 32,
        "coreml_guard_margin": 0,
    },
    "openastroai_starsep": {
        "label": "OpenAstroAI StarSep Mono v3.0 (窄带/单通道 512 多尺度去星)",
        "task": "starless",
        "tile_size": 512,
        "overlap": 96,
        "guard_margin": 0,
        "pre_stretch": False,
        "auto_linear_norm": True,
        "rgb_mode": "independent",
        "prefer_coreml_ep": False,
        "default_filename": "AstroStarSepNet_fp32.onnx",
        "coreml_filename": "AstroStarSepNet_fp16.mlpackage",
        "coreml_tile_size": 512,
        "coreml_overlap": 96,
        "coreml_guard_margin": 0,
    },
    "openastroai_starsep_rgb": {
        "label": "OpenAstroAI StarSep RGB v2.1 (推荐·彩色测光保色去星)",
        "task": "starless",
        "tile_size": 512,
        "overlap": 96,
        "guard_margin": 0,
        "pre_stretch": False,
        "auto_linear_norm": True,
        "rgb_mode": "linked",
        "prefer_coreml_ep": False,
        "default_filename": "AstroStarSepRGB_fp32.onnx",
        "coreml_filename": "AstroStarSepRGB_fp16.mlpackage",
        "coreml_tile_size": 512,
        "coreml_overlap": 96,
        "coreml_guard_margin": 0,
    },
    "openastroai_deconv": {
        "label": "OpenAstroAI Deconv Mono+PSF v2.1 (空变PSF彗差反卷积)",
        "task": "deconv",
        "tile_size": 640,
        "overlap": 256,
        "guard_margin": 96,
        "pre_stretch": False,
        "auto_linear_norm": True,
        "rgb_mode": "linked",
        "cond_input_name": "cond_vec",
        "psf_input_name": "psf_map",
        "default_cond": [1.0, 0.85, 0.65],
        "cond_labels": ["像差校正", "星点锐化", "非恒星锐化"],
        "prefer_coreml_ep": False,
        "default_filename": "AstroDeconvNAFNet_fp32.onnx",
        "coreml_filename": "AstroDeconvNAFNet_fp16.mlpackage",
        "coreml_tile_size": 512,
        "coreml_overlap": 160,
        "coreml_guard_margin": 48,
    },
    "openastroai_deconv_rgb": {
        "label": "OpenAstroAI Deconv RGB+PSF v3.0 (推荐·彩色空变PSF + 强彗差校正)",
        "task": "deconv",
        "tile_size": 640,
        "overlap": 256,
        "guard_margin": 96,
        "pre_stretch": False,
        "auto_linear_norm": True,
        "rgb_mode": "linked",
        "cond_input_name": "cond_vec",
        "psf_input_name": "psf_map",
        "default_cond": [1.0, 0.85, 0.65],
        "cond_labels": ["像差校正", "星点锐化", "非恒星锐化"],
        "prefer_coreml_ep": False,
        "default_filename": "AstroDeconvRGB_fp32.onnx",
        "coreml_filename": "AstroDeconvRGB_fp16.mlpackage",
        "coreml_tile_size": 512,
        "coreml_overlap": 160,
        "coreml_guard_margin": 48,
    },
}

EXTERNAL_AI_MANIFESTS: dict[str, dict[str, Any]] = {}


def register_external_ai_manifest(spec: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]:
    """Register an external *.astrolab_ai.json model manifest into AI_MODEL_PROFILES."""
    mid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(spec.get("id", "")).strip())
    if not mid:
        raise ValueError("External AI manifest missing 'id'")
    onnx_rel = str(spec.get("onnx_file", "")).strip()
    if not onnx_rel:
        raise ValueError("External AI manifest missing 'onnx_file'")
    onnx_path = Path(onnx_rel)
    if not onnx_path.is_absolute():
        root = base_dir if base_dir is not None else MODEL_DIR
        onnx_path = (root / onnx_path).resolve()
    entry = {
        "id": mid,
        "label": str(spec.get("name", mid)),
        "task": str(spec.get("task", "custom")),
        "tile_size": max(32, int(spec.get("tile_size", 256))),
        "overlap": max(8, int(spec.get("overlap", 48))),
        "guard_margin": max(0, int(spec.get("guard_margin", 0))),
        "pre_stretch": bool(spec.get("pre_stretch", False)),
        "auto_linear_norm": bool(spec.get("auto_linear_norm", False)),
        "target_bg": float(spec.get("target_bg", 0.22)),
        "cond_input_name": spec.get("cond_input_name"),
        "default_cond": list(spec["default_cond"]) if spec.get("default_cond") is not None else None,
        "prefer_coreml_ep": bool(spec.get("prefer_coreml_ep", True)),
        "residual_mode": str(spec.get("residual_mode", "direct")),
        "version": str(spec.get("version", "1.0.0")),
        "onnx_path": str(onnx_path),
        "two_stage_residual": str(spec.get("residual_mode", "direct")) == "two_stage",
    }
    AI_MODEL_PROFILES[mid] = entry
    EXTERNAL_AI_MANIFESTS[mid] = entry
    return entry


def discover_external_ai_manifests(search_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Scan models directory (or explicit directory) for *.astrolab_ai.json manifests and hot-plug them."""
    dirs = [Path(search_dir)] if search_dir is not None else [MODEL_DIR]
    found: list[dict[str, Any]] = []
    for d in dirs:
        if not d.exists():
            continue
        for mf in sorted(d.glob("*.astrolab_ai.json")):
            try:
                payload = json.loads(mf.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    found.append(register_external_ai_manifest(payload, base_dir=d))
            except Exception:
                continue
    return found


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v & 0x7F)
    return bytes(out)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _pb_varint((field_no << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_int64(field_no: int, val: int) -> bytes:
    return _pb_varint((field_no << 3) | 0) + _pb_varint(val)


def _pb_str(field_no: int, text: str) -> bytes:
    return _pb_bytes(field_no, text.encode("utf-8"))


def build_minimal_onnx_test_model(channels: int = 3) -> bytes:
    """Build a valid ONNX IR v7 / opset 13 Identity graph purely in Python."""
    def _dim_param(name: str) -> bytes:
        return _pb_str(2, name)

    def _dim_val(v: int) -> bytes:
        return _pb_int64(1, v)

    shape = (
        _pb_bytes(1, _dim_param("N"))
        + _pb_bytes(1, _dim_val(channels))
        + _pb_bytes(1, _dim_param("H"))
        + _pb_bytes(1, _dim_param("W"))
    )
    tensor_t = _pb_int64(1, 1) + _pb_bytes(2, shape)  # elem_type = FLOAT (1)
    type_proto = _pb_bytes(1, tensor_t)
    val_in = _pb_str(1, "input") + _pb_bytes(2, type_proto)
    val_out = _pb_str(1, "output") + _pb_bytes(2, type_proto)
    node = _pb_str(1, "input") + _pb_str(2, "output") + _pb_str(4, "Identity")
    graph = (
        _pb_bytes(1, node)
        + _pb_str(2, "astrolab_identity")
        + _pb_bytes(11, val_in)
        + _pb_bytes(12, val_out)
    )
    opset = _pb_str(1, "") + _pb_int64(2, 13)
    model = (
        _pb_int64(1, 7)
        + _pb_str(2, "AstroLab")
        + _pb_bytes(7, graph)
        + _pb_bytes(8, opset)
    )
    return model


def _clipped_stats(arr: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0) -> tuple[float, float]:
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, 0.0
    for _ in range(max(1, int(n_iter))):
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma = 1.4826 * mad
        if sigma <= 0.0:
            break
        keep = np.abs(vals - med) <= float(sigma_clip) * sigma
        if not np.any(keep) or int(np.sum(keep)) == vals.size:
            break
        vals = vals[keep]
    bg = float(np.median(vals))
    sigma_final = 1.4826 * float(np.median(np.abs(vals - bg)))
    if sigma_final <= 0.0:
        sigma_final = float(np.std(vals))
    return bg, sigma_final


def _estimate_dark_sky_stats(
    channel_2d: np.ndarray,
    *,
    n_iter: int = 3,
    sigma_clip: float = 3.0,
    grid_size: int = 8,
) -> tuple[float, float]:
    """Estimate dark-sky background and MAD sigma using lowest-quartile blocks."""
    arr = np.asarray(channel_2d, dtype=np.float64)
    if arr.ndim == 2 and grid_size > 1 and min(arr.shape) >= 128:
        h, w = arr.shape
        bh = max(16, h // int(grid_size))
        bw = max(16, w // int(grid_size))
        meds: list[float] = []
        sigs: list[float] = []
        for y in range(0, h - bh + 1, bh):
            for x in range(0, w - bw + 1, bw):
                tile = arr[y : y + bh, x : x + bw]
                if not np.any(np.isfinite(tile)):
                    continue
                m, s = _clipped_stats(tile, n_iter=n_iter, sigma_clip=sigma_clip)
                meds.append(m)
                sigs.append(s)
        if meds:
            order = np.argsort(meds)
            k = max(1, len(order) // 4)
            low_meds = [meds[i] for i in order[:k]]
            low_sigs = [sigs[i] for i in order[:k]]
            sig_med = float(np.median(low_sigs))
            if sig_med > 0.0:
                return float(np.median(low_meds)), sig_med
    return _clipped_stats(arr, n_iter=n_iter, sigma_clip=sigma_clip)


def detect_input_domain(work: np.ndarray) -> dict[str, Any]:
    """Diagnose whether input data looks pre-stretched, 8-bit quantized, or low-SNR."""
    arr = np.asarray(work, dtype=np.float64)
    if arr.ndim == 2:
        frame = arr
    elif arr.ndim == 3:
        frame = arr[..., 0] if arr.shape[2] == 1 else np.mean(arr, axis=2)
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) image, got shape {arr.shape}")

    finite_vals = frame[np.isfinite(frame)]
    if finite_vals.size == 0:
        return {
            "is_likely_stretched": False,
            "is_quantized_8bit": False,
            "median_to_peak_ratio": 0.0,
            "dynamic_snr": 0.0,
            "unique_value_count": 0,
            "warnings": ["Input contains no finite pixels."],
        }

    bg, sig = _estimate_dark_sky_stats(frame)
    p01, p50, p995, p999 = np.percentile(finite_vals, [1.0, 50.0, 99.5, 99.9])
    dynamic_snr = float(max(float(p995) - bg, 0.0) / max(sig, 1e-9))
    span = max(float(p999) - float(p01), 1e-6)
    median_to_peak_ratio = float((float(p50) - float(p01)) / span)
    bg_frac = float((bg - float(p01)) / span)

    stride = max(1, finite_vals.size // 65536)
    sample = finite_vals[::stride][:65536]
    unique_count = int(np.unique(sample).size)
    is_quantized_8bit = bool(finite_vals.size >= 4096 and unique_count <= 256)
    unit_range = float(p01) >= -0.05 and float(p999) <= 1.05
    lifted = (median_to_peak_ratio > 0.15) or (unit_range and bg_frac > 0.12)
    peak = float(np.max(finite_vals))
    bright_highlight = unit_range and float(p50) >= 0.12 and bg + 8.0 * max(sig, 1e-9) <= peak <= 1.05
    stretched_unit_midtone = unit_range and float(p50) >= 0.18 and sig >= 0.02
    is_likely_stretched = bool(lifted and (dynamic_snr >= 8.0 or bright_highlight or stretched_unit_midtone))

    warn_list: list[str] = []
    if is_quantized_8bit:
        warn_list.append(
            f"Input appears 8-bit quantized ({unique_count} unique levels in sample); OpenAstroAI expects 16/32-bit linear flux."
        )
    if is_likely_stretched:
        warn_list.append(
            f"Input appears pre-stretched/non-linear (median_to_peak={median_to_peak_ratio:.3f}, bg_frac={bg_frac:.3f}); "
            "results degrade vs unstretched linear FITS."
        )
    if dynamic_snr < 12.0:
        warn_list.append(
            f"Low dynamic SNR detected ({dynamic_snr:.1f} < 12.0); applying conservative noise and sharpening guardrails."
        )

    return {
        "is_likely_stretched": is_likely_stretched,
        "is_quantized_8bit": is_quantized_8bit,
        "median_to_peak_ratio": round(median_to_peak_ratio, 6),
        "dynamic_snr": round(dynamic_snr, 3),
        "unique_value_count": unique_count,
        "warnings": warn_list,
    }


def _normalize_linear_for_ai(
    work: np.ndarray,
    *,
    target_pedestal: float = 0.05,
    target_p995: float = 1.0,
    max_sky_sigma: float = 0.015,
    rgb_mode: str = "independent",
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Normalize ``(H, W)`` or ``(H, W, C)`` float32 linear data into OpenAstroAI domain.

    When ``rgb_mode="linked"`` on multi-channel images, each channel keeps its own sky
    background subtraction while sharing ``max_c(scale_c)`` so relative RGB color ratios
    are preserved.
    """
    arr = np.asarray(work, dtype=np.float64)
    was_2d = arr.ndim == 2
    hwc = arr[:, :, np.newaxis] if was_2d else arr
    n_ch = hwc.shape[2]
    bgs: list[float] = []
    scales: list[float] = []
    sigs: list[float] = []
    dyn_snrs: list[float] = []
    for c in range(n_ch):
        ch = hwc[:, :, c]
        bg, sig = _estimate_dark_sky_stats(ch)
        p995 = float(np.percentile(ch - bg, 99.5))
        scale = max(p995 / float(target_p995), sig / float(max_sky_sigma), 1e-6)
        dyn_snr = float(max(p995, 0.0) / max(sig, 1e-9))
        bgs.append(bg)
        scales.append(scale)
        sigs.append(sig)
        dyn_snrs.append(dyn_snr)
    if (rgb_mode or "independent").lower() == "linked" and n_ch > 1:
        common_scale = max(scales)
        scales = [common_scale] * n_ch
    out = np.empty_like(hwc, dtype=np.float32)
    params: list[tuple[float, float, float, float]] = []
    for c in range(n_ch):
        out[:, :, c] = ((hwc[:, :, c] - bgs[c]) / scales[c] + float(target_pedestal)).astype(np.float32)
        params.append((bgs[c], scales[c], sigs[c], dyn_snrs[c]))
    return (out[:, :, 0] if was_2d else out), params


def estimate_psf_field_hwc(
    work: np.ndarray,
    *,
    snr_threshold: float = 10.0,
    max_stars: int = 128,
    stamp_radius: int = 8,
    fwhm_norm_scale: float = 8.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a smooth spatially varying ``(H, W, 3)`` PSF prior map ``[fwhm/8, e1, e2]``.

    Zero-torch NumPy/SciPy estimator matching OpenAstroAI v2.1 ``estimate_psf_field``.
    Fits a ridge-regularized 2nd-order 2D polynomial when >= 10 stars are measured;
    otherwise falls back smoothly to a constant median field (or zeros if no stars).
    """
    from scipy.ndimage import maximum_filter

    arr = np.asarray(work, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0] if arr.shape[2] == 1 else np.mean(arr, axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or (H, W, C) image, got shape {arr.shape}")

    h, w = arr.shape
    zero_map = np.zeros((h, w, 3), dtype=np.float32)
    empty_meta = {
        "n_stars_used": 0,
        "median_fwhm_px": 0.0,
        "median_ellipticity": 0.0,
        "corner_ellipticity": 0.0,
    }
    finite = np.isfinite(arr)
    if not np.any(finite):
        return zero_map, empty_meta
    clean = np.where(finite, arr, float(np.median(arr[finite])))
    r = max(4, int(stamp_radius))
    if h < 2 * r + 3 or w < 2 * r + 3:
        return zero_map, empty_meta

    bg, sigma = _estimate_dark_sky_stats(clean)
    if sigma <= 0.0:
        return zero_map, empty_meta

    local_max = maximum_filter(clean, size=2 * r + 1, mode="nearest")
    peak_floor = bg + float(snr_threshold) * sigma
    sat_ceil = float(np.percentile(clean, 99.98))
    cand_mask = (clean == local_max) & (clean >= peak_floor) & (clean <= max(sat_ceil, peak_floor * 2.0))
    cand_mask[:r, :] = False
    cand_mask[-r:, :] = False
    cand_mask[:, :r] = False
    cand_mask[:, -r:] = False

    ys, xs = np.nonzero(cand_mask)
    if ys.size == 0:
        return zero_map, empty_meta

    order = np.argsort(clean[ys, xs])[::-1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    rr2 = xx * xx + yy * yy
    ann_mask = (rr2 >= float((r - 2) ** 2)) & (rr2 <= float(r * r))
    core_mask = rr2 <= float((r - 2) ** 2)
    sig_w = max(2.5, 0.45 * float(r))
    w_gauss = np.exp(-0.5 * rr2 / (sig_w * sig_w))

    pts_y: list[float] = []
    pts_x: list[float] = []
    fwhms: list[float] = []
    e1s: list[float] = []
    e2s: list[float] = []
    for idx in order[: max(int(max_stars) * 3, 192)]:
        cy, cx = int(ys[idx]), int(xs[idx])
        patch = clean[cy - r : cy + r + 1, cx - r : cx + r + 1]
        loc_bg = float(np.median(patch[ann_mask]))
        sub = patch - loc_bg
        peak_val = float(sub[r, r])
        if peak_val < float(snr_threshold) * sigma:
            continue
        n_half = int(np.sum(sub[core_mask] >= 0.5 * peak_val))
        if n_half < 2 or n_half > int(0.45 * np.sum(core_mask)):
            continue
        wt = sub * w_gauss
        w_sum = float(np.sum(wt))
        if w_sum <= 1e-12:
            continue
        mx = float(np.sum(wt * xx) / w_sum)
        my = float(np.sum(wt * yy) / w_sum)
        if abs(mx) > 2.0 or abs(my) > 2.0:
            continue
        dx = xx - mx
        dy = yy - my
        ixx = float(np.sum(wt * dx * dx) / w_sum)
        iyy = float(np.sum(wt * dy * dy) / w_sum)
        ixy = float(np.sum(wt * dx * dy) / w_sum)
        if ixx <= 0.0 or iyy <= 0.0:
            continue
        denom = ixx + iyy
        var_obs = 0.5 * denom
        sig_w2 = sig_w * sig_w
        if var_obs >= 0.92 * sig_w2:
            continue
        var_true = (var_obs * sig_w2) / max(sig_w2 - var_obs, 1e-6)
        fwhm = float(2.354820045 * np.sqrt(max(var_true, 1e-6)))
        if not (0.8 <= fwhm <= 15.0):
            continue
        pts_y.append((cy / max(float(h - 1), 1.0)) * 2.0 - 1.0)
        pts_x.append((cx / max(float(w - 1), 1.0)) * 2.0 - 1.0)
        fwhms.append(fwhm)
        e1s.append(float((ixx - iyy) / denom))
        e2s.append(float((2.0 * ixy) / denom))
        if len(fwhms) >= int(max_stars):
            break

    if not fwhms:
        return zero_map, empty_meta

    f_arr = np.asarray(fwhms, dtype=np.float64)
    e1_arr = np.asarray(e1s, dtype=np.float64)
    e2_arr = np.asarray(e2s, dtype=np.float64)
    med_f = float(np.median(f_arr))
    med_e1 = float(np.median(e1_arr))
    med_e2 = float(np.median(e2_arr))
    med_ell = float(np.median(np.hypot(e1_arr, e2_arr)))

    ny = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    nx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    if len(fwhms) >= 10:
        px = np.asarray(pts_x, dtype=np.float64)
        py = np.asarray(pts_y, dtype=np.float64)
        mad_f = max(1.4826 * float(np.median(np.abs(f_arr - med_f))), 0.35)
        keep = np.abs(f_arr - med_f) <= 3.0 * mad_f
        if int(np.sum(keep)) >= 8:
            px, py = px[keep], py[keep]
            f_fit, e1_fit, e2_fit = f_arr[keep], e1_arr[keep], e2_arr[keep]
        else:
            f_fit, e1_fit, e2_fit = f_arr, e1_arr, e2_arr

        design = np.stack([np.ones_like(px), px, py, px * px, px * py, py * py], axis=1)
        reg = np.diag([0.0, 0.5, 0.5, 1.0, 1.0, 1.0])
        ata = design.T @ design + reg

        def _fit_surface(vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
            coef = np.linalg.solve(ata, design.T @ vals)
            surf = (
                coef[0]
                + coef[1] * nx
                + coef[2] * ny
                + coef[3] * (nx * nx)
                + coef[4] * (nx * ny)
                + coef[5] * (ny * ny)
            )
            return np.clip(surf, lo, hi).astype(np.float32)

        f_map = _fit_surface(f_fit, 0.8, 12.0)
        e1_map = _fit_surface(e1_fit, -0.85, 0.85)
        e2_map = _fit_surface(e2_fit, -0.85, 0.85)
    else:
        f_map = np.full((h, w), med_f, dtype=np.float32)
        e1_map = np.full((h, w), np.clip(med_e1, -0.85, 0.85), dtype=np.float32)
        e2_map = np.full((h, w), np.clip(med_e2, -0.85, 0.85), dtype=np.float32)

    psf_hwc = np.stack(
        [
            np.clip(f_map / float(fwhm_norm_scale), 0.0, 1.5).astype(np.float32),
            e1_map,
            e2_map,
        ],
        axis=-1,
    )
    corners_e = [
        float(np.hypot(e1_map[0, 0], e2_map[0, 0])),
        float(np.hypot(e1_map[0, -1], e2_map[0, -1])),
        float(np.hypot(e1_map[-1, 0], e2_map[-1, 0])),
        float(np.hypot(e1_map[-1, -1], e2_map[-1, -1])),
    ]
    return psf_hwc, {
        "n_stars_used": int(f_arr.size),
        "median_fwhm_px": round(med_f, 4),
        "median_ellipticity": round(med_ell, 4),
        "corner_ellipticity": round(float(np.median(corners_e)), 4),
    }


def _denormalize_linear_from_ai(
    restored: np.ndarray,
    params: Sequence[tuple[float, ...]],
    *,
    target_pedestal: float = 0.05,
) -> np.ndarray:
    """Invert :func:`_normalize_linear_for_ai` back into native normalized [0, 1] scale."""
    arr = np.asarray(restored, dtype=np.float64)
    was_2d = arr.ndim == 2
    hwc = arr[:, :, np.newaxis] if was_2d else arr
    out = np.empty_like(hwc, dtype=np.float32)
    for c, item in enumerate(params):
        bg, scale = float(item[0]), float(item[1])
        out[:, :, c] = ((hwc[:, :, c] - float(target_pedestal)) * scale + bg).astype(np.float32)
    return out[:, :, 0] if was_2d else out


def _tile_weight_1d(
    length: int,
    overlap: int,
    is_start: bool,
    is_end: bool,
    guard_margin: int = 0,
) -> np.ndarray:
    w = np.ones(length, dtype=np.float64)
    gm = max(0, int(guard_margin))
    ov = min(int(overlap), length // 2)
    if gm > 0:
        if 2 * gm >= ov:
            raise ValueError(f"2 * guard_margin ({2 * gm}) must be < overlap ({ov})")
        w[:gm] = 0.0
        w[-gm:] = 0.0
        eff = ov - 2 * gm
        ramp = np.maximum(1e-6, 0.5 * (1.0 - np.cos(np.pi * np.arange(1, eff + 1, dtype=np.float64) / (eff + 1))))
        if not is_start:
            w[gm : ov - gm] = ramp
        if not is_end:
            w[length - ov + gm : length - gm] = ramp[::-1]
        return w
    if ov <= 0:
        return w
    t = np.linspace(0.0, 1.0, ov, dtype=np.float64)
    ramp = np.maximum(1e-6, 0.5 - 0.5 * np.cos(np.pi * t))
    if not is_start:
        w[:ov] *= ramp
    if not is_end:
        w[-ov:] *= ramp[::-1]
    return w


def _clean_stage2_micro_star_residuals(stage1: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Second-stage residual micro-star & halo suppressor for two-stage starless workflows."""
    med = (median_filter(stage1, size=(3, 3, 1)) if stage1.ndim == 3 else median_filter(stage1, size=3)).astype(np.float32)
    diff = stage1 - med
    sigma = float(np.median(np.abs(diff))) * 1.4826 + 1e-5
    spike_mask = diff > (3.2 * sigma)
    cleaned = np.where(spike_mask, med, stage1).astype(np.float32)
    med5 = (median_filter(cleaned, size=(5, 5, 1)) if cleaned.ndim == 3 else median_filter(cleaned, size=5)).astype(np.float32)
    star_proxy = np.maximum(original - med5, 0.0)
    halo_gate = np.clip(star_proxy / (np.percentile(star_proxy, 99.0) + 1e-5), 0.0, 1.0)
    out = cleaned * (1.0 - 0.65 * halo_gate) + med5 * (0.65 * halo_gate)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def tiled_blend_apply(
    data: np.ndarray,
    tile_fn: Callable[..., np.ndarray],
    tile_size: int = 256,
    overlap: int = 32,
    guard_margin: int = 0,
    clip_output: bool = True,
    aux_map: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Run arbitrary tile_fn over overlapping tiles and feather-blend back into float32."""
    work = np.clip(data.astype(np.float32, copy=False), 0.0, 1.0) if clip_output else data.astype(np.float32, copy=False)
    h, w = work.shape[:2]
    ts = max(32, int(tile_size))
    gm = max(0, int(guard_margin))
    max_ov = (ts // 2 - 1) if gm > 0 else (ts // 3)
    ov = max(8, min(max_ov, int(overlap)))
    if gm > 0 and 2 * gm >= ov:
        raise ValueError(f"guard_margin ({gm}) must satisfy 2 * guard_margin < overlap ({ov})")

    pad_h = max(0, ts - (h + 2 * gm))
    pad_w = max(0, ts - (w + 2 * gm))
    if gm > 0 or pad_h > 0 or pad_w > 0:
        if work.ndim == 2:
            padded = np.pad(work, ((gm, gm + pad_h), (gm, gm + pad_w)), mode="reflect")
        else:
            padded = np.pad(work, ((gm, gm + pad_h), (gm, gm + pad_w), (0, 0)), mode="reflect")
    else:
        padded = work

    padded_aux: np.ndarray | None = None
    if aux_map is not None:
        aux_f = np.asarray(aux_map, dtype=np.float32)
        if aux_f.shape[:2] != (h, w):
            raise ValueError(f"aux_map spatial shape {aux_f.shape[:2]} != image shape {(h, w)}")
        if gm > 0 or pad_h > 0 or pad_w > 0:
            if aux_f.ndim == 2:
                padded_aux = np.pad(aux_f, ((gm, gm + pad_h), (gm, gm + pad_w)), mode="reflect")
            else:
                padded_aux = np.pad(aux_f, ((gm, gm + pad_h), (gm, gm + pad_w), (0, 0)), mode="reflect")
        else:
            padded_aux = aux_f

    ph, pw = padded.shape[:2]
    step = max(16, ts - ov)

    ys = list(range(0, max(1, ph - ts + 1), step))
    if ys[-1] + ts < ph:
        ys.append(ph - ts)
    xs = list(range(0, max(1, pw - ts + 1), step))
    if xs[-1] + ts < pw:
        xs.append(pw - ts)

    acc = np.zeros_like(padded, dtype=np.float64)
    w_sum = np.zeros((ph, pw), dtype=np.float64)
    tiles_run = 0

    from backend.engine.jobs import check_cancel, report_job_progress

    tot_tiles = max(1, len(ys) * len(xs))
    for y0 in ys:
        is_top = y0 == 0
        is_bot = y0 + ts >= ph
        wy = _tile_weight_1d(ts, ov, is_top, is_bot, guard_margin=gm)
        for x0 in xs:
            check_cancel()
            report_job_progress(
                0.15 + 0.75 * ((tiles_run + 1) / tot_tiles),
                "AI 滑窗分块推理",
                f"滑窗 {tiles_run + 1}/{tot_tiles}",
            )
            is_left = x0 == 0
            is_right = x0 + ts >= pw
            wx = _tile_weight_1d(ts, ov, is_left, is_right, guard_margin=gm)
            win = np.outer(wy, wx)

            tile = padded[y0 : y0 + ts, x0 : x0 + ts]
            if padded_aux is not None:
                aux_tile = padded_aux[y0 : y0 + ts, x0 : x0 + ts]
                raw_tile = tile_fn(tile, aux_tile).astype(np.float64)
            else:
                raw_tile = tile_fn(tile).astype(np.float64)
            out_tile = np.clip(raw_tile, 0.0, 1.0) if clip_output else raw_tile
            if out_tile.ndim == 3:
                acc[y0 : y0 + ts, x0 : x0 + ts] += out_tile * win[..., np.newaxis]
            else:
                acc[y0 : y0 + ts, x0 : x0 + ts] += out_tile * win
            w_sum[y0 : y0 + ts, x0 : x0 + ts] += win
            tiles_run += 1

    denom = w_sum[..., np.newaxis] if padded.ndim == 3 else w_sum
    merged = acc / np.maximum(denom, 1e-8)
    if clip_output:
        merged = np.clip(merged, 0.0, 1.0)
    cropped = merged[gm : gm + h, gm : gm + w].astype(np.float32)
    return cropped, tiles_run


_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _file_sha256(path: Path) -> str:
    """Compute hex SHA-256 of an ONNX file with stat-based caching."""
    st = path.stat()
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest().lower()
    _SHA256_CACHE[key] = digest
    return digest


def _hub_sha_by_filename() -> dict[str, str]:
    return {
        item["filename"]: item["sha256"].strip().lower()
        for item in OPEN_SOURCE_MODEL_HUB
        if item.get("filename") and item.get("sha256")
    }


_SESSION_CACHE_LOCK = threading.Lock()
_ORT_SESSION_CACHE: OrderedDict[tuple[str, int, int, tuple[str, ...]], tuple[Any, str]] = OrderedDict()
_COREML_MODEL_CACHE: OrderedDict[tuple[str, int, int], tuple[Any, dict[str, Any]]] = OrderedDict()
_MAX_CACHED_SESSIONS = 4


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                continue
    return total


def _mlpackage_cache_key(path: Path) -> tuple[str, int, int]:
    resolved = path.resolve()
    weight_bin = resolved / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    if weight_bin.exists():
        st = weight_bin.stat()
        return (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    return (str(resolved), 0, _dir_size_bytes(resolved))


def clear_ai_session_caches() -> None:
    """Clear cached ORT sessions and CoreML MLModel instances."""
    with _SESSION_CACHE_LOCK:
        _ORT_SESSION_CACHE.clear()
        _COREML_MODEL_CACHE.clear()


def get_onnx_runtime_info() -> dict[str, Any]:
    """Inspect onnxruntime / native CoreML availability and locally staged models."""
    hub_sha = _hub_sha_by_filename()
    models: list[dict[str, Any]] = []
    coreml_models: list[dict[str, Any]] = []
    if MODEL_DIR.exists():
        for p in sorted(MODEL_DIR.glob("*.onnx")):
            sha = _file_sha256(p)
            exp = hub_sha.get(p.name, "")
            models.append(
                {
                    "name": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "sha256": sha,
                    "expected_sha256": exp or None,
                    "outdated": bool(exp and sha != exp),
                }
            )
        for p in sorted(MODEL_DIR.glob("*.mlpackage")):
            if p.is_dir():
                coreml_models.append(
                    {
                        "name": p.name,
                        "size_kb": round(_dir_size_bytes(p) / 1024.0, 1),
                    }
                )
    coreml_native = bool(ct is not None)
    coreml_ver = str(ct.__version__) if ct is not None else None
    if ort is None:
        return {
            "available": False,
            "version": None,
            "providers": [],
            "coreml_available": coreml_native,
            "coreml_native_available": coreml_native,
            "coremltools_version": coreml_ver,
            "models": models,
            "coreml_models": coreml_models,
            "profiles": AI_MODEL_PROFILES,
        }
    provs = list(ort.get_available_providers())
    return {
        "available": True,
        "version": str(ort.__version__),
        "providers": provs,
        "coreml_available": ("CoreMLExecutionProvider" in provs) or coreml_native,
        "coreml_native_available": coreml_native,
        "coremltools_version": coreml_ver,
        "models": models,
        "coreml_models": coreml_models,
        "profiles": AI_MODEL_PROFILES,
    }


def delete_onnx_model(model_name: str) -> dict[str, Any]:
    """Delete a previously uploaded .onnx model inside MODEL_DIR."""
    safe = Path(model_name).name
    if not safe or not safe.lower().endswith(".onnx"):
        raise ValueError(f"非法模型文件名: {model_name}")
    target = (MODEL_DIR / safe).resolve()
    if target.parent != MODEL_DIR.resolve() or not target.exists():
        raise FileNotFoundError(f"未找到模型文件: {safe}")
    target.unlink()
    clear_ai_session_caches()
    return {"deleted": safe}


def _open_session(model_source: bytes | str | Path, prefer_coreml: bool = True):
    if ort is None:
        raise RuntimeError("当前环境未安装 onnxruntime")
    provs = ["CPUExecutionProvider"]
    if prefer_coreml and "CoreMLExecutionProvider" in ort.get_available_providers():
        provs = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    cache_key: tuple[str, int, int, tuple[str, ...]] | None = None
    if isinstance(model_source, (str, Path)):
        p = Path(model_source)
        if p.exists():
            st = p.stat()
            cache_key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size), tuple(provs))
            with _SESSION_CACHE_LOCK:
                if _COREML_MODEL_CACHE:
                    _COREML_MODEL_CACHE.clear()
                cached = _ORT_SESSION_CACHE.get(cache_key)
                if cached is not None:
                    _ORT_SESSION_CACHE.move_to_end(cache_key)
                    return cached

    src = str(model_source) if isinstance(model_source, Path) else model_source
    try:
        sess = ort.InferenceSession(src, providers=provs)
    except Exception:
        sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    result = (sess, active)
    if cache_key is not None:
        with _SESSION_CACHE_LOCK:
            _ORT_SESSION_CACHE[cache_key] = result
            _ORT_SESSION_CACHE.move_to_end(cache_key)
            while len(_ORT_SESSION_CACHE) > _MAX_CACHED_SESSIONS:
                _ORT_SESSION_CACHE.popitem(last=False)
    return result


def _open_coreml_model(model_path: str | Path) -> tuple[Any, dict[str, Any]]:
    if ct is None:
        raise RuntimeError("当前环境未安装 coremltools，无法运行原生 CoreML .mlpackage 推理")
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"未找到 CoreML 模型包: {p}")
    key = _mlpackage_cache_key(p)
    with _SESSION_CACHE_LOCK:
        if _ORT_SESSION_CACHE:
            _ORT_SESSION_CACHE.clear()
        cached = _COREML_MODEL_CACHE.get(key)
        if cached is not None:
            _COREML_MODEL_CACHE.move_to_end(key)
            return cached

    mlmodel = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_GPU)
    spec = mlmodel.get_spec()
    inputs = [
        {"name": inp.name, "shape": [int(d) for d in inp.type.multiArrayType.shape]}
        for inp in spec.description.input
    ]
    outputs = [
        {"name": out.name, "shape": [int(d) for d in out.type.multiArrayType.shape]}
        for out in spec.description.output
    ]
    info = {"inputs": inputs, "outputs": outputs}
    result = (mlmodel, info)
    with _SESSION_CACHE_LOCK:
        _COREML_MODEL_CACHE[key] = result
        _COREML_MODEL_CACHE.move_to_end(key)
        while len(_COREML_MODEL_CACHE) > _MAX_CACHED_SESSIONS:
            _COREML_MODEL_CACHE.popitem(last=False)
    return result


def save_onnx_model(filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Validate and store a user-supplied .onnx model under models/."""
    if not raw_bytes:
        raise ValueError("空模型文件")
    sess, _ = _open_session(raw_bytes, prefer_coreml=False)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._") or "model.onnx"
    if not safe.lower().endswith(".onnx"):
        safe += ".onnx"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODEL_DIR / safe
    dest.write_bytes(raw_bytes)
    return {
        "name": safe,
        "size_kb": round(len(raw_bytes) / 1024.0, 1),
        "inputs": [{"name": i.name, "shape": list(i.shape)} for i in sess.get_inputs()],
        "outputs": [{"name": o.name, "shape": list(o.shape)} for o in sess.get_outputs()],
    }


def _build_cond_batch_from_shape(c_shape: Sequence[Any], cond_vec: Sequence[float] | None, batch_size: int) -> np.ndarray:
    inferred_dim = int(c_shape[1]) if (len(c_shape) >= 2 and isinstance(c_shape[1], int)) else None
    if cond_vec is not None:
        vals = [float(v) for v in cond_vec]
        if inferred_dim is not None and inferred_dim > 0:
            if len(vals) < inferred_dim:
                vals.extend([0.0] * (inferred_dim - len(vals)))
            elif len(vals) > inferred_dim:
                vals = vals[:inferred_dim]
    elif inferred_dim == 2:
        vals = [1.0, 0.65]
    elif inferred_dim == 3:
        vals = [1.0, 0.85, 0.65]
    elif inferred_dim is not None and inferred_dim > 0:
        vals = [1.0] * inferred_dim
    else:
        vals = [1.0]
    row = np.array([vals], dtype=np.float32)
    return np.repeat(row, batch_size, axis=0)


def _build_cond_batch(cond_meta: Any, cond_vec: Sequence[float] | None, batch_size: int) -> np.ndarray:
    return _build_cond_batch_from_shape(list(cond_meta.shape), cond_vec, batch_size)


def _prepare_ai_inputs(
    data: np.ndarray,
    *,
    auto_linear_norm: bool,
    pre_stretch: bool,
    target_bg: float,
    rgb_mode: str,
    domain_mode: str,
    cond_vec: Sequence[float] | None,
    task: str | None,
) -> dict[str, Any]:
    from backend.engine.stf import apply_stf_params, compute_invertible_prestretch_params

    work = np.clip(data.astype(np.float32, copy=False), 0.0, 1.0)
    eff_rgb_mode = (rgb_mode or "independent").strip().lower()
    if eff_rgb_mode not in ("independent", "linked"):
        raise ValueError(f"Unsupported rgb_mode: {rgb_mode!r} (expected 'independent' or 'linked')")
    eff_domain_mode = (domain_mode or "auto").strip().lower()
    if eff_domain_mode not in ("auto", "linear", "stretched"):
        raise ValueError(f"Unsupported domain_mode: {domain_mode!r} (expected 'auto', 'linear', or 'stretched')")

    ps_params: dict[str, list[float]] | None = None
    norm_params: list[tuple[float, float, float, float]] | None = None
    domain_info: dict[str, Any] | None = None
    eff_cond_vec = [float(v) for v in cond_vec] if cond_vec is not None else None
    min_dyn_snr: float | None = None
    deconv_damped = False
    infer_input = work
    is_stretched = False
    eff_task_low = (task or "").lower()
    if auto_linear_norm:
        domain_info = detect_input_domain(work)
        if eff_domain_mode == "linear":
            is_stretched = False
            domain_info = {
                **domain_info,
                "is_likely_stretched": False,
                "warnings": [w for w in domain_info.get("warnings", []) if "pre-stretched" not in w],
            }
        elif eff_domain_mode == "stretched":
            is_stretched = True
            domain_info = {**domain_info, "is_likely_stretched": True}
        else:
            is_stretched = bool(domain_info.get("is_likely_stretched"))
        infer_input, norm_params = _normalize_linear_for_ai(work, rgb_mode=eff_rgb_mode)
        min_dyn_snr = min(float(p[3]) for p in norm_params)
        if eff_task_low == "deconv":
            base_c = list(eff_cond_vec) if eff_cond_vec is not None else [1.0, 0.85, 0.65]
            if len(base_c) >= 3:
                if min_dyn_snr < 15.0:
                    damp = float(np.clip((min_dyn_snr - 4.0) / 11.0, 0.0, 1.0))
                    if is_stretched:
                        damp = min(damp, 0.45)
                    c_eff = base_c[0] * float(np.clip(min_dyn_snr / 6.0, 0.25, 1.0)) if min_dyn_snr < 6.0 else base_c[0]
                    eff_cond_vec = [c_eff, base_c[1] * damp, base_c[2] * damp]
                    deconv_damped = True
                elif is_stretched:
                    eff_cond_vec = [base_c[0], base_c[1] * 0.45, base_c[2] * 0.45]
                    deconv_damped = True
    elif pre_stretch:
        ps_params = compute_invertible_prestretch_params(work, target_bg=target_bg, linked=True)
        infer_input = apply_stf_params(work, ps_params)

    return {
        "work": work,
        "infer_input": infer_input,
        "ps_params": ps_params,
        "norm_params": norm_params,
        "domain_info": domain_info,
        "orig_cond_vec": [float(v) for v in cond_vec] if cond_vec is not None else None,
        "eff_cond_vec": eff_cond_vec,
        "min_dyn_snr": min_dyn_snr,
        "deconv_damped": deconv_damped,
        "is_stretched": is_stretched,
        "eff_task_low": eff_task_low,
        "eff_rgb_mode": eff_rgb_mode,
        "eff_domain_mode": eff_domain_mode,
    }


def _finalize_ai_output(
    merged: np.ndarray,
    prep: dict[str, Any],
    *,
    blend_amount: float,
) -> np.ndarray:
    from backend.engine.stf import inverse_stf_params

    work = prep["work"]
    norm_params = prep["norm_params"]
    ps_params = prep["ps_params"]
    eff_task_low = prep["eff_task_low"]
    min_dyn_snr = prep["min_dyn_snr"]
    is_stretched = prep["is_stretched"]

    if norm_params is not None:
        denorm = _denormalize_linear_from_ai(merged, norm_params)
        if eff_task_low in ("starless", "starsep"):
            if denorm.ndim == 2:
                min_in = float(np.min(work))
                if min_in >= 0.0:
                    floor_val = np.float32(max(0.0, min_in - 2.0 * float(norm_params[0][2])))
                    denorm = np.maximum(denorm, floor_val)
            else:
                for idx in range(denorm.shape[2]):
                    ch_in = work[:, :, idx]
                    min_in = float(np.min(ch_in))
                    if min_in >= 0.0:
                        floor_val = np.float32(max(0.0, min_in - 2.0 * float(norm_params[idx][2])))
                        denorm[:, :, idx] = np.maximum(denorm[:, :, idx], floor_val)
        elif eff_task_low == "deconv" and ((min_dyn_snr is not None and min_dyn_snr < 15.0) or is_stretched):
            if denorm.ndim == 2:
                max_in = float(np.max(work))
                min_in = float(np.min(work))
                bg_i, _, sig_i, _ = norm_params[0]
                hi_cap = max_in + 0.25 * max(max_in - bg_i, 0.0)
                lo_cap = min_in - 3.0 * sig_i
                denorm = np.clip(denorm, lo_cap, hi_cap)
            else:
                for idx in range(denorm.shape[2]):
                    ch_in = work[:, :, idx]
                    max_in = float(np.max(ch_in))
                    min_in = float(np.min(ch_in))
                    bg_i, _, sig_i, _ = norm_params[idx]
                    hi_cap = max_in + 0.25 * max(max_in - bg_i, 0.0)
                    lo_cap = min_in - 3.0 * sig_i
                    denorm[:, :, idx] = np.clip(denorm[:, :, idx], lo_cap, hi_cap)
        merged = np.clip(denorm, 0.0, 1.0).astype(np.float32)
    elif ps_params is not None:
        merged = inverse_stf_params(merged, ps_params)
    amt = float(np.clip(blend_amount, 0.0, 1.0))
    return np.clip(work * (1.0 - amt) + merged * amt, 0.0, 1.0).astype(np.float32)


def _resolve_psf_map(work: np.ndarray, psf_map: np.ndarray | None) -> tuple[np.ndarray, dict[str, Any]]:
    if psf_map is not None:
        p_arr = np.asarray(psf_map, dtype=np.float32)
        if p_arr.ndim == 3 and p_arr.shape[0] == 3 and p_arr.shape[1:] == work.shape[:2]:
            return np.transpose(p_arr, (1, 2, 0)).astype(np.float32, copy=False), {"external": True}
        if p_arr.ndim == 3 and p_arr.shape[:2] == work.shape[:2] and p_arr.shape[2] == 3:
            return p_arr, {"external": True}
        raise ValueError(f"Invalid psf_map shape {p_arr.shape} for image shape {work.shape}")
    return estimate_psf_field_hwc(work)


def _guard_rgb_deconv_cogate(
    orig_cond_vec: Sequence[float] | None,
    eff_cond_vec: Sequence[float] | None,
    *,
    expected_c: int,
    eff_task_low: str,
    deconv_damped: bool,
) -> tuple[list[float] | None, bool]:
    """Prevent stretched/low-SNR damping from inadvertently opening CorrectOnlyAdapter on 3-ch RGB Deconv."""
    if expected_c != 3 or eff_task_low != "deconv" or not deconv_damped or eff_cond_vec is None or len(eff_cond_vec) < 3:
        return (list(eff_cond_vec) if eff_cond_vec is not None else None), False
    base_c = list(orig_cond_vec) if (orig_cond_vec is not None and len(orig_cond_vec) >= 3) else [1.0, 0.85, 0.65]
    c_eff, s_star, s_non = float(eff_cond_vec[0]), float(eff_cond_vec[1]), float(eff_cond_vec[2])
    if max(float(base_c[1]), float(base_c[2])) >= 0.5 and max(s_star, s_non) < 0.5:
        max_damped = max(s_star, s_non)
        if max_damped > 1e-6:
            scale_up = 0.5 / max_damped
            s_star = min(1.0, s_star * scale_up)
            s_non = min(1.0, s_non * scale_up)
            c_eff *= max(0.25, 1.0 / scale_up)
        else:
            s_star = 0.5 if float(base_c[1]) >= float(base_c[2]) else 0.0
            s_non = 0.5 if float(base_c[2]) > float(base_c[1]) else 0.0
            c_eff *= 0.25
        return [c_eff, s_star, s_non], True
    return list(eff_cond_vec), False


def _append_v30_runtime_advisories(
    meta: dict[str, Any],
    *,
    expected_c: int,
    eff_task_low: str,
    psf_info: dict[str, Any] | None,
    cond_vec: Sequence[float] | None,
    co_gate_guarded: bool = False,
) -> None:
    if co_gate_guarded:
        meta["co_gate_guarded"] = True
    if eff_task_low == "denoise" and cond_vec is not None and len(cond_vec) >= 3 and float(cond_vec[2]) > 0.0:
        meta["structured_denoise_non_photometric"] = True
        meta.setdefault("warnings", []).append(
            "已开启 CMOS 条纹/斑驳抑制（美学模式、非测光保真，高档位会衰减星点流量）；科学测光请将该滑块保持为 0。"
        )
    _append_extreme_coma_advisory(meta, expected_c=expected_c, eff_task_low=eff_task_low, psf_info=psf_info)


def _append_extreme_coma_advisory(
    meta: dict[str, Any],
    *,
    expected_c: int,
    eff_task_low: str,
    psf_info: dict[str, Any] | None,
) -> None:
    if (
        expected_c == 3
        and eff_task_low == "deconv"
        and psf_info is not None
        and int(psf_info.get("n_stars_used", 0)) >= 4
        and float(psf_info.get("corner_ellipticity", 0.0)) >= 0.35
    ):
        ce = float(psf_info["corner_ellipticity"])
        meta["extreme_coma_detected"] = True
        meta.setdefault("warnings", []).append(
            f"检测到较强边角彗差/像散 (corner_e={ce:.2f})，极端边角场景建议改用 OpenAstroAI Deconv Mono+PSF 以获得更彻底的圆度校正。"
        )


def run_coreml_tiled(
    data: np.ndarray,
    model_path: str | Path,
    tile_size: int = 512,
    overlap: int = 32,
    blend_amount: float = 1.0,
    pre_stretch: bool = False,
    target_bg: float = 0.22,
    guard_margin: int = 0,
    auto_linear_norm: bool = False,
    cond_vec: Sequence[float] | None = None,
    cond_input_name: str | None = None,
    per_channel_mono: bool = True,
    task: str | None = None,
    rgb_mode: str = "independent",
    domain_mode: str = "auto",
    psf_input_name: str | None = None,
    psf_map: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run native Apple Silicon CoreML FP16 tiled inference via coremltools."""
    t0 = time.perf_counter()
    prep = _prepare_ai_inputs(
        data,
        auto_linear_norm=auto_linear_norm,
        pre_stretch=pre_stretch,
        target_bg=target_bg,
        rgb_mode=rgb_mode,
        domain_mode=domain_mode,
        cond_vec=cond_vec,
        task=task,
    )
    work = prep["work"]
    infer_input = prep["infer_input"]
    eff_cond_vec = prep["eff_cond_vec"]
    eff_task_low = prep["eff_task_low"]

    mlmodel, spec_info = _open_coreml_model(model_path)
    inputs_meta = spec_info["inputs"]
    inp_meta = inputs_meta[0]
    out_name = spec_info["outputs"][0]["name"]

    psf_meta: dict[str, Any] | None = None
    cond_meta: dict[str, Any] | None = None
    if len(inputs_meta) > 1:
        extra_inputs = list(inputs_meta[1:])
        target_psf_name = psf_input_name or "psf_map"
        for item in extra_inputs:
            if item["name"] == target_psf_name or (psf_input_name is None and "psf" in item["name"].lower() and len(item["shape"]) == 4):
                psf_meta = item
                break
        remaining = [item for item in extra_inputs if item is not psf_meta]
        if cond_input_name:
            for item in remaining:
                if item["name"] == cond_input_name:
                    cond_meta = item
                    break
        if cond_meta is None and remaining:
            cond_meta = remaining[0]

    in_shape = inp_meta["shape"]
    expected_c = int(in_shape[1]) if len(in_shape) == 4 and in_shape[1] in (1, 3) else (3 if infer_input.ndim == 3 else 1)
    eff_ts = int(in_shape[2]) if len(in_shape) == 4 and in_shape[2] >= 32 else int(tile_size)
    eff_cond_vec, co_gate_guarded = _guard_rgb_deconv_cogate(
        prep["orig_cond_vec"],
        eff_cond_vec,
        expected_c=expected_c,
        eff_task_low=eff_task_low,
        deconv_damped=bool(prep["deconv_damped"]),
    )

    eff_gm = max(0, min(int(guard_margin), eff_ts // 6))
    max_ov = (eff_ts // 2 - 1) if eff_gm > 0 else (eff_ts // 3)
    eff_ov = max(8, min(max_ov, int(overlap)))
    if eff_gm > 0 and 2 * eff_gm >= eff_ov:
        eff_gm = max(0, (eff_ov - 8) // 2)

    psf_hwc: np.ndarray | None = None
    psf_info: dict[str, Any] | None = None
    if psf_meta is not None:
        psf_hwc, psf_info = _resolve_psf_map(work, psf_map)
    eff_cond_vec, co_gate_guarded = _guard_rgb_deconv_cogate(
        prep["orig_cond_vec"],
        eff_cond_vec,
        expected_c=expected_c,
        eff_task_low=eff_task_low,
        deconv_damped=bool(prep["deconv_damped"]),
    )

    cond_arr = _build_cond_batch_from_shape(cond_meta["shape"], eff_cond_vec, 1) if cond_meta is not None else None

    def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray:
        was_mono = tile.ndim == 2
        psf_nchw = (
            np.transpose(psf_tile, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)
            if (psf_meta is not None and psf_tile is not None)
            else None
        )
        if expected_c == 1 and not was_mono and per_channel_mono:
            n_ch = tile.shape[2]
            out_ch = np.empty_like(tile, dtype=np.float32)
            for c in range(n_ch):
                feed: dict[str, Any] = {inp_meta["name"]: tile[:, :, c][np.newaxis, np.newaxis, :, :].astype(np.float32)}
                if cond_meta is not None and cond_arr is not None:
                    feed[cond_meta["name"]] = cond_arr
                if psf_meta is not None and psf_nchw is not None:
                    feed[psf_meta["name"]] = psf_nchw
                pred = np.asarray(mlmodel.predict(feed)[out_name], dtype=np.float32)
                out_ch[:, :, c] = pred[0, 0] if pred.ndim == 4 else pred[0]
            if not auto_linear_norm:
                out_ch = np.clip(out_ch, 0.0, 1.0)
            return out_ch

        t_in = tile
        if expected_c == 3 and was_mono:
            t_in = np.repeat(t_in[..., np.newaxis], 3, axis=2)
        elif expected_c == 1 and not was_mono:
            t_in = (0.2126 * t_in[..., 0] + 0.7152 * t_in[..., 1] + 0.0722 * t_in[..., 2]).astype(np.float32)

        arr = (
            t_in[np.newaxis, np.newaxis, :, :]
            if t_in.ndim == 2
            else np.transpose(t_in, (2, 0, 1))[np.newaxis, :, :, :]
        ).astype(np.float32)
        feed = {inp_meta["name"]: arr}
        if cond_meta is not None and cond_arr is not None:
            feed[cond_meta["name"]] = cond_arr
        if psf_meta is not None and psf_nchw is not None:
            feed[psf_meta["name"]] = psf_nchw
        pred = np.asarray(mlmodel.predict(feed)[out_name], dtype=np.float32)
        out_arr = np.transpose(pred[0], (1, 2, 0)) if pred.ndim == 4 else pred[0]
        if out_arr.ndim == 3 and out_arr.shape[2] == 1:
            out_arr = out_arr[..., 0]
        if was_mono and out_arr.ndim == 3:
            out_arr = (0.2126 * out_arr[..., 0] + 0.7152 * out_arr[..., 1] + 0.0722 * out_arr[..., 2]).astype(np.float32)
        elif not was_mono and out_arr.ndim == 2:
            out_arr = np.repeat(out_arr[..., np.newaxis], 3, axis=2)
        if not auto_linear_norm:
            out_arr = np.clip(out_arr, 0.0, 1.0)
        return out_arr.astype(np.float32, copy=False)

    merged, tiles_run = tiled_blend_apply(
        infer_input,
        _infer_tile,
        tile_size=eff_ts,
        overlap=eff_ov,
        guard_margin=eff_gm,
        clip_output=not auto_linear_norm,
        aux_map=psf_hwc,
    )
    blended = _finalize_ai_output(merged, prep, blend_amount=blend_amount)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    meta: dict[str, Any] = {
        "engine": "coreml",
        "provider": "CoreMLNativeFP16",
        "layout": "NCHW",
        "in_channels": int(expected_c),
        "tile_size": eff_ts,
        "overlap": int(eff_ov),
        "guard_margin": int(eff_gm),
        "tiles_run": tiles_run,
        "elapsed_ms": elapsed_ms,
        "pre_stretch": bool(pre_stretch and not auto_linear_norm),
        "auto_linear_norm": bool(auto_linear_norm),
        "rgb_mode": prep["eff_rgb_mode"],
        "domain_mode": prep["eff_domain_mode"],
        "per_channel_mono": bool(per_channel_mono),
    }
    if prep["domain_info"] is not None:
        meta["domain_check"] = prep["domain_info"]
        meta["warnings"] = list(prep["domain_info"]["warnings"])
    if prep["min_dyn_snr"] is not None:
        meta["dynamic_snr"] = round(float(prep["min_dyn_snr"]), 3)
    if prep["deconv_damped"]:
        meta["deconv_damped"] = True
    if cond_meta is not None and cond_arr is not None:
        meta["cond_vec"] = [float(v) for v in cond_arr[0]]
    if psf_info is not None:
        meta["psf_field"] = psf_info
    if prep["ps_params"] is not None:
        meta["pre_stretch_midtones"] = prep["ps_params"]["midtones"]
    _append_v30_runtime_advisories(
        meta,
        expected_c=expected_c,
        eff_task_low=eff_task_low,
        psf_info=psf_info,
        cond_vec=meta.get("cond_vec"),
        co_gate_guarded=co_gate_guarded,
    )
    return blended, meta


def run_onnx_tiled(
    data: np.ndarray,
    model_source: bytes | str | Path,
    tile_size: int = 256,
    overlap: int = 32,
    prefer_coreml: bool = True,
    blend_amount: float = 1.0,
    pre_stretch: bool = False,
    target_bg: float = 0.22,
    guard_margin: int = 0,
    auto_linear_norm: bool = False,
    cond_vec: Sequence[float] | None = None,
    cond_input_name: str | None = None,
    per_channel_mono: bool = True,
    task: str | None = None,
    rgb_mode: str = "independent",
    domain_mode: str = "auto",
    psf_input_name: str | None = None,
    psf_map: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run tiled float32 inference using an ONNX model with optional CoreML acceleration, spatial PSF map, & invertible normalization."""
    t0 = time.perf_counter()
    prep = _prepare_ai_inputs(
        data,
        auto_linear_norm=auto_linear_norm,
        pre_stretch=pre_stretch,
        target_bg=target_bg,
        rgb_mode=rgb_mode,
        domain_mode=domain_mode,
        cond_vec=cond_vec,
        task=task,
    )
    work = prep["work"]
    infer_input = prep["infer_input"]
    eff_cond_vec = prep["eff_cond_vec"]
    eff_task_low = prep["eff_task_low"]

    sess, active_provider = _open_session(model_source, prefer_coreml=prefer_coreml)
    inputs_meta = sess.get_inputs()
    inp_meta = inputs_meta[0]
    out_meta = sess.get_outputs()[0]
    psf_meta: Any = None
    cond_meta: Any = None
    if len(inputs_meta) > 1:
        extra_inputs = list(inputs_meta[1:])
        target_psf_name = psf_input_name or "psf_map"
        for item in extra_inputs:
            if item.name == target_psf_name or (psf_input_name is None and "psf" in item.name.lower() and len(item.shape) == 4):
                psf_meta = item
                break
        remaining = [item for item in extra_inputs if item is not psf_meta]
        if cond_input_name:
            for item in remaining:
                if item.name == cond_input_name:
                    cond_meta = item
                    break
        if cond_meta is None and remaining:
            cond_meta = remaining[0]

    in_shape = list(inp_meta.shape)

    # Detect layout (NCHW vs NHWC) and fixed spatial size if non-dynamic
    layout = "NCHW"
    expected_c = 3 if infer_input.ndim == 3 else 1
    eff_ts = int(tile_size)
    if len(in_shape) == 4:
        c1, c3 = in_shape[1], in_shape[3]
        if isinstance(c3, int) and c3 in (1, 3) and not (isinstance(c1, int) and c1 in (1, 3)):
            layout = "NHWC"
            expected_c = c3
            if isinstance(in_shape[1], int) and in_shape[1] >= 32:
                eff_ts = in_shape[1]
        else:
            layout = "NCHW"
            if isinstance(c1, int) and c1 in (1, 3):
                expected_c = c1
            if isinstance(in_shape[2], int) and in_shape[2] >= 32:
                eff_ts = in_shape[2]

    psf_hwc: np.ndarray | None = None
    psf_info: dict[str, Any] | None = None
    if psf_meta is not None:
        psf_hwc, psf_info = _resolve_psf_map(work, psf_map)
    eff_cond_vec, co_gate_guarded = _guard_rgb_deconv_cogate(
        prep["orig_cond_vec"],
        eff_cond_vec,
        expected_c=expected_c,
        eff_task_low=eff_task_low,
        deconv_damped=bool(prep["deconv_damped"]),
    )

    def _format_psf_batch(psf_tile: np.ndarray, batch_size: int) -> np.ndarray:
        if layout == "NCHW":
            arr = np.transpose(psf_tile, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)
        else:
            arr = psf_tile[np.newaxis, :, :, :].astype(np.float32)
        if batch_size > 1:
            return np.repeat(arr, batch_size, axis=0)
        return arr

    def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray:
        was_mono = tile.ndim == 2
        if expected_c == 1 and not was_mono and per_channel_mono:
            n_ch = tile.shape[2]
            if layout == "NCHW":
                arr = np.transpose(tile, (2, 0, 1))[:, np.newaxis, :, :].astype(np.float32)
            else:
                arr = np.transpose(tile, (2, 0, 1))[:, :, :, np.newaxis].astype(np.float32)
            feed: dict[str, Any] = {inp_meta.name: arr}
            if cond_meta is not None:
                feed[cond_meta.name] = _build_cond_batch(cond_meta, eff_cond_vec, n_ch)
            if psf_meta is not None and psf_tile is not None:
                feed[psf_meta.name] = _format_psf_batch(psf_tile, n_ch)
            pred = sess.run([out_meta.name], feed)[0]
            if layout == "NCHW":
                out_arr = np.transpose(pred[:, 0, :, :], (1, 2, 0))
            else:
                out_arr = np.transpose(pred[:, :, :, 0], (1, 2, 0))
            if not auto_linear_norm:
                out_arr = np.clip(out_arr, 0.0, 1.0)
            return out_arr.astype(np.float32, copy=False)

        t_in = tile
        if expected_c == 3 and was_mono:
            t_in = np.repeat(t_in[..., np.newaxis], 3, axis=2)
        elif expected_c == 1 and not was_mono:
            t_in = (0.2126 * t_in[..., 0] + 0.7152 * t_in[..., 1] + 0.0722 * t_in[..., 2]).astype(np.float32)

        if layout == "NCHW":
            arr = (
                t_in[np.newaxis, np.newaxis, :, :]
                if t_in.ndim == 2
                else np.transpose(t_in, (2, 0, 1))[np.newaxis, :, :, :]
            ).astype(np.float32)
        else:
            arr = (
                t_in[np.newaxis, :, :, np.newaxis]
                if t_in.ndim == 2
                else t_in[np.newaxis, :, :, :]
            ).astype(np.float32)

        feed = {inp_meta.name: arr}
        if cond_meta is not None:
            feed[cond_meta.name] = _build_cond_batch(cond_meta, eff_cond_vec, 1)
        if psf_meta is not None and psf_tile is not None:
            feed[psf_meta.name] = _format_psf_batch(psf_tile, 1)
        pred = sess.run([out_meta.name], feed)[0]
        if layout == "NCHW":
            out_arr = np.transpose(pred[0], (1, 2, 0)) if pred.ndim == 4 else pred[0]
        else:
            out_arr = pred[0]

        if out_arr.ndim == 3 and out_arr.shape[2] == 1:
            out_arr = out_arr[..., 0]
        if was_mono and out_arr.ndim == 3:
            out_arr = (0.2126 * out_arr[..., 0] + 0.7152 * out_arr[..., 1] + 0.0722 * out_arr[..., 2]).astype(np.float32)
        elif not was_mono and out_arr.ndim == 2:
            out_arr = np.repeat(out_arr[..., np.newaxis], 3, axis=2)
        if not auto_linear_norm:
            out_arr = np.clip(out_arr, 0.0, 1.0)
        return out_arr.astype(np.float32, copy=False)

    merged, tiles_run = tiled_blend_apply(
        infer_input,
        _infer_tile,
        tile_size=eff_ts,
        overlap=overlap,
        guard_margin=guard_margin,
        clip_output=not auto_linear_norm,
        aux_map=psf_hwc,
    )
    blended = _finalize_ai_output(merged, prep, blend_amount=blend_amount)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    meta: dict[str, Any] = {
        "engine": "onnxruntime",
        "provider": active_provider,
        "layout": layout,
        "in_channels": int(expected_c),
        "tile_size": eff_ts,
        "overlap": int(overlap),
        "guard_margin": int(guard_margin),
        "tiles_run": tiles_run,
        "elapsed_ms": elapsed_ms,
        "pre_stretch": bool(pre_stretch and not auto_linear_norm),
        "auto_linear_norm": bool(auto_linear_norm),
        "rgb_mode": prep["eff_rgb_mode"],
        "domain_mode": prep["eff_domain_mode"],
        "per_channel_mono": bool(per_channel_mono),
    }
    if prep["domain_info"] is not None:
        meta["domain_check"] = prep["domain_info"]
        meta["warnings"] = list(prep["domain_info"]["warnings"])
    if prep["min_dyn_snr"] is not None:
        meta["dynamic_snr"] = round(float(prep["min_dyn_snr"]), 3)
    if prep["deconv_damped"]:
        meta["deconv_damped"] = True
    if cond_meta is not None:
        meta["cond_vec"] = [float(v) for v in _build_cond_batch(cond_meta, eff_cond_vec, 1)[0]]
    if psf_info is not None:
        meta["psf_field"] = psf_info
    if prep["ps_params"] is not None:
        meta["pre_stretch_midtones"] = prep["ps_params"]["midtones"]
    _append_v30_runtime_advisories(
        meta,
        expected_c=expected_c,
        eff_task_low=eff_task_low,
        psf_info=psf_info,
        cond_vec=meta.get("cond_vec"),
        co_gate_guarded=co_gate_guarded,
    )
    return blended, meta


def run_ai_task(
    data: np.ndarray,
    task: str = "starless",
    model_name: str = "builtin",
    tile_size: int | None = None,
    overlap: int | None = None,
    blend_amount: float = 1.0,
    prefer_coreml: bool = True,
    pre_stretch: bool = False,
    profile: str | None = None,
    target_bg: float = 0.22,
    cond_vec: Sequence[float] | None = None,
    guard_margin: int | None = None,
    auto_linear_norm: bool | None = None,
    rgb_mode: str | None = None,
    domain_mode: str | None = None,
    psf_map: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run local ONNX tiled inference or builtin physical fallback engine."""
    from backend.engine.stf import (
        apply_stf_params,
        compute_invertible_prestretch_params,
        inverse_stf_params,
    )

    discover_external_ai_manifests()
    prof = AI_MODEL_PROFILES.get(profile) if profile else None
    eff_task = task
    eff_pre = pre_stretch
    eff_bg = target_bg
    two_stage = False
    ext_onnx_path: str | None = None
    if prof is not None:
        eff_task = str(prof.get("task", task or "starless"))
        if not pre_stretch:
            eff_pre = bool(prof.get("pre_stretch", False))
        eff_bg = float(prof.get("target_bg", target_bg))
        two_stage = bool(prof.get("two_stage_residual", False))
        if prof.get("onnx_path"):
            ext_onnx_path = str(prof["onnx_path"])

    eff_ts = int(tile_size) if tile_size is not None else int(prof.get("tile_size", 256) if prof else 256)
    eff_ov = int(overlap) if overlap is not None else int(prof.get("overlap", 32) if prof else 32)
    eff_gm = int(guard_margin) if guard_margin is not None else int(prof.get("guard_margin", 0) if prof else 0)
    eff_auto_norm = bool(auto_linear_norm) if auto_linear_norm is not None else bool(prof.get("auto_linear_norm", False) if prof else False)
    eff_rgb_mode = (
        str(rgb_mode).strip().lower()
        if rgb_mode and str(rgb_mode).strip().lower() != "auto"
        else str(prof.get("rgb_mode", "independent") if prof else "independent")
    )
    eff_domain_mode = str(domain_mode).strip().lower() if domain_mode else "auto"
    eff_cond = (
        [float(v) for v in cond_vec]
        if cond_vec is not None
        else (list(prof["default_cond"]) if prof and prof.get("default_cond") is not None else None)
    )
    eff_cond_name = str(prof["cond_input_name"]) if prof and prof.get("cond_input_name") else None
    eff_psf_name = str(prof["psf_input_name"]) if prof and prof.get("psf_input_name") else None
    eff_prefer_coreml = prefer_coreml if (prof is None or "prefer_coreml_ep" not in prof) else bool(prof["prefer_coreml_ep"])

    work = np.clip(data.astype(np.float32, copy=False), 0.0, 1.0)
    mname = (model_name or "builtin").strip()

    # Check native CoreML .mlpackage route (20-30x faster on Apple Silicon!)
    coreml_target: Path | None = None
    if mname.lower().endswith(".mlpackage"):
        cand_ml = Path(mname)
        if not cand_ml.exists():
            cand_ml = MODEL_DIR / Path(mname).name
        if not cand_ml.exists():
            raise FileNotFoundError(f"未找到 CoreML 模型包: {mname}")
        coreml_target = cand_ml
    elif prefer_coreml and ct is not None and prof and prof.get("coreml_filename"):
        matches_profile_model = mname == "builtin" or Path(mname).name == str(prof.get("default_filename", ""))
        if matches_profile_model:
            cand_ml = MODEL_DIR / str(prof["coreml_filename"])
            if cand_ml.exists():
                coreml_target = cand_ml

    if coreml_target is not None:
        cm_ts = int(tile_size) if tile_size is not None else int(prof.get("coreml_tile_size", 512) if prof else 512)
        cm_ov = int(overlap) if overlap is not None else int(prof.get("coreml_overlap", eff_ov) if prof else eff_ov)
        cm_gm = int(guard_margin) if guard_margin is not None else int(prof.get("coreml_guard_margin", eff_gm) if prof else eff_gm)
        out_cm, meta_cm = run_coreml_tiled(
            work,
            coreml_target,
            tile_size=cm_ts,
            overlap=cm_ov,
            blend_amount=blend_amount,
            pre_stretch=eff_pre,
            target_bg=eff_bg,
            guard_margin=cm_gm,
            auto_linear_norm=eff_auto_norm,
            cond_vec=eff_cond,
            cond_input_name=eff_cond_name,
            task=eff_task,
            rgb_mode=eff_rgb_mode,
            domain_mode=eff_domain_mode,
            psf_input_name=eff_psf_name,
            psf_map=psf_map,
        )
        if two_stage:
            out_cm = _clean_stage2_micro_star_residuals(out_cm, work)
        meta_cm["model_name"] = coreml_target.name
        meta_cm["profile"] = profile or "custom"
        meta_cm["task"] = eff_task
        meta_cm["two_stage_residual"] = two_stage
        meta_cm["fallback_used"] = False
        return out_cm, meta_cm

    if ext_onnx_path and mname == "builtin" and Path(ext_onnx_path).exists():
        mname = ext_onnx_path
    elif mname == "builtin" and prof and prof.get("default_filename"):
        cand_path = MODEL_DIR / str(prof["default_filename"])
        if cand_path.exists():
            mname = str(cand_path)

    if mname and mname != "builtin":
        mpath = Path(mname)
        if not mpath.exists():
            mpath = MODEL_DIR / Path(mname).name
        if not mpath.exists():
            raise FileNotFoundError(f"未找到 ONNX 模型: {mname}")
        out_onnx, meta_onnx = run_onnx_tiled(
            work,
            mpath,
            tile_size=eff_ts,
            overlap=eff_ov,
            prefer_coreml=eff_prefer_coreml,
            blend_amount=blend_amount,
            pre_stretch=eff_pre,
            target_bg=eff_bg,
            guard_margin=eff_gm,
            auto_linear_norm=eff_auto_norm,
            cond_vec=eff_cond,
            cond_input_name=eff_cond_name,
            task=eff_task,
            rgb_mode=eff_rgb_mode,
            domain_mode=eff_domain_mode,
            psf_input_name=eff_psf_name,
            psf_map=psf_map,
        )
        if two_stage:
            out_onnx = _clean_stage2_micro_star_residuals(out_onnx, work)
        actual_sha = _file_sha256(mpath)
        meta_onnx["model_name"] = mpath.name
        meta_onnx["model_sha256"] = actual_sha
        meta_onnx["profile"] = profile or "custom"
        meta_onnx["task"] = eff_task
        meta_onnx["two_stage_residual"] = two_stage
        meta_onnx["fallback_used"] = False
        exp_sha = _hub_sha_by_filename().get(mpath.name, "")
        if exp_sha and actual_sha != exp_sha:
            meta_onnx["weight_outdated"] = True
            meta_onnx.setdefault("warnings", []).append(
                f"本地模型 {mpath.name} SHA-256 ({actual_sha[:12]}) 与最新仓库清单 ({exp_sha[:12]}) 不匹配，可能仍在运行旧版本权重，请重新下载更新。"
            )
        return out_onnx, meta_onnx

    t_norm = (eff_task or "starless").lower()
    if t_norm == "deconv":
        from backend.engine.bxt_lite import bxt_lite_deconvolution

        c_vals = eff_cond or [1.0, 0.85, 0.65]
        s_star = float(c_vals[1]) if len(c_vals) > 1 else 0.45
        s_non = float(c_vals[2]) if len(c_vals) > 2 else 0.40
        corr_only = (len(c_vals) >= 3) and (s_star <= 1e-4 and s_non <= 1e-4)
        out_bxt, bxt_meta = bxt_lite_deconvolution(
            work,
            correct_only=corr_only,
            sharpen_stars=s_star,
            sharpen_nonstellar=s_non,
        )
        amt = float(np.clip(blend_amount, 0.0, 1.0))
        blended_bxt = np.clip(work * (1.0 - amt) + out_bxt * amt, 0.0, 1.0).astype(np.float32)
        return blended_bxt, {
            "engine": "builtin_bxt_lite",
            "task": "deconv",
            "profile": profile or "custom",
            "tiles_run": 1,
            "pre_stretch": False,
            "auto_linear_norm": bool(eff_auto_norm),
            "fallback_used": True,
            **bxt_meta,
        }

    from backend.engine.background import gradient_correction
    from backend.engine.denoise_sharpen import mmt_denoise, separate_stars, unsharp_mask

    ps_params: dict[str, list[float]] | None = None
    infer_input = work
    if eff_pre:
        ps_params = compute_invertible_prestretch_params(work, target_bg=eff_bg, linked=True)
        infer_input = apply_stf_params(work, ps_params)

    if t_norm == "denoise":
        fn = lambda tile: mmt_denoise(tile, n_layers=3, amount=0.6)
    elif t_norm == "sharpen":
        fn = lambda tile: unsharp_mask(tile, sigma=1.6, amount=0.65, threshold=0.005, luminance_only=True)
    elif t_norm == "bg_extract":
        fn = lambda tile: gradient_correction(tile, scale=4.0, smoothness=0.6, structure_protection=0.8)[0]
    else:
        t_norm = "starless"
        fn = lambda tile: separate_stars(tile, sensitivity=3.5, halo_radius=3)[0]

    merged, tiles_run = tiled_blend_apply(infer_input, fn, tile_size=eff_ts, overlap=eff_ov)
    if ps_params is not None:
        merged = inverse_stf_params(merged, ps_params)
    if two_stage:
        merged = _clean_stage2_micro_star_residuals(merged, work)
    amt = float(np.clip(blend_amount, 0.0, 1.0))
    blended = np.clip(work * (1.0 - amt) + merged * amt, 0.0, 1.0).astype(np.float32)
    meta: dict[str, Any] = {
        "engine": "builtin_tiled",
        "task": t_norm,
        "profile": profile or "custom",
        "tile_size": int(eff_ts),
        "overlap": int(eff_ov),
        "tiles_run": tiles_run,
        "pre_stretch": bool(eff_pre),
        "two_stage_residual": two_stage,
        "fallback_used": True,
    }
    if ps_params is not None:
        meta["pre_stretch_midtones"] = ps_params["midtones"]
    return blended, meta


OPEN_SOURCE_MODEL_HUB: list[dict[str, str]] = [
    {
        "id": "graxpert_denoise_v3",
        "name": "GraXpert AI Denoise v3.0.2 (.onnx)",
        "profile": "graxpert_denoise",
        "task": "denoise",
        "filename": "graxpert_denoise_v3.0.2.onnx",
        "url": "https://github.com/Steffenhir/GraXpert/releases/download/3.0.2/denoise_ai_v3.0.2.onnx",
        "description": "开源深空卷积神经网络降噪权重（需配合 CoreML/ONNX 分块宿主与可逆 MTF 预拉伸）",
    },
    {
        "id": "graxpert_bg_v1",
        "name": "GraXpert AI Background Extraction v1.0.1 (.onnx)",
        "profile": "graxpert_bg",
        "task": "bg_extract",
        "filename": "graxpert_bg_v1.0.1.onnx",
        "url": "https://github.com/Steffenhir/GraXpert/releases/download/3.0.2/bge_ai_v1.0.1.onnx",
        "description": "开源神经网络背景光害提取模型，免手选控制点剥离非均匀渐变",
    },
    {
        "id": "cosmic_clarity_denoise_v6",
        "name": "Seti Astro CosmicClarity Denoise (.onnx)",
        "profile": "cosmic_clarity_denoise",
        "task": "denoise",
        "filename": "cosmic_clarity_denoise.onnx",
        "url": "",
        "description": "Seti Astro CosmicClarity 开源深空降噪模型 Profile（支持本地导入或 .astrolab_ai.json 热插拔）",
    },
    {
        "id": "cosmic_clarity_sharpen_v6",
        "name": "Seti Astro CosmicClarity Sharpen (.onnx)",
        "profile": "cosmic_clarity_sharpen",
        "task": "sharpen",
        "filename": "cosmic_clarity_sharpen.onnx",
        "url": "",
        "description": "Seti Astro CosmicClarity 开源星点与非恒星联合锐化 Profile（支持本地导入或 .astrolab_ai.json 热插拔）",
    },
    {
        "id": "cosmic_clarity_starless_v6",
        "name": "Seti Astro CosmicClarity StarRemoval (.onnx)",
        "profile": "cosmic_clarity_starless",
        "task": "starless",
        "filename": "cosmic_clarity_starless.onnx",
        "url": "",
        "description": "Seti Astro CosmicClarity 开源星云无损去星 Profile（可配合 two_stage_starless 二次残差清扫）",
    },
    {
        "id": "openastroai_denoise_v1",
        "name": "OpenAstroAI Denoise v2.1 (.onnx)",
        "profile": "openastroai_denoise",
        "task": "denoise",
        "filename": "AstroDenoiseNAFNet_fp32.onnx",
        "url": "https://github.com/OpenAstroLab/OpenAstroAI/releases/download/v2.1.0/AstroDenoiseNAFNet_fp32.onnx",
        "sha256": "4c524aaefd34877a44aea2a7c7419b295b29a23776f2b2c0e001959e7c693d5a",
        "description": "OpenAstroAI v2.1 Asinh 域测光保真降噪网络（默认 linked RGB 归一化 + detail=0.65，Apple Silicon 42MP 约 8 秒、含 FP16 安全变换）",
    },
    {
        "id": "openastroai_starsep_v1",
        "name": "OpenAstroAI StarSep Mono v3.0 (.onnx)",
        "profile": "openastroai_starsep",
        "task": "starless",
        "filename": "AstroStarSepNet_fp32.onnx",
        "url": "https://github.com/OpenAstroLab/OpenAstroAI/releases/download/v3.0.0/AstroStarSepNet_fp32.onnx",
        "sha256": "549fc1359578b8084fbbf3702b8a7f80b5012fade3102274563846967f169ef6",
        "description": "OpenAstroAI v3.0 512 多尺度上下文去星网络（过饱和星核残余 6.6% 干净 3×、长星芒 -16%、实拍 M13 召回大幅提升）",
    },
    {
        "id": "openastroai_starsep_rgb_v2",
        "name": "OpenAstroAI StarSep RGB v2.1 (.onnx)",
        "profile": "openastroai_starsep_rgb",
        "task": "starless",
        "filename": "AstroStarSepRGB_fp32.onnx",
        "url": "https://github.com/OpenAstroLab/OpenAstroAI/releases/download/v2.1.0/AstroStarSepRGB_fp32.onnx",
        "sha256": "b0e8eb12f88555327122a4069130ae615d1e146a5ba14aaae4d05a36aa5e5a6e",
        "description": "OpenAstroAI v2.1 原生 3 通道彩色去星网络（M51 测光色差 0.073 mag、0% 坑洞、100% 星点恢复，宽带 RGB 推荐）",
    },
    {
        "id": "openastroai_deconv_v1",
        "name": "OpenAstroAI Deconv Mono+PSF v2.1 (.onnx)",
        "profile": "openastroai_deconv",
        "task": "deconv",
        "filename": "AstroDeconvNAFNet_fp32.onnx",
        "url": "https://github.com/OpenAstroLab/OpenAstroAI/releases/download/v2.1.0/AstroDeconvNAFNet_fp32.onnx",
        "sha256": "0f44c45898302651bc878fc9f21a5d209fa199a9fe1d355feebfc77b983eb9c1",
        "description": "OpenAstroAI v2.1 单通道空变 PSF 先验反卷积网络（自动估计 2D PSF 场、实拍流量偏差 +0.08%、0% 假星）",
    },
    {
        "id": "openastroai_deconv_rgb_v2",
        "name": "OpenAstroAI Deconv RGB+PSF v3.0 (.onnx)",
        "profile": "openastroai_deconv_rgb",
        "task": "deconv",
        "filename": "AstroDeconvRGB_fp32.onnx",
        "url": "https://github.com/OpenAstroLab/OpenAstroAI/releases/download/v3.0.0/AstroDeconvRGB_fp32.onnx",
        "sha256": "8947830d118cee4b39d91cd59a6715a34ec288f52bd29a5779550d0186fd4e87",
        "description": "OpenAstroAI v3.0 原生 3 通道空变 PSF + Correct-Only 彗差适配器（纯 Correct-Only 边缘彗差降约 47%，常规锐化保持 v2.1 表现）",
    },
]


def download_onnx_model(
    model_id: str | None = None,
    url: str | None = None,
    filename: str | None = None,
    timeout: float = 60.0,
    fetcher: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Download, validate via onnxruntime (and optional SHA-256), and save an open-source ONNX model into models/."""
    entry: dict[str, str] | None = None
    if model_id:
        for item in OPEN_SOURCE_MODEL_HUB:
            if item["id"] == model_id:
                entry = item
                break
        if entry is None:
            raise ValueError(f"未知预置开源模型 ID: {model_id}")

    src_url = (url or (entry["url"] if entry else "")).strip()
    if not src_url.lower().startswith("https://"):
        raise ValueError("出于安全要求，仅允许从 HTTPS 源下载 .onnx 模型")
    fname = (filename or (entry["filename"] if entry else "") or Path(src_url.split("?")[0]).name or "downloaded.onnx").strip()

    if fetcher is not None:
        raw = fetcher(src_url)
    else:
        req = urllib.request.Request(src_url, headers={"User-Agent": "AstroLab/11.5"})
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = resp.read()
        expected_sha = (entry.get("sha256", "") if entry else "").strip().lower()
        if expected_sha:
            actual_sha = hashlib.sha256(raw).hexdigest().lower()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"模型校验失败 SHA-256 不匹配: expected {expected_sha}, got {actual_sha}"
                )

    meta = save_onnx_model(fname, raw)
    return {
        "model": meta,
        "source_url": src_url,
        "model_id": model_id,
        "profile": entry["profile"] if entry else "custom",
    }
