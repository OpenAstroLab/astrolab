"""Pure NumPy/SciPy preprocessing, PSF-field estimation, tiling, and runtime guardrails for AstroLab AI."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.ndimage import median_filter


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
    """Normalize ``(H, W)`` or ``(H, W, C)`` float32 linear data into OpenAstroAI domain."""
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
    """Estimate a smooth spatially varying ``(H, W, 3)`` PSF prior map ``[fwhm/8, e1, e2]``."""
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
            surf = coef[0] + coef[1] * nx + coef[2] * ny + coef[3] * (nx * nx) + coef[4] * (nx * ny) + coef[5] * (ny * ny)
            return np.clip(surf, lo, hi).astype(np.float32)

        f_map = _fit_surface(f_fit, 0.8, 12.0)
        e1_map = _fit_surface(e1_fit, -0.85, 0.85)
        e2_map = _fit_surface(e2_fit, -0.85, 0.85)
    else:
        f_map = np.full((h, w), med_f, dtype=np.float32)
        e1_map = np.full((h, w), np.clip(med_e1, -0.85, 0.85), dtype=np.float32)
        e2_map = np.full((h, w), np.clip(med_e2, -0.85, 0.85), dtype=np.float32)

    psf_hwc = np.stack(
        [np.clip(f_map / float(fwhm_norm_scale), 0.0, 1.5).astype(np.float32), e1_map, e2_map],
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
    cleaned = np.where(diff > (3.2 * sigma), med, stage1).astype(np.float32)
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
        pad_spec = ((gm, gm + pad_h), (gm, gm + pad_w)) if work.ndim == 2 else ((gm, gm + pad_h), (gm, gm + pad_w), (0, 0))
        padded = np.pad(work, pad_spec, mode="reflect")
    else:
        padded = work

    padded_aux: np.ndarray | None = None
    if aux_map is not None:
        aux_f = np.asarray(aux_map, dtype=np.float32)
        if aux_f.shape[:2] != (h, w):
            raise ValueError(f"aux_map spatial shape {aux_f.shape[:2]} != image shape {(h, w)}")
        if gm > 0 or pad_h > 0 or pad_w > 0:
            aux_pad = ((gm, gm + pad_h), (gm, gm + pad_w)) if aux_f.ndim == 2 else ((gm, gm + pad_h), (gm, gm + pad_w), (0, 0))
            padded_aux = np.pad(aux_f, aux_pad, mode="reflect")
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
        wy = _tile_weight_1d(ts, ov, y0 == 0, y0 + ts >= ph, guard_margin=gm)
        for x0 in xs:
            check_cancel()
            report_job_progress(
                0.15 + 0.75 * ((tiles_run + 1) / tot_tiles),
                "AI 滑窗分块推理",
                f"滑窗 {tiles_run + 1}/{tot_tiles}",
            )
            wx = _tile_weight_1d(ts, ov, x0 == 0, x0 + ts >= pw, guard_margin=gm)
            win = np.outer(wy, wx)

            tile = padded[y0 : y0 + ts, x0 : x0 + ts]
            raw_tile = (
                tile_fn(tile, padded_aux[y0 : y0 + ts, x0 : x0 + ts]).astype(np.float64)
                if padded_aux is not None
                else tile_fn(tile).astype(np.float64)
            )
            if not np.all(np.isfinite(raw_tile)):
                raise ValueError("AI 分块推理输出包含非有限像素 (NaN/Inf)，已中止提交")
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
    return merged[gm : gm + h, gm : gm + w].astype(np.float32), tiles_run


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _validate_finite_float(val: Any, name: str) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须为有限数值: {val!r}") from exc
    if not math.isfinite(fv) or abs(fv) > _FLOAT32_MAX:
        raise ValueError(f"{name} 包含非有限数值或超出 float32 范围 (NaN/Inf): {val!r}")
    return fv


def _validate_cond_vec(cond_vec: Sequence[Any] | None) -> list[float] | None:
    if cond_vec is None:
        return None
    return [_validate_finite_float(v, f"cond_vec[{idx}]") for idx, v in enumerate(cond_vec)]


def _resolve_effective_cond_vec(
    c_shape: Sequence[Any],
    cond_vec: Sequence[float] | None,
    *,
    task: str | None = None,
) -> tuple[list[float], list[float]]:
    """Resolve effective conditioning vector for a model input shape and return (vals, truncated_nonzero)."""
    inferred_dim = int(c_shape[1]) if (len(c_shape) >= 2 and isinstance(c_shape[1], int)) else None
    t_low = (task or "").strip().lower()
    truncated_nonzero: list[float] = []
    if cond_vec is not None:
        vals = _validate_cond_vec(cond_vec) or []
        if inferred_dim is not None and inferred_dim > 0:
            if len(vals) < inferred_dim:
                vals.extend([0.0] * (inferred_dim - len(vals)))
            elif len(vals) > inferred_dim:
                truncated_nonzero = [v for v in vals[inferred_dim:] if abs(v) > 1e-9]
                vals = vals[:inferred_dim]
    elif inferred_dim == 2:
        vals = [1.0, 0.65]
    elif inferred_dim == 3:
        vals = [1.0, 0.65, 0.0] if t_low == "denoise" else [1.0, 0.85, 0.65]
    elif inferred_dim is not None and inferred_dim > 0:
        vals = [1.0] * inferred_dim
    else:
        vals = [1.0]
    arr_f32 = np.asarray(vals, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError(f"cond_vec 转为 float32 后包含非有限数值: {vals!r}")
    canon_vals = [0.0 if float(v) == 0.0 else float(v) for v in arr_f32.tolist()]
    return canon_vals, truncated_nonzero


def _build_cond_batch_from_shape(
    c_shape: Sequence[Any],
    cond_vec: Sequence[float] | None,
    batch_size: int,
    *,
    task: str | None = None,
) -> np.ndarray:
    vals, _ = _resolve_effective_cond_vec(c_shape, cond_vec, task=task)
    row = np.array([vals], dtype=np.float32)
    if not np.all(np.isfinite(row)):
        raise ValueError(f"cond_vec float32 批次包含非有限数值: {vals!r}")
    return np.repeat(row, batch_size, axis=0)


def _build_cond_batch(
    cond_meta: Any,
    cond_vec: Sequence[float] | None,
    batch_size: int,
    *,
    task: str | None = None,
) -> np.ndarray:
    shape = cond_meta["shape"] if isinstance(cond_meta, dict) else list(cond_meta.shape)
    return _build_cond_batch_from_shape(shape, cond_vec, batch_size, task=task)


def _resolve_effective_tiling(
    tile_size: int,
    overlap: int,
    guard_margin: int,
    *,
    fixed_tile_size: int | None = None,
    tile_multiple: int = 1,
) -> tuple[int, int, int, list[str]]:
    """Compute consistent safe (tile_size, overlap, guard_margin) across ONNX and CoreML engines."""
    req_ts = max(32, int(tile_size))
    mult = max(1, int(tile_multiple))
    notes: list[str] = []
    if fixed_tile_size is not None and fixed_tile_size >= 32:
        eff_ts = int(fixed_tile_size)
        if req_ts != eff_ts:
            notes.append(f"模型固定输入尺寸为 {eff_ts}px，已自动忽略手动分块尺寸 {req_ts}px。")
    elif mult > 1 and (req_ts % mult) != 0:
        eff_ts = ((req_ts + mult - 1) // mult) * mult
        notes.append(f"分块尺寸 {req_ts}px 不是模型步幅 {mult} 的整数倍，已自动对齐至 {eff_ts}px。")
    else:
        eff_ts = req_ts
    req_gm = max(0, int(guard_margin))
    eff_gm = min(req_gm, eff_ts // 6)
    max_ov = (eff_ts // 2 - 1) if eff_gm > 0 else (eff_ts // 3)
    eff_ov = max(8, min(max_ov, int(overlap)))
    if eff_gm > 0 and 2 * eff_gm >= eff_ov:
        eff_gm = max(0, (eff_ov - 8) // 2)
    if eff_ov != int(overlap) or eff_gm != req_gm:
        notes.append(f"分块重叠/保护边界已按安全约束调整为 tile={eff_ts}, overlap={eff_ov}, guard={eff_gm}。")
    return eff_ts, eff_ov, eff_gm, notes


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

    _validate_finite_float(target_bg, "target_bg")
    raw_f32 = np.asarray(data, dtype=np.float32)
    if raw_f32.size == 0 or any(int(d) <= 0 for d in raw_f32.shape):
        raise ValueError(f"输入图像尺寸为空: {raw_f32.shape}")
    if not np.all(np.isfinite(raw_f32)):
        raise ValueError("输入图像包含非有限像素 (NaN/Inf)，无法执行 AI 推理")
    work = np.clip(raw_f32, 0.0, 1.0)
    eff_rgb_mode = (rgb_mode or "independent").strip().lower()
    if eff_rgb_mode not in ("independent", "linked"):
        raise ValueError(f"Unsupported rgb_mode: {rgb_mode!r} (expected 'independent' or 'linked')")
    eff_domain_mode = (domain_mode or "auto").strip().lower()
    if eff_domain_mode not in ("auto", "linear", "stretched"):
        raise ValueError(f"Unsupported domain_mode: {domain_mode!r} (expected 'auto', 'linear', or 'stretched')")

    ps_params: dict[str, list[float]] | None = None
    norm_params: list[tuple[float, float, float, float]] | None = None
    domain_info: dict[str, Any] | None = None
    eff_task_low = (task or "").lower()
    eff_cond_vec = _validate_cond_vec(cond_vec)
    if eff_task_low == "deconv" and eff_cond_vec is not None and len(eff_cond_vec) < 3:
        eff_cond_vec = eff_cond_vec + [0.0] * (3 - len(eff_cond_vec))
    orig_cond_vec = list(eff_cond_vec) if eff_cond_vec is not None else None
    min_dyn_snr: float | None = None
    deconv_damped = False
    infer_input = work
    is_stretched = False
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
                tail_c = list(base_c[3:])
                if min_dyn_snr < 15.0:
                    damp = float(np.clip((min_dyn_snr - 4.0) / 11.0, 0.0, 1.0))
                    if is_stretched:
                        damp = min(damp, 0.45)
                    c_eff = base_c[0] * float(np.clip(min_dyn_snr / 6.0, 0.25, 1.0)) if min_dyn_snr < 6.0 else base_c[0]
                    eff_cond_vec = [c_eff, base_c[1] * damp, base_c[2] * damp, *tail_c]
                    deconv_damped = True
                elif is_stretched:
                    eff_cond_vec = [base_c[0], base_c[1] * 0.45, base_c[2] * 0.45, *tail_c]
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
        "orig_cond_vec": orig_cond_vec,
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

    amt_f = _validate_finite_float(blend_amount, "blend_amount")
    if not np.all(np.isfinite(merged)):
        raise ValueError("AI 模型推理输出包含非有限像素 (NaN/Inf)，已中止提交")
    work = prep["work"]
    norm_params = prep["norm_params"]
    ps_params = prep["ps_params"]
    eff_task_low = prep["eff_task_low"]
    min_dyn_snr = prep["min_dyn_snr"]
    is_stretched = prep["is_stretched"]

    if norm_params is not None:
        denorm = _denormalize_linear_from_ai(merged, norm_params)
        if not np.all(np.isfinite(denorm)):
            raise ValueError("AI 模型反归一化输出包含非有限像素 (NaN/Inf)，已中止提交")
        if eff_task_low in ("starless", "starsep"):
            if denorm.ndim == 2:
                min_in = float(np.min(work))
                if min_in >= 0.0:
                    denorm = np.maximum(denorm, np.float32(max(0.0, min_in - 2.0 * float(norm_params[0][2]))))
            else:
                for idx in range(denorm.shape[2]):
                    min_in = float(np.min(work[:, :, idx]))
                    if min_in >= 0.0:
                        denorm[:, :, idx] = np.maximum(
                            denorm[:, :, idx], np.float32(max(0.0, min_in - 2.0 * float(norm_params[idx][2])))
                        )
        elif eff_task_low == "deconv" and ((min_dyn_snr is not None and min_dyn_snr < 15.0) or is_stretched):
            if denorm.ndim == 2:
                max_in, min_in = float(np.max(work)), float(np.min(work))
                bg_i, _, sig_i, _ = norm_params[0]
                denorm = np.clip(denorm, min_in - 3.0 * sig_i, max_in + 0.25 * max(max_in - bg_i, 0.0))
            else:
                for idx in range(denorm.shape[2]):
                    ch_in = work[:, :, idx]
                    max_in, min_in = float(np.max(ch_in)), float(np.min(ch_in))
                    bg_i, _, sig_i, _ = norm_params[idx]
                    denorm[:, :, idx] = np.clip(
                        denorm[:, :, idx], min_in - 3.0 * sig_i, max_in + 0.25 * max(max_in - bg_i, 0.0)
                    )
        merged = np.clip(denorm, 0.0, 1.0).astype(np.float32)
    elif ps_params is not None:
        merged = inverse_stf_params(merged, ps_params)
        if not np.all(np.isfinite(merged)):
            raise ValueError("AI 逆拉伸输出包含非有限像素 (NaN/Inf)，已中止提交")
    amt = float(np.clip(amt_f, 0.0, 1.0))
    out = np.clip(work * (1.0 - amt) + merged * amt, 0.0, 1.0).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("AI 混合结果包含非有限像素 (NaN/Inf)，已中止提交")
    return out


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
    tail_c = [float(v) for v in eff_cond_vec[3:]]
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
        return [c_eff, s_star, s_non, *tail_c], True
    return list(eff_cond_vec), False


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
