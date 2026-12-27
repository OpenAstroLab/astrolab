"""Unified recipe execution engine and 1-click Auto-Processing presets."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
import hashlib
import math
import re
import time
from typing import Any

import numpy as np

from backend.engine.image_wcs import _LOOKUP, fits_wcs_card_value, image_wcs, replace_image_wcs, transform_image_wcs
from backend.registry import get_process, run_registered_process

_WCS_LABEL_KEY_RE = re.compile(r"^WCSNAME[A-Z]?$")
_WCS_COMPUTED_PIX_KEY_RE = re.compile(r"^(?:CRPIX\d+[A-Z]?|PIXSCALE)$")
_WCS_MATRIX_KEY_RE = re.compile(r"^(?:(?:CD|PC)\d+_\d+|CDELT\d+)[A-Z]?$")


def _strip_lookup_cards(wcs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return image_wcs without FITS Paper IV distortion-table lookup keywords (D2IM*/CPDIS*/DP*/DQ*) (R26-P0-01)."""
    return {k: v for k, v in image_wcs(wcs or {}).items() if not _LOOKUP.fullmatch(k)}


def _wcs_lookup_digest(wcs: Mapping[str, Any] | None) -> str | None:
    """Compute a privacy-safe 64-bit digest over all active FITS distortion-table lookup cards (incl. AXISCORR in {1,2} with aux HDU & _WCS_AUX_HDU_HASH, ignoring inactive AXISCORR) (R26-P0-01, R31-P0-02)."""
    from backend.engine.image_wcs import _is_active_lookup_card

    wcs_map = image_wcs(wcs or {})
    has_aux = "_WCS_AUX_HDU_HASH" in wcs_map
    items = sorted(
        (str(k).strip().upper(), fits_wcs_card_value(str(k), v))
        for k, v in wcs_map.items()
        if str(k) == "_WCS_AUX_HDU_HASH" or _is_active_lookup_card(str(k), v, has_aux_hdu=has_aux)
    )
    if not items:
        return None
    h = hashlib.blake2b(digest_size=8)
    for ku, val in items:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            rep = f"{float(val):.15g}"
        else:
            rep = str(val).strip()
        h.update(f"{ku}={rep}\n".encode("utf-8"))
    return h.hexdigest()


def _wcs_matches_with_lookup(
    expected_wcs: Mapping[str, Any] | None,
    expected_lookup_digest: str | None,
    actual_wcs: Mapping[str, Any] | None,
) -> bool:
    """Verify both non-lookup WCS equivalence and exact distortion-table lookup digest parity (preventing cross-contamination between lookup-table and table-free FITS without exporting PII-bearing DP* cards) (R26-P0-01)."""
    actual_digest = _wcs_lookup_digest(actual_wcs)
    if expected_lookup_digest is not None:
        if actual_digest != str(expected_lookup_digest):
            return False
    elif actual_digest is not None:
        exp_digest = _wcs_lookup_digest(expected_wcs)
        if exp_digest != actual_digest:
            return False
    return _wcs_dicts_equivalent(_strip_lookup_cards(expected_wcs), _strip_lookup_cards(actual_wcs))


def _wcs_dicts_equivalent(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> bool:
    """Compare two FITS WCS header mappings with exact float64 equality on unmodified cards (CRVAL, SIP, PV, LONPOLE, etc.) and tight 1e-12 rounding tolerance only on transform-recomputed CRPIX/CD/PIXSCALE (R21-P0-05..R27-P0-03)."""
    da = {k: v for k, v in image_wcs(a or {}).items() if not _WCS_LABEL_KEY_RE.fullmatch(k)}
    db = {k: v for k, v in image_wcs(b or {}).items() if not _WCS_LABEL_KEY_RE.fullmatch(k)}
    if set(da.keys()) != set(db.keys()):
        return False
    for k in da:
        va = fits_wcs_card_value(k, da[k])
        vb = fits_wcs_card_value(k, db[k])
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            ku = str(k).strip().upper()
            fa, fb = float(va), float(vb)
            if _WCS_MATRIX_KEY_RE.fullmatch(ku):
                if not math.isclose(fa, fb, rel_tol=1e-12, abs_tol=1e-16):
                    return False
            elif _WCS_COMPUTED_PIX_KEY_RE.fullmatch(ku):
                if not math.isclose(fa, fb, rel_tol=1e-12, abs_tol=1e-12):
                    return False
            else:
                if fa != fb:
                    return False
        elif str(va).strip() != str(vb).strip():
            return False
    return True


def _recipe_needs_origin_fp(steps: list[dict[str, Any]]) -> bool:
    """Return True when any step carries an unsolved-origin expected_origin_fp guard (R25-P0-02)."""
    for step in steps:
        if not isinstance(step, dict):
            continue
        for fld in ("wcs_anchor", "fallback_wcs", "calibration_override_wcs"):
            obj = step.get(fld)
            if isinstance(obj, dict) and "expected_origin_fp" in obj:
                return True
    return False


def resolve_recipe_step_wcs_before(
    op: str,
    params: dict[str, Any],
    step: dict[str, Any],
    cur_shape: tuple[int, ...],
    cur_wcs: dict[str, Any],
    base_non_wcs: dict[str, Any],
    init_shape: list[int],
    orig_wcs: dict[str, Any],
    chain_sigs: list[list[Any]],
    *,
    target_was_solved: bool | None = None,
    orig_fp: str | None = None,
    target_has_prior_geometry: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, bool, tuple[list[Any], dict[str, Any], dict[str, Any]] | None]:
    """Resolve effective SPCC/SPFC run_params and calibration metadata without mutating target WCS (R20-P0-01..R25-P0-02)."""
    from backend.state import _has_any_celestial_wcs, _has_celestial_wcs, _normalize_sig_key

    if op not in ("spcc", "spfc") or "header" in params:
        return params, None, False, None

    orig_solved = _has_any_celestial_wcs(orig_wcs, tuple(init_shape))
    was_solved = orig_solved if target_was_solved is None else bool(target_was_solved or orig_solved)
    cur_key = _normalize_sig_key([init_shape, list(chain_sigs)])

    def _unsolved_origin_matches(obj: dict[str, Any]) -> bool:
        if target_has_prior_geometry:
            return False
        exp_ld = obj.get("expected_origin_lookup_digest")
        act_ld = _wcs_lookup_digest(orig_wcs)
        if exp_ld is not None or act_ld is not None:
            if exp_ld is None or act_ld != str(exp_ld):
                return False
        exp_fp = obj.get("expected_origin_fp")
        if exp_fp is not None:
            return orig_fp is not None and str(exp_fp) == str(orig_fp)
        return True

    # 1. Step-local calibration override: require matching chain, input WCS (incl. lookup digest), AND origin WCS (or unsolved origin fingerprint) (R20-P1-01..R26-P0-01)
    cal_ov = step.get("calibration_override_wcs")
    if (
        isinstance(cal_ov, dict)
        and isinstance(cal_ov.get("wcs"), dict)
        and _normalize_sig_key(cal_ov.get("key")) == cur_key
        and _wcs_matches_with_lookup(cal_ov.get("expected_input_wcs"), cal_ov.get("expected_input_lookup_digest"), cur_wcs)
    ):
        has_exp_orig = "expected_origin_wcs" in cal_ov
        exp_orig = cal_ov.get("expected_origin_wcs")
        if has_exp_orig and exp_orig is not None:
            exp_fp_ov = cal_ov.get("expected_origin_fp")
            fp_ok_ov = (orig_fp is not None and str(exp_fp_ov) == str(orig_fp)) if exp_fp_ov is not None else True
            ov_allowed = orig_solved and fp_ok_ov and _wcs_matches_with_lookup(exp_orig, cal_ov.get("expected_origin_lookup_digest"), orig_wcs)
        elif has_exp_orig and exp_orig is None:
            ov_allowed = (not was_solved) and _unsolved_origin_matches(cal_ov)
        else:
            ov_allowed = True
        if ov_allowed:
            ov_wcs = dict(cal_ov["wcs"])
            return {**params, "header": {**base_non_wcs, **ov_wcs}}, ov_wcs, True, (cur_key, dict(cur_wcs), dict(ov_wcs))

    # 2. Target document's own live WCS always takes precedence over unsolved-target fallback_wcs (R20-P0-01)
    if _has_celestial_wcs(cur_wcs, cur_shape):
        eff = dict(cur_wcs)
        return {**params, "header": {**base_non_wcs, **eff}}, eff, True, None

    # 3. Unsolved-target fallback WCS ONLY for untouched targets matching expected origin fingerprint (never corrupting a pre-flipped/different target!) (R19-P1-01..R25-P0-02)
    if not was_solved and not target_has_prior_geometry:
        fb_raw = step.get("fallback_wcs")
        if fb_raw is None:
            fb_raw = step.get("injected_wcs")
        fb_wcs: dict[str, Any] | None = None
        if isinstance(fb_raw, dict) and isinstance(fb_raw.get("wcs"), dict) and "key" in fb_raw:
            if (
                _normalize_sig_key(fb_raw.get("key")) == cur_key
                and _has_celestial_wcs(fb_raw["wcs"], cur_shape)
                and _unsolved_origin_matches(fb_raw)
            ):
                fb_wcs = dict(fb_raw["wcs"])
        elif isinstance(fb_raw, dict) and _has_celestial_wcs(fb_raw, cur_shape):
            # Legacy unscoped fallback dict: allow only on unmodified same-grid chains with no geometry/auto_crop steps
            no_grid_change = all(
                sig[1] not in ("geometry", "auto_crop") and sig[3] == sig[4] and (len(sig) < 6 or sig[5] is None)
                for sig in chain_sigs
            )
            if no_grid_change:
                fb_wcs = dict(fb_raw)
        if fb_wcs is not None:
            # Record exact cur_wcs (incl. scale-only PIXSCALE/EQUINOX) + anchored fb_wcs so identical edits & toggle off/on keep calibration (R22-P1-02, R22-P1-03)
            return {**params, "header": {**base_non_wcs, **fb_wcs}}, fb_wcs, True, (cur_key, dict(cur_wcs), dict(fb_wcs))

    if cur_wcs or base_non_wcs:
        return {**params, "header": {**base_non_wcs, **cur_wcs}}, {}, False, None
    return params, {}, False, None


def resolve_recipe_step_wcs_after(
    step: dict[str, Any],
    op: str,
    params: dict[str, Any],
    before_shape: tuple[int, ...],
    after_shape: tuple[int, ...],
    cur_wcs: dict[str, Any],
    meta: dict[str, Any] | None,
    masked: bool,
    init_shape: list[int],
    orig_wcs: dict[str, Any],
    chain_sigs: list[list[Any]],
    *,
    target_was_solved: bool | None = None,
    mask_digest: str | None = None,
    orig_fp: str | None = None,
    target_has_prior_geometry: bool = False,
) -> tuple[dict[str, Any], tuple[dict[str, Any], list[Any]] | None]:
    """Update live WCS after a recipe step and apply a step-scoped wcs_anchor ONLY when exact chain + transform + mask digest + origin match (R20-P0-02..R25-P0-02)."""
    from backend.state import _canonical_pixel_transform, _canonical_step_sig, _has_any_celestial_wcs, _normalize_sig_key

    pt = _canonical_pixel_transform(meta)
    inv_wcs = bool((meta or {}).get("invalidate_wcs", False))
    chain_sigs.append(
        _canonical_step_sig(
            True,
            op,
            params,
            before_shape[:2],
            after_shape[:2],
            pixel_transform=pt,
            invalidate_wcs=inv_wcs,
            masked=masked,
            mask_digest=mask_digest,
        )
    )
    next_wcs = transform_image_wcs(cur_wcs, before_shape, after_shape, meta, masked=masked)
    applied_anchor: tuple[dict[str, Any], list[Any]] | None = None

    cur_key = _normalize_sig_key([init_shape, list(chain_sigs)])
    wa = step.get("wcs_anchor")
    if (
        isinstance(wa, dict)
        and isinstance(wa.get("wcs"), dict)
        and _normalize_sig_key(wa.get("key")) == cur_key
    ):
        orig_solved = _has_any_celestial_wcs(orig_wcs, tuple(init_shape))
        was_solved = orig_solved if target_was_solved is None else bool(target_was_solved or orig_solved)
        exp_orig = wa.get("expected_origin_wcs")
        if wa.get("override") or exp_orig is not None:
            exp_fp_wa = wa.get("expected_origin_fp")
            fp_ok_wa = (orig_fp is not None and str(exp_fp_wa) == str(orig_fp)) if exp_fp_wa is not None else True
            anchor_allowed = orig_solved and fp_ok_wa and _wcs_matches_with_lookup(exp_orig, wa.get("expected_origin_lookup_digest"), orig_wcs)
        else:
            # Unsolved-origin anchors require untouched unsolved target matching expected_origin_fp AND lookup digest parity (rejecting pre-flipped/rotated/-TAB/different targets across API, batch, & CLI) (R25-P0-02, R28-P0-01)
            exp_ld_wa = wa.get("expected_origin_lookup_digest")
            act_ld_wa = _wcs_lookup_digest(orig_wcs)
            ld_ok_wa = (act_ld_wa == str(exp_ld_wa)) if (exp_ld_wa is not None or act_ld_wa is not None) else True
            exp_fp = wa.get("expected_origin_fp")
            fp_ok = (orig_fp is not None and str(exp_fp) == str(orig_fp)) if exp_fp is not None else True
            anchor_allowed = (not was_solved) and (not target_has_prior_geometry) and ld_ok_wa and fp_ok
        if anchor_allowed:
            if wa.get("preserve_lookup_cards"):
                drop_lk = {str(k).strip().upper() for k in (wa.get("drop_lookup_keys") or [])}
                existing_lookup = {
                    k: v for k, v in cur_wcs.items()
                    if _LOOKUP.fullmatch(k) and str(k).strip().upper() not in drop_lk
                }
                next_wcs = {**dict(wa["wcs"]), **existing_lookup}
            else:
                next_wcs = dict(wa["wcs"])
            applied_anchor = (dict(next_wcs), cur_key)

    return next_wcs, applied_anchor

AUTO_PRESETS: dict[str, dict[str, Any]] = {
    "broadband_nebula": {
        "name": "宽带星云 / 星系标准流程",
        "steps": [
            {"op": "gradient_correction", "label": "GC 自动去光害", "params": {"scale": 4.0, "smoothness": 0.6, "structure_protection": 0.8}},
            {"op": "spcc", "label": "SPCC 光谱色彩校准", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}},
            {"op": "mlt", "label": "MLT 小波降噪", "params": {}},
            {"op": "mas", "label": "MAS 多尺度自适应拉伸", "params": {"target_bg": 0.20, "aggressiveness": 0.65, "highlight_protect": 0.75, "color_preserve": 0.85}},
            {"op": "scnr", "label": "SCNR 去绿噪", "params": {"channel": "G", "amount": 0.8}},
            {"op": "curves", "label": "柔和 S 对比度曲线", "params": {"channel": "RGB", "points": [[0.0, 0.0], [0.18, 0.14], [0.55, 0.58], [1.0, 1.0]]}},
        ],
    },
    "narrowband_sho": {
        "name": "窄带哈勃色 (SHO) 一键出图",
        "steps": [
            {"op": "gradient_correction", "label": "GC 自动去光害", "params": {"scale": 4.0, "smoothness": 0.6, "structure_protection": 0.8}},
            {"op": "nbn", "label": "NBN 窄带标准化 (SHO)", "params": {"palette": "SHO", "oiii_boost": 1.45, "sii_boost": 1.25, "ha_boost": 1.0, "scnr_amount": 0.8}},
            {"op": "mlt", "label": "MLT 小波降噪", "params": {}},
            {"op": "mas", "label": "MAS 多尺度自适应拉伸", "params": {"target_bg": 0.18, "aggressiveness": 0.70, "highlight_protect": 0.75, "color_preserve": 0.75}},
            {"op": "lhe", "label": "LHE 局部微反差增强", "params": {"kernel_radius": 64, "contrast_limit": 2.0, "amount": 0.35}},
        ],
    },
    "galaxy_detail": {
        "name": "星系高分辨率细节增强流程",
        "steps": [
            {"op": "gradient_correction", "label": "GC 自动去光害", "params": {"scale": 4.0, "smoothness": 0.6, "structure_protection": 0.8}},
            {"op": "spcc", "label": "SPCC 光谱色彩校准", "params": {"white_ref": "spiral_galaxy", "sensor_profile": "generic_osc"}},
            {"op": "dynamic_psf_deconv", "label": "DynamicPSF 自动反卷积", "params": {"iterations": 8, "deringing": 0.015, "luminance_only": True}},
            {"op": "mmt", "label": "MMT 中值小波降噪", "params": {}},
            {"op": "mas", "label": "MAS 多尺度自适应拉伸", "params": {"target_bg": 0.18, "aggressiveness": 0.65, "highlight_protect": 0.85, "color_preserve": 0.85}},
            {"op": "hdrmt", "label": "HDRMT 核心防过曝", "params": {"n_layers": 6, "iterations": 1, "lightness_only": True, "amount": 0.55}},
        ],
    },
    "nightscape_milkyway": {
        "name": "广域银河星野一键精修",
        "steps": [
            {"op": "gradient_correction", "label": "护地 GC 去光害", "params": {"scale": 4.0, "smoothness": 0.7, "structure_protection": 0.85, "protect_ground": True}},
            {"op": "mas", "label": "MAS 自适应拉伸", "params": {"target_bg": 0.18, "aggressiveness": 0.60, "highlight_protect": 0.80, "color_preserve": 0.88}},
            {"op": "widefield_defringe", "label": "广域星点去紫蓝边", "params": {"purple_strength": 0.85, "blue_compress": 0.70, "protect_ha": True, "stars_only_mode": False}},
            {"op": "round_edge_stars", "label": "边缘星点彗差收圆", "params": {"strength": 0.80, "inner_radius": 0.55, "core_sigma": 1.2}},
            {"op": "thin_faint_stars", "label": "暗碎星稀疏减星", "params": {"amount": 0.55, "magnitude_pivot": 0.18}},
            {"op": "orton_dream_glow", "label": "Orton 双尺度电影柔光", "params": {"amount": 0.22, "radius_mid": 12.0, "radius_wide": 30.0, "star_bloom": 0.16}},
        ],
    },
}


def _rasterize_step_mask_array(
    data: np.ndarray,
    mask_spec: dict[str, Any],
    mask_inverted: bool,
) -> np.ndarray:
    """Rasterize an exported recipe step's mask_spec into a float32 mask array matching data.shape[:2]."""
    from backend.engine.mask import rasterize_mask_spec

    m_arr = rasterize_mask_spec(mask_spec, data.shape[:2], data=data)
    if mask_inverted:
        m_arr = np.where(m_arr >= 1.0, 0.0, np.where(m_arr <= 0.0, 1.0, 1.0 - m_arr)).astype(np.float32)
    return m_arr


def apply_single_step(
    data: np.ndarray,
    op: str,
    params: dict[str, Any] | None = None,
    *,
    mask_spec: dict[str, Any] | None = None,
    mask_inverted: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute one canonical processing operation via the centralized Process Registry (honoring optional exported mask_spec)."""
    spec = get_process(op)
    out, meta = run_registered_process(spec.id, data, params)
    out_f = np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)
    if mask_spec is not None:
        if not isinstance(mask_spec, dict) or not mask_spec:
            raise ValueError("无效的空 mask_spec")
        if out_f.shape[:2] == data.shape[:2]:
            from backend.state import _blend_exact_mask, _mask_array_digest

            m_arr = _rasterize_step_mask_array(data, mask_spec, mask_inverted)
            out_f = _blend_exact_mask(data.astype(np.float32, copy=False), out_f, m_arr)
            meta = {**meta, "_applied_mask_digest": _mask_array_digest(m_arr)}
    return out_f, meta


def execute_recipe(
    data: np.ndarray,
    steps: list[dict[str, Any]],
    *,
    header: MutableMapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run a list of recipe steps sequentially (honoring exported mask_spec/mask_inverted, Mapping/fits.Header headers, and chain-scoped WCS anchors) and return (result, execution_log)."""
    orig_wcs = image_wcs(header if isinstance(header, Mapping) else {})
    wcs = dict(orig_wcs)
    work = data.astype(np.float32, copy=True)
    init_shape = [int(work.shape[0]), int(work.shape[1])]
    orig_fp: str | None = None
    if _recipe_needs_origin_fp(steps):
        from backend.state import _image_content_fingerprint

        orig_fp = _image_content_fingerprint(work)
    chain_sigs: list[list[Any]] = []
    log: list[dict[str, Any]] = []
    base_non_wcs = (
        {k: v for k, v in header.items() if isinstance(k, str) and k not in orig_wcs}
        if isinstance(header, Mapping)
        else {}
    )
    for idx, step in enumerate(steps):
        raw_op = str(step.get("op", ""))
        op = get_process(raw_op).id
        params = dict(step.get("params") or {})
        run_params, _, _, _ = resolve_recipe_step_wcs_before(
            op, params, step, work.shape, wcs, base_non_wcs, init_shape, orig_wcs, chain_sigs,
            orig_fp=orig_fp,
        )
        raw_ms = step.get("mask_spec")
        if raw_ms is not None:
            if not isinstance(raw_ms, dict) or not raw_ms:
                raise ValueError("配方步骤的 mask_spec 无效（必须为非空对象）")
            mask_spec = raw_ms
        else:
            mask_spec = None
        mask_inv = bool(step.get("mask_inverted", False))
        t0 = time.perf_counter()
        before = work.shape
        work, meta = apply_single_step(work, op, run_params, mask_spec=mask_spec, mask_inverted=mask_inv)
        step_mask_digest = meta.pop("_applied_mask_digest", None)
        masked_flag = bool(mask_spec and work.shape[:2] == before[:2])
        wcs, _ = resolve_recipe_step_wcs_after(
            step, op, params, before, work.shape, wcs, meta, masked_flag, init_shape, orig_wcs, chain_sigs,
            mask_digest=step_mask_digest,
            orig_fp=orig_fp,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        log.append(
            {
                "step": idx + 1,
                "op": op,
                "label": step.get("label") or op,
                "elapsed_ms": dt_ms,
                "meta": meta,
            }
        )
    if header is not None:
        if isinstance(header, dict):
            updated_header = replace_image_wcs(header, wcs)
            header.clear()
            header.update(updated_header)
        elif isinstance(header, MutableMapping):
            old_wcs_keys = list(image_wcs(header).keys())
            for k in old_wcs_keys:
                if hasattr(header, "remove"):
                    header.remove(k, remove_all=True, ignore_missing=True)
                else:
                    header.pop(k, None)
            for k, v in wcs.items():
                header[k] = fits_wcs_card_value(k, v)
    return work, log
