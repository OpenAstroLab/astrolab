"""Local ONNX Runtime / CoreML Tiled Blending Inference Host for AstroLab."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.request

import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore[assignment]

try:
    import coremltools as ct
except Exception:  # pragma: no cover
    ct = None  # type: ignore[assignment]

from backend.engine.ai_catalog import (  # noqa: F401
    AI_MODEL_PROFILES,
    EXTERNAL_AI_MANIFESTS,
    OPEN_SOURCE_MODEL_HUB,
    _BUILTIN_AI_PROFILE_IDS,
    _COREML_SHA256_CACHE,
    _SHA256_CACHE,
    _coreml_matches_onnx_sha,
    _coreml_package_sha256,
    _dir_size_bytes,
    _file_sha256,
    _hub_sha_by_filename,
    _hub_sha_by_profile,
    _mlpackage_cache_key,
    _pb_bytes,
    _pb_int64,
    _pb_str,
    _pb_varint,
    _read_coreml_provenance,
    build_minimal_onnx_test_model,
)
from backend.engine.ai_preprocess import (  # noqa: F401
    _FLOAT32_MAX,
    _append_extreme_coma_advisory,
    _append_v30_runtime_advisories,
    _build_cond_batch,
    _build_cond_batch_from_shape,
    _clean_stage2_micro_star_residuals,
    _clipped_stats,
    _denormalize_linear_from_ai,
    _estimate_dark_sky_stats,
    _finalize_ai_output,
    _guard_rgb_deconv_cogate,
    _normalize_linear_for_ai,
    _prepare_ai_inputs,
    _resolve_effective_cond_vec,
    _resolve_effective_tiling,
    _resolve_psf_map,
    _tile_weight_1d,
    _validate_cond_vec,
    _validate_finite_float,
    detect_input_domain,
    estimate_psf_field_hwc,
    tiled_blend_apply,
)


def _resolve_model_dir() -> Path:
    user_dir = os.environ.get("ASTROLAB_USER_DATA_DIR")
    if user_dir:
        return Path(user_dir).expanduser().resolve() / "models"
    repo_models = Path(__file__).resolve().parents[2] / "models"
    if os.access(repo_models if repo_models.exists() else repo_models.parent, os.W_OK):
        return repo_models
    return Path.home() / "Library" / "Application Support" / "AstroLab" / "models"


MODEL_DIR = _resolve_model_dir()

_SESSION_CACHE_LOCK = threading.Lock()
_ORT_SESSION_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, str]] = OrderedDict()
_COREML_MODEL_CACHE: OrderedDict[tuple[str, str, str], tuple[Any, dict[str, Any]]] = OrderedDict()
_MAX_CACHED_SESSIONS = 1


def register_external_ai_manifest(spec: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]:
    """Register an external *.astrolab_ai.json model manifest into AI_MODEL_PROFILES (built-in IDs are reserved)."""
    mid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(spec.get("id", "")).strip())
    if not mid:
        raise ValueError("External AI manifest missing 'id'")
    if mid in _BUILTIN_AI_PROFILE_IDS:
        raise ValueError(f"外部 AI 清单禁止覆盖内置保留预设 ID: {mid}")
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


def _model_ref_info(path: Path) -> tuple[str, str | None]:
    """Return (portable_model_name, external_resolved_path): preserves subpaths inside MODEL_DIR & external absolute paths outside."""
    try:
        resolved = path.resolve()
        model_root = MODEL_DIR.resolve()
        if resolved.parent == model_root or model_root in resolved.parents:
            return resolved.relative_to(model_root).as_posix(), None
        return resolved.name, str(resolved)
    except OSError:
        return path.name, None


def _resolve_under_model_dir(name: str) -> Path | None:
    """Resolve a top-level or nested relative model path inside MODEL_DIR without permitting path traversal."""
    if not name or Path(name).is_absolute():
        return None
    try:
        root = MODEL_DIR.resolve()
        cand = (MODEL_DIR / name).resolve()
        if cand != root and root in cand.parents and cand.exists():
            return cand
    except OSError:
        pass
    fallback = MODEL_DIR / Path(name).name
    return fallback if fallback.exists() else None


def _release_os_heap_best_effort() -> None:
    try:
        from backend.engine.memory_guard import release_os_heap_arenas

        release_os_heap_arenas()
    except Exception:
        pass


def release_ai_inference_sessions() -> None:
    """Release idle cached ONNX Runtime / CoreML sessions and return freed arenas to the OS."""
    with _SESSION_CACHE_LOCK:
        evicted = bool(_ORT_SESSION_CACHE or _COREML_MODEL_CACHE)
        _ORT_SESSION_CACHE.clear()
        _COREML_MODEL_CACHE.clear()
    if evicted:
        _release_os_heap_best_effort()


def clear_ai_session_caches() -> None:
    """Clear cached ORT sessions, CoreML MLModel instances, and file/package digest caches."""
    release_ai_inference_sessions()
    _SHA256_CACHE.clear()
    _COREML_SHA256_CACHE.clear()


def get_onnx_runtime_info() -> dict[str, Any]:
    """Inspect onnxruntime / native CoreML availability and locally staged models."""
    hub_sha = _hub_sha_by_filename()
    coreml_expected_onnx: dict[str, str] = {}
    for cfg in AI_MODEL_PROFILES.values():
        cm_fn = str(cfg.get("coreml_filename") or "")
        df_fn = str(cfg.get("default_filename") or "")
        if cm_fn and df_fn and df_fn in hub_sha:
            coreml_expected_onnx[cm_fn.lower()] = hub_sha[df_fn]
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
                exp_src = coreml_expected_onnx.get(p.name.lower(), "")
                coreml_models.append(
                    {
                        "name": p.name,
                        "size_kb": round(_dir_size_bytes(p) / 1024.0, 1),
                        "sha256": _coreml_package_sha256(p),
                        "provenance_verified": _coreml_matches_onnx_sha(p, exp_src),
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


def _open_session(
    model_source: bytes | str | Path,
    prefer_coreml: bool = True,
    *,
    content_sha: str | None = None,
    model_bytes: bytes | None = None,
):
    if ort is None:
        raise RuntimeError("当前环境未安装 onnxruntime")
    provs = ["CPUExecutionProvider"]
    if prefer_coreml and "CoreMLExecutionProvider" in ort.get_available_providers():
        provs = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    cache_key: tuple[Any, ...] | None = None
    src: bytes | str
    if model_bytes is not None:
        digest = str(content_sha or hashlib.sha256(model_bytes).hexdigest().lower())
        cache_key = ("bytes_sha", digest, tuple(provs))
        src = model_bytes
    elif isinstance(model_source, (str, Path)):
        p = Path(model_source)
        if p.exists():
            st = p.stat()
            cache_key = (
                "path", str(p.resolve()), int(st.st_ino), int(st.st_ctime_ns),
                int(st.st_mtime_ns), int(st.st_size), str(content_sha or ""), tuple(provs),
            )
        src = str(p)
    else:
        src = model_source

    if cache_key is not None:
        evicted_before_open = False
        with _SESSION_CACHE_LOCK:
            if _COREML_MODEL_CACHE:
                _COREML_MODEL_CACHE.clear()
                evicted_before_open = True
            cached = _ORT_SESSION_CACHE.get(cache_key)
            if cached is not None:
                _ORT_SESSION_CACHE.move_to_end(cache_key)
                return cached
            cap = max(1, int(_MAX_CACHED_SESSIONS))
            while len(_ORT_SESSION_CACHE) >= cap:
                _ORT_SESSION_CACHE.popitem(last=False)
                evicted_before_open = True
        if evicted_before_open:
            _release_os_heap_best_effort()

    try:
        sess = ort.InferenceSession(src, providers=provs)
    except Exception:
        try:
            sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise RuntimeError(f"ONNX Runtime 加载模型失败: {exc}") from exc
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    result = (sess, active)
    if cache_key is not None:
        cap = max(1, int(_MAX_CACHED_SESSIONS))
        with _SESSION_CACHE_LOCK:
            _ORT_SESSION_CACHE[cache_key] = result
            _ORT_SESSION_CACHE.move_to_end(cache_key)
            while len(_ORT_SESSION_CACHE) > cap:
                _ORT_SESSION_CACHE.popitem(last=False)
    return result


def _open_coreml_model(
    model_path: str | Path,
    *,
    content_sha: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    if ct is None:
        raise RuntimeError("当前环境未安装 coremltools，无法运行原生 CoreML .mlpackage 推理")
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"未找到 CoreML 模型包: {p}")
    pkg_key = _mlpackage_cache_key(p)
    key = (pkg_key[0], pkg_key[1], str(content_sha or ""))
    evicted_before_open = False
    with _SESSION_CACHE_LOCK:
        if _ORT_SESSION_CACHE:
            _ORT_SESSION_CACHE.clear()
            evicted_before_open = True
        cached = _COREML_MODEL_CACHE.get(key)
        if cached is not None:
            _COREML_MODEL_CACHE.move_to_end(key)
            return cached
        cap = max(1, int(_MAX_CACHED_SESSIONS))
        while len(_COREML_MODEL_CACHE) >= cap:
            _COREML_MODEL_CACHE.popitem(last=False)
            evicted_before_open = True
    if evicted_before_open:
        _release_os_heap_best_effort()

    try:
        mlmodel = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_GPU)
    except Exception as exc:
        raise RuntimeError(f"CoreML 加载模型失败: {exc}") from exc
    spec = mlmodel.get_spec()
    info = {
        "inputs": [{"name": inp.name, "shape": [int(d) for d in inp.type.multiArrayType.shape]} for inp in spec.description.input],
        "outputs": [{"name": out.name, "shape": [int(d) for d in out.type.multiArrayType.shape]} for out in spec.description.output],
    }
    result = (mlmodel, info)
    cap = max(1, int(_MAX_CACHED_SESSIONS))
    with _SESSION_CACHE_LOCK:
        _COREML_MODEL_CACHE[key] = result
        _COREML_MODEL_CACHE.move_to_end(key)
        while len(_COREML_MODEL_CACHE) > cap:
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
    (MODEL_DIR / safe).write_bytes(raw_bytes)
    return {
        "name": safe,
        "size_kb": round(len(raw_bytes) / 1024.0, 1),
        "inputs": [{"name": i.name, "shape": list(i.shape)} for i in sess.get_inputs()],
        "outputs": [{"name": o.name, "shape": list(o.shape)} for o in sess.get_outputs()],
    }


def _select_extra_inputs(
    inputs_meta: Sequence[dict[str, Any]],
    psf_input_name: str | None,
    cond_input_name: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    psf_meta: dict[str, Any] | None = None
    cond_meta: dict[str, Any] | None = None
    if len(inputs_meta) > 1:
        extra = list(inputs_meta[1:])
        target_psf = psf_input_name or "psf_map"
        for item in extra:
            if item["name"] == target_psf or (psf_input_name is None and "psf" in item["name"].lower() and len(item["shape"]) == 4):
                psf_meta = item
                break
        remaining = [item for item in extra if item is not psf_meta]
        if cond_input_name:
            for item in remaining:
                if item["name"] == cond_input_name:
                    cond_meta = item
                    break
        if cond_meta is None and remaining:
            cond_meta = remaining[0]
    return psf_meta, cond_meta


def _detect_io_layout(in_shape: Sequence[Any], infer_ndim: int, *, allow_nhwc: bool) -> tuple[str, int, int | None]:
    layout = "NCHW"
    expected_c = 3 if infer_ndim == 3 else 1
    fixed_ts: int | None = None
    if len(in_shape) == 4:
        c1, c3 = in_shape[1], in_shape[3]
        if allow_nhwc and isinstance(c3, int) and c3 in (1, 3) and not (isinstance(c1, int) and c1 in (1, 3)):
            layout = "NHWC"
            expected_c = int(c3)
            if isinstance(in_shape[1], int) and in_shape[1] >= 32:
                fixed_ts = int(in_shape[1])
        else:
            if isinstance(c1, int) and c1 in (1, 3):
                expected_c = int(c1)
            if isinstance(in_shape[2], int) and in_shape[2] >= 32:
                fixed_ts = int(in_shape[2])
    return layout, expected_c, fixed_ts


def _run_tiled_backend(
    data: np.ndarray,
    *,
    engine: str,
    provider: str,
    inputs_meta: Sequence[dict[str, Any]],
    predict_fn: Callable[[dict[str, np.ndarray]], np.ndarray],
    allow_nhwc: bool,
    batch_per_channel_mono: bool,
    error_label: str,
    tile_size: int,
    overlap: int,
    blend_amount: float,
    pre_stretch: bool,
    target_bg: float,
    guard_margin: int,
    auto_linear_norm: bool,
    cond_vec: Sequence[float] | None,
    cond_input_name: str | None,
    per_channel_mono: bool,
    task: str | None,
    rgb_mode: str,
    domain_mode: str,
    psf_input_name: str | None,
    psf_map: np.ndarray | None,
    tile_multiple: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shared tiled inference loop & guardrail metadata builder for CoreML and ONNX Runtime."""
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
    eff_task_low = prep["eff_task_low"]

    inp_name = inputs_meta[0]["name"]
    psf_meta, cond_meta = _select_extra_inputs(inputs_meta, psf_input_name, cond_input_name)
    layout, expected_c, fixed_ts = _detect_io_layout(inputs_meta[0]["shape"], infer_input.ndim, allow_nhwc=allow_nhwc)
    eff_ts, eff_ov, eff_gm, tiling_notes = _resolve_effective_tiling(
        tile_size, overlap, guard_margin, fixed_tile_size=fixed_ts, tile_multiple=tile_multiple
    )
    eff_cond_vec, co_gate_guarded = _guard_rgb_deconv_cogate(
        prep["orig_cond_vec"],
        prep["eff_cond_vec"],
        expected_c=expected_c,
        eff_task_low=eff_task_low,
        deconv_damped=bool(prep["deconv_damped"]),
    )

    psf_hwc: np.ndarray | None = None
    psf_info: dict[str, Any] | None = None
    if psf_meta is not None:
        psf_hwc, psf_info = _resolve_psf_map(work, psf_map)

    cond_used: list[float] | None = None
    cond_truncated: list[float] = []
    cond_row: np.ndarray | None = None
    if cond_meta is not None:
        cond_used, cond_truncated = _resolve_effective_cond_vec(cond_meta["shape"], eff_cond_vec, task=eff_task_low)
        cond_row = np.array([cond_used], dtype=np.float32)

    def _format_psf_batch(psf_tile: np.ndarray, batch_size: int) -> np.ndarray:
        arr = (
            np.transpose(psf_tile, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)
            if layout == "NCHW"
            else psf_tile[np.newaxis, :, :, :].astype(np.float32)
        )
        return np.repeat(arr, batch_size, axis=0) if batch_size > 1 else arr

    def _exec_checked(feed: dict[str, np.ndarray]) -> np.ndarray:
        try:
            pred = np.asarray(predict_fn(feed), dtype=np.float32)
        except Exception as exc:
            raise RuntimeError(f"{error_label} 推理执行失败: {exc}") from exc
        if not np.all(np.isfinite(pred)):
            raise ValueError(f"{error_label} 模型推理输出包含非有限像素 (NaN/Inf)，已中止提交")
        return pred

    def _infer_tile(tile: np.ndarray, psf_tile: np.ndarray | None = None) -> np.ndarray:
        was_mono = tile.ndim == 2
        if expected_c == 1 and not was_mono and per_channel_mono:
            n_ch = tile.shape[2]
            if batch_per_channel_mono:
                arr = (
                    np.transpose(tile, (2, 0, 1))[:, np.newaxis, :, :].astype(np.float32)
                    if layout == "NCHW"
                    else np.transpose(tile, (2, 0, 1))[:, :, :, np.newaxis].astype(np.float32)
                )
                feed: dict[str, np.ndarray] = {inp_name: arr}
                if cond_meta is not None and cond_row is not None:
                    feed[cond_meta["name"]] = np.repeat(cond_row, n_ch, axis=0)
                if psf_meta is not None and psf_tile is not None:
                    feed[psf_meta["name"]] = _format_psf_batch(psf_tile, n_ch)
                pred = _exec_checked(feed)
                out_arr = np.transpose(pred[:, 0, :, :], (1, 2, 0)) if layout == "NCHW" else np.transpose(pred[:, :, :, 0], (1, 2, 0))
            else:
                out_arr = np.empty_like(tile, dtype=np.float32)
                psf_1 = _format_psf_batch(psf_tile, 1) if (psf_meta is not None and psf_tile is not None) else None
                for c in range(n_ch):
                    feed = {inp_name: tile[:, :, c][np.newaxis, np.newaxis, :, :].astype(np.float32)}
                    if cond_meta is not None and cond_row is not None:
                        feed[cond_meta["name"]] = cond_row
                    if psf_meta is not None and psf_1 is not None:
                        feed[psf_meta["name"]] = psf_1
                    pred = _exec_checked(feed)
                    out_arr[:, :, c] = pred[0, 0] if pred.ndim == 4 else pred[0]
            return (np.clip(out_arr, 0.0, 1.0) if not auto_linear_norm else out_arr).astype(np.float32, copy=False)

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
            arr = (t_in[np.newaxis, :, :, np.newaxis] if t_in.ndim == 2 else t_in[np.newaxis, :, :, :]).astype(np.float32)

        feed = {inp_name: arr}
        if cond_meta is not None and cond_row is not None:
            feed[cond_meta["name"]] = cond_row
        if psf_meta is not None and psf_tile is not None:
            feed[psf_meta["name"]] = _format_psf_batch(psf_tile, 1)
        pred = _exec_checked(feed)
        out_arr = (np.transpose(pred[0], (1, 2, 0)) if pred.ndim == 4 else pred[0]) if layout == "NCHW" else pred[0]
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
    meta: dict[str, Any] = {
        "engine": engine,
        "provider": provider,
        "layout": layout,
        "in_channels": int(expected_c),
        "tile_size": eff_ts,
        "overlap": int(eff_ov),
        "guard_margin": int(eff_gm),
        "tiles_run": tiles_run,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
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
    if tiling_notes:
        meta.setdefault("warnings", []).extend(tiling_notes)
    if cond_meta is not None and cond_used is not None:
        meta["cond_vec"] = [float(v) for v in cond_used]
        if cond_truncated:
            meta["cond_vec_truncated"] = True
            meta.setdefault("warnings", []).append(
                f"当前已安装模型仅支持 {len(cond_used)} 维条件输入，额外的非零参数 ({cond_truncated}) 未生效。"
            )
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
    tile_multiple: int = 1,
    content_sha: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run native Apple Silicon CoreML FP16 tiled inference via coremltools."""
    mlmodel, spec_info = _open_coreml_model(model_path, content_sha=content_sha)
    out_name = spec_info["outputs"][0]["name"]
    return _run_tiled_backend(
        data,
        engine="coreml",
        provider="CoreMLNativeFP16",
        inputs_meta=spec_info["inputs"],
        predict_fn=lambda feed: mlmodel.predict(feed)[out_name],
        allow_nhwc=False,
        batch_per_channel_mono=False,
        error_label="CoreML",
        tile_size=tile_size,
        overlap=overlap,
        blend_amount=blend_amount,
        pre_stretch=pre_stretch,
        target_bg=target_bg,
        guard_margin=guard_margin,
        auto_linear_norm=auto_linear_norm,
        cond_vec=cond_vec,
        cond_input_name=cond_input_name,
        per_channel_mono=per_channel_mono,
        task=task,
        rgb_mode=rgb_mode,
        domain_mode=domain_mode,
        psf_input_name=psf_input_name,
        psf_map=psf_map,
        tile_multiple=tile_multiple,
    )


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
    tile_multiple: int = 1,
    content_sha: str | None = None,
    model_bytes: bytes | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run tiled float32 inference using an ONNX model with optional CoreML acceleration, spatial PSF map, & invertible normalization."""
    sess, active_provider = _open_session(
        model_source,
        prefer_coreml=prefer_coreml,
        content_sha=content_sha,
        model_bytes=model_bytes,
    )
    inputs_meta = [{"name": inp.name, "shape": list(inp.shape)} for inp in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
    return _run_tiled_backend(
        data,
        engine="onnxruntime",
        provider=active_provider,
        inputs_meta=inputs_meta,
        predict_fn=lambda feed: sess.run([out_name], feed)[0],
        allow_nhwc=True,
        batch_per_channel_mono=True,
        error_label="ONNX",
        tile_size=tile_size,
        overlap=overlap,
        blend_amount=blend_amount,
        pre_stretch=pre_stretch,
        target_bg=target_bg,
        guard_margin=guard_margin,
        auto_linear_norm=auto_linear_norm,
        cond_vec=cond_vec,
        cond_input_name=cond_input_name,
        per_channel_mono=per_channel_mono,
        task=task,
        rgb_mode=rgb_mode,
        domain_mode=domain_mode,
        psf_input_name=psf_input_name,
        psf_map=psf_map,
        tile_multiple=tile_multiple,
    )


def build_ai_replay_params(request_params: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    """Centralize canonical, profile-independent replay parameters across all AI execution paths."""
    req = dict(request_params or {})
    fallback_used = bool(info.get("fallback_used"))
    resolved_task = str(info.get("task") or req.get("task") or "starless")
    resolved_model = "builtin" if fallback_used else str(info.get("model_name") or req.get("model_name") or "builtin")
    resolved_profile = info.get("profile")
    if resolved_profile is None:
        resolved_profile = req.get("profile")
    pre_damping_cond = info.get("resolved_cond_input")
    if pre_damping_cond is None and req.get("cond_vec") is not None:
        pre_damping_cond = list(req["cond_vec"])

    return {
        **{k: v for k, v in req.items() if k not in ("doc_id", "create_new")},
        "task": resolved_task,
        "model_name": resolved_model,
        "resolved_model_path": None if fallback_used else info.get("resolved_model_path"),
        "profile": resolved_profile,
        "tile_size": info.get("tile_size", req.get("tile_size")),
        "overlap": info.get("overlap", req.get("overlap")),
        "guard_margin": info.get("guard_margin", req.get("guard_margin")),
        "pre_stretch": bool(info.get("resolved_pre_stretch", req.get("pre_stretch", False))),
        "target_bg": float(info.get("resolved_target_bg", req.get("target_bg", 0.22))),
        "auto_linear_norm": bool(info.get("resolved_auto_linear_norm", info.get("auto_linear_norm", req.get("auto_linear_norm", False)))),
        "rgb_mode": info.get("resolved_rgb_mode", info.get("rgb_mode", req.get("rgb_mode"))),
        "domain_mode": info.get("resolved_domain_mode", info.get("domain_mode", req.get("domain_mode"))),
        "two_stage_residual": bool(info.get("resolved_two_stage_residual", info.get("two_stage_residual", False))),
        "blend_amount": float(req.get("blend_amount", 1.0)),
        "prefer_coreml": bool(req.get("prefer_coreml", True)),
        "cond_vec": list(pre_damping_cond) if isinstance(pre_damping_cond, (list, tuple)) else None,
        "effective_cond_vec": info.get("cond_vec"),
        "fallback_used": fallback_used,
        "model_sha256": None if fallback_used else info.get("model_sha256"),
        "engine": info.get("engine"),
        "pinned_replay": True,
    }


def _matches_profile_cfg(resolved_path: Path, cfg: dict[str, Any]) -> bool:
    sel_low = resolved_path.name.lower()
    known_names = [
        str(cfg.get(field) or "").strip()
        for field in ("default_filename", "coreml_filename")
        if str(cfg.get(field) or "").strip()
    ]
    if cfg.get("onnx_path"):
        known_names.append(str(cfg["onnx_path"]))
    for kname in known_names:
        kbase = Path(kname).name
        if sel_low == kbase.lower():
            return True
        kpath = Path(kname) if Path(kname).is_absolute() else (MODEL_DIR / kbase)
        if kpath.exists():
            try:
                if os.path.samefile(resolved_path, kpath):
                    return True
            except OSError:
                pass
    return False


def _assert_model_profile_compatible(resolved_path: Path, profile: str | None, prof: dict[str, Any] | None) -> None:
    if not profile or profile == "custom":
        return
    if prof is not None and _matches_profile_cfg(resolved_path, prof):
        return
    for other_key, other_cfg in AI_MODEL_PROFILES.items():
        if other_key != profile and _matches_profile_cfg(resolved_path, other_cfg):
            raise ValueError(
                f"所选模型 {resolved_path.name} 属于预设 {other_key}，与当前预设 {profile} 不兼容；请切换到对应模型或将预设改为 custom。"
            )


def _run_builtin_fallback(
    work: np.ndarray,
    *,
    eff_task: str,
    profile: str | None,
    eff_ts: int,
    eff_ov: int,
    eff_pre: bool,
    eff_bg: float,
    eff_auto_norm: bool,
    eff_cond: list[float] | None,
    two_stage: bool,
    blend_amount: float,
    resolved_common: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    from backend.engine.stf import apply_stf_params, compute_invertible_prestretch_params, inverse_stf_params

    t_norm = (eff_task or "starless").lower()
    if t_norm == "deconv":
        from backend.engine.bxt_lite import bxt_lite_deconvolution

        c_vals = eff_cond or [1.0, 0.85, 0.65]
        s_star = float(c_vals[1]) if len(c_vals) > 1 else 0.45
        s_non = float(c_vals[2]) if len(c_vals) > 2 else 0.40
        corr_only = (len(c_vals) >= 3) and (s_star <= 1e-4 and s_non <= 1e-4)
        out_bxt, bxt_meta = bxt_lite_deconvolution(work, correct_only=corr_only, sharpen_stars=s_star, sharpen_nonstellar=s_non)
        amt = float(np.clip(blend_amount, 0.0, 1.0))
        return np.clip(work * (1.0 - amt) + out_bxt * amt, 0.0, 1.0).astype(np.float32), {
            "engine": "builtin_bxt_lite",
            "task": "deconv",
            "profile": profile,
            "tiles_run": 1,
            "pre_stretch": False,
            "auto_linear_norm": bool(eff_auto_norm),
            "fallback_used": True,
            **resolved_common,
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
        "profile": profile,
        "tile_size": int(eff_ts),
        "overlap": int(eff_ov),
        "tiles_run": tiles_run,
        "pre_stretch": bool(eff_pre),
        "two_stage_residual": two_stage,
        "fallback_used": True,
        **resolved_common,
    }
    if ps_params is not None:
        meta["pre_stretch_midtones"] = ps_params["midtones"]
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
    force_fallback: bool = False,
    expected_sha256: str | None = None,
    required_engine: str | None = None,
    pinned_replay: bool = False,
    resolved_model_path: str | None = None,
    two_stage_residual: bool | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run local CoreML / ONNX tiled inference or builtin physical fallback engine."""
    discover_external_ai_manifests()
    prof = AI_MODEL_PROFILES.get(profile) if profile else None
    eff_task = task
    eff_pre = bool(pre_stretch)
    eff_bg = _validate_finite_float(target_bg, "target_bg")
    two_stage = bool(two_stage_residual) if two_stage_residual is not None else False
    ext_onnx_path: str | None = None
    if prof is not None:
        prof_task = str(prof.get("task", ""))
        if not pinned_replay and prof_task and prof_task != "custom":
            eff_task = prof_task
        if not pinned_replay:
            if not pre_stretch:
                eff_pre = bool(prof.get("pre_stretch", False))
            eff_bg = _validate_finite_float(prof.get("target_bg", target_bg), "target_bg")
            if two_stage_residual is None:
                two_stage = bool(prof.get("two_stage_residual", False))
        if prof.get("onnx_path"):
            ext_onnx_path = str(prof["onnx_path"])
    _validate_finite_float(blend_amount, "blend_amount")

    eff_ts = int(tile_size) if tile_size is not None else int(prof.get("tile_size", 256) if prof else 256)
    eff_tile_multiple = int(prof.get("tile_multiple", 1) if prof else 1)
    eff_ov = int(overlap) if overlap is not None else int(prof.get("overlap", 32) if prof else 32)
    eff_gm = int(guard_margin) if guard_margin is not None else int(prof.get("guard_margin", 0) if prof else 0)
    eff_auto_norm = bool(auto_linear_norm) if auto_linear_norm is not None else bool(prof.get("auto_linear_norm", False) if prof else False)
    eff_rgb_mode = (
        str(rgb_mode).strip().lower()
        if rgb_mode and str(rgb_mode).strip().lower() != "auto"
        else str(prof.get("rgb_mode", "independent") if prof else "independent")
    )
    eff_domain_mode = str(domain_mode).strip().lower() if domain_mode else "auto"
    if cond_vec is not None:
        eff_cond = _validate_cond_vec(cond_vec)
    elif (not pinned_replay) and prof and prof.get("default_cond") is not None:
        eff_cond = list(prof["default_cond"])
    else:
        eff_cond = None
    if eff_cond is not None and (not pinned_replay) and prof and prof.get("default_cond") is not None and len(eff_cond) < len(prof["default_cond"]):
        eff_cond = eff_cond + [0.0] * (len(prof["default_cond"]) - len(eff_cond))
    resolved_cond_input = list(eff_cond) if eff_cond is not None else None
    eff_cond_name = str(prof["cond_input_name"]) if prof and prof.get("cond_input_name") else None
    eff_psf_name = str(prof["psf_input_name"]) if prof and prof.get("psf_input_name") else None
    eff_prefer_coreml = prefer_coreml if (prof is None or "prefer_coreml_ep" not in prof) else bool(prof["prefer_coreml_ep"])

    resolved_common = {
        "resolved_pre_stretch": bool(eff_pre),
        "resolved_target_bg": float(eff_bg),
        "resolved_auto_linear_norm": bool(eff_auto_norm),
        "resolved_rgb_mode": eff_rgb_mode,
        "resolved_domain_mode": eff_domain_mode,
        "resolved_cond_input": resolved_cond_input,
        "resolved_two_stage_residual": bool(two_stage),
    }

    raw_data = np.asarray(data, dtype=np.float32)
    if raw_data.size == 0 or any(int(d) <= 0 for d in raw_data.shape):
        raise ValueError(f"输入图像尺寸为空: {raw_data.shape}")
    if not np.all(np.isfinite(raw_data)):
        raise ValueError("输入图像包含非有限像素 (NaN/Inf)，无法执行 AI 推理")
    work = np.clip(raw_data, 0.0, 1.0)
    mname = (model_name or "builtin").strip()

    req_engine_norm = str(required_engine or "").strip().lower() or None
    exp_replay_sha = str(expected_sha256 or "").strip().lower() or None

    if not force_fallback and resolved_model_path and Path(resolved_model_path).exists():
        mname = str(resolved_model_path)

    # 1. Native CoreML .mlpackage route
    coreml_target: Path | None = None
    coreml_provenance_status = "unverified_local_mlpackage"
    coreml_stale_warning: str | None = None
    if not force_fallback:
        if mname.lower().endswith(".mlpackage"):
            cand_ml = Path(mname)
            if not cand_ml.exists():
                sub_ml = _resolve_under_model_dir(mname)
                if sub_ml is not None:
                    cand_ml = sub_ml
            if not cand_ml.exists():
                raise FileNotFoundError(f"未找到 CoreML 模型包: {mname}")
            _assert_model_profile_compatible(cand_ml, profile, prof)
            coreml_target = cand_ml
            exp_sha = _hub_sha_by_filename().get(str(prof.get("default_filename", "")), "") if prof else ""
            coreml_provenance_status = "verified_manifest" if (exp_sha and _coreml_matches_onnx_sha(cand_ml, exp_sha)) else "explicit_unverified_mlpackage"
        elif (
            prefer_coreml
            and req_engine_norm != "onnxruntime"
            and ct is not None
            and prof
            and prof.get("coreml_filename")
            and mname == "builtin"
        ):
            cand_ml = MODEL_DIR / str(prof["coreml_filename"])
            if cand_ml.exists():
                cand_onnx = MODEL_DIR / str(prof.get("default_filename", "")) if prof.get("default_filename") else None
                exp_sha = _hub_sha_by_filename().get(cand_onnx.name, "") if cand_onnx is not None else ""
                ml_verified = _coreml_matches_onnx_sha(cand_ml, exp_sha) if exp_sha else False
                if cand_onnx is not None and cand_onnx.exists():
                    onnx_is_current = bool(exp_sha and _file_sha256(cand_onnx) == exp_sha)
                    if ml_verified:
                        coreml_target = cand_ml
                        coreml_provenance_status = "verified_manifest"
                    elif onnx_is_current:
                        coreml_stale_warning = (
                            f"本地 CoreML 包 {cand_ml.name} 缺少与已校验 ONNX 权重匹配的来源清单 (astrolab_provenance.json)，"
                            f"为避免旧版 CoreML 静默覆盖最新权重，本次已优先运行 SHA-256 校验通过的 {cand_onnx.name}。"
                        )
                    else:
                        coreml_target = cand_ml
                        coreml_provenance_status = "unverified_local_mlpackage"
                else:
                    coreml_target = cand_ml
                    coreml_provenance_status = "verified_manifest" if ml_verified else "unverified_local_mlpackage"

    if req_engine_norm == "coreml" and coreml_target is None:
        raise FileNotFoundError(f"历史步骤锁定使用 CoreML 引擎，但本地未找到可用的 CoreML 模型包 ({profile or mname})")

    if coreml_target is not None:
        pkg_sha = _coreml_package_sha256(coreml_target, use_cache=(exp_replay_sha is None))
        if exp_replay_sha and pkg_sha != exp_replay_sha:
            raise ValueError(
                f"CoreML 模型包 {coreml_target.name} 内容摘要 ({pkg_sha[:12]}) 与历史记录 ({exp_replay_sha[:12]}) 不一致，已阻止静默换模型重放"
            )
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
            tile_multiple=eff_tile_multiple,
            content_sha=pkg_sha,
        )
        if two_stage:
            out_cm = _clean_stage2_micro_star_residuals(out_cm, work)
        if _coreml_package_sha256(coreml_target, use_cache=False) != pkg_sha:
            raise RuntimeError(f"CoreML 模型包 {coreml_target.name} 在推理期间被并发修改，已中止提交")
        cm_ref_name, cm_ext_path = _model_ref_info(coreml_target)
        meta_cm.update(
            model_name=cm_ref_name,
            resolved_model_path=cm_ext_path,
            model_sha256=pkg_sha,
            coreml_provenance=coreml_provenance_status,
            profile=profile,
            task=eff_task,
            two_stage_residual=two_stage,
            fallback_used=False,
            **resolved_common,
        )
        if coreml_provenance_status != "verified_manifest":
            meta_cm.setdefault("warnings", []).append(
                f"CoreML 模型包 {coreml_target.name} 未携带匹配的 astrolab_provenance.json 来源校验清单，无法证明其与最新 ONNX 权重一致。"
            )
        return out_cm, meta_cm

    # 2. ONNX Runtime route
    if not force_fallback:
        if resolved_model_path and Path(resolved_model_path).exists():
            mname = str(resolved_model_path)
        elif ext_onnx_path and mname == "builtin" and Path(ext_onnx_path).exists():
            mname = ext_onnx_path
        elif mname == "builtin" and prof and prof.get("default_filename"):
            cand_path = MODEL_DIR / str(prof["default_filename"])
            if cand_path.exists():
                mname = str(cand_path)

    if not force_fallback and mname and mname != "builtin":
        mpath = Path(mname)
        if not mpath.exists() and ext_onnx_path and Path(ext_onnx_path).name.lower() == mpath.name.lower() and Path(ext_onnx_path).exists():
            mpath = Path(ext_onnx_path)
        if not mpath.exists():
            sub_onnx = _resolve_under_model_dir(mname)
            if sub_onnx is not None:
                mpath = sub_onnx
        if not mpath.exists():
            raise FileNotFoundError(f"未找到 ONNX 模型: {mname}")
        _assert_model_profile_compatible(mpath, profile, prof)
        try:
            raw_onnx_bytes = mpath.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"读取 ONNX 模型文件失败: {exc}") from exc
        actual_sha = hashlib.sha256(raw_onnx_bytes).hexdigest().lower()
        if exp_replay_sha and actual_sha != exp_replay_sha:
            raise ValueError(
                f"ONNX 模型 {mpath.name} SHA-256 ({actual_sha[:12]}) 与历史记录 ({exp_replay_sha[:12]}) 不一致，已阻止静默换模型重放"
            )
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
            tile_multiple=eff_tile_multiple,
            content_sha=actual_sha,
            model_bytes=raw_onnx_bytes,
        )
        if two_stage:
            out_onnx = _clean_stage2_micro_star_residuals(out_onnx, work)
        onnx_ref_name, onnx_ext_path = _model_ref_info(mpath)
        meta_onnx.update(
            model_name=onnx_ref_name,
            resolved_model_path=onnx_ext_path,
            model_sha256=actual_sha,
            profile=profile,
            task=eff_task,
            two_stage_residual=two_stage,
            fallback_used=False,
            **resolved_common,
        )
        if coreml_stale_warning:
            meta_onnx.setdefault("warnings", []).append(coreml_stale_warning)
        exp_sha = _hub_sha_by_filename().get(mpath.name, "")
        if exp_sha and actual_sha != exp_sha:
            meta_onnx["weight_outdated"] = True
            meta_onnx.setdefault("warnings", []).append(
                f"本地模型 {mpath.name} SHA-256 ({actual_sha[:12]}) 与最新仓库清单 ({exp_sha[:12]}) 不匹配，可能仍在运行旧版本权重，请重新下载更新。"
            )
        return out_onnx, meta_onnx

    if not force_fallback and (exp_replay_sha or req_engine_norm in ("onnxruntime", "coreml")):
        raise FileNotFoundError(f"历史步骤所需的 AI 模型权重 ({mname}) 不可用，已阻止静默回退至内置算法")

    # 3. Builtin physical fallback route
    return _run_builtin_fallback(
        work,
        eff_task=eff_task,
        profile=profile,
        eff_ts=eff_ts,
        eff_ov=eff_ov,
        eff_pre=eff_pre,
        eff_bg=eff_bg,
        eff_auto_norm=eff_auto_norm,
        eff_cond=eff_cond,
        two_stage=two_stage,
        blend_amount=blend_amount,
        resolved_common=resolved_common,
    )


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
                raise ValueError(f"模型校验失败 SHA-256 不匹配: expected {expected_sha}, got {actual_sha}")

    meta = save_onnx_model(fname, raw)
    return {
        "model": meta,
        "source_url": src_url,
        "model_id": model_id,
        "profile": entry["profile"] if entry else "custom",
    }
