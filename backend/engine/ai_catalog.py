"""Model profile catalog, open-source model hub, SHA-256 provenance, and minimal ONNX test builder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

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
        "default_filename": "graxpert_denoise_v3.0.2.onnx",
    },
    "graxpert_bg": {
        "label": "GraXpert AI Background 去光害",
        "task": "bg_extract",
        "tile_size": 256,
        "overlap": 32,
        "pre_stretch": False,
        "target_bg": 0.20,
        "default_filename": "graxpert_bg_v1.0.1.onnx",
    },
    "cosmic_clarity_denoise": {
        "label": "Seti Astro CosmicClarity Denoise 降噪",
        "task": "denoise",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.21,
        "default_filename": "cosmic_clarity_denoise.onnx",
    },
    "cosmic_clarity_sharpen": {
        "label": "Seti Astro CosmicClarity Sharpen 锐化",
        "task": "sharpen",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.21,
        "default_filename": "cosmic_clarity_sharpen.onnx",
    },
    "cosmic_clarity_starless": {
        "label": "Seti Astro CosmicClarity StarRemoval 去星",
        "task": "starless",
        "tile_size": 256,
        "overlap": 48,
        "pre_stretch": True,
        "target_bg": 0.22,
        "default_filename": "cosmic_clarity_starless.onnx",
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
        "tile_multiple": 16,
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
        "tile_multiple": 16,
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
        "tile_multiple": 16,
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
        "tile_multiple": 16,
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
        "tile_multiple": 16,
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
_BUILTIN_AI_PROFILE_IDS: frozenset[str] = frozenset(AI_MODEL_PROFILES.keys())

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


def build_minimal_onnx_test_model(channels: int = 3, op_type: str = "Identity") -> bytes:
    """Build a valid ONNX IR v7 / opset 13 single-op graph purely in Python."""
    shape = (
        _pb_bytes(1, _pb_str(2, "N"))
        + _pb_bytes(1, _pb_int64(1, channels))
        + _pb_bytes(1, _pb_str(2, "H"))
        + _pb_bytes(1, _pb_str(2, "W"))
    )
    tensor_t = _pb_int64(1, 1) + _pb_bytes(2, shape)  # elem_type = FLOAT (1)
    type_proto = _pb_bytes(1, tensor_t)
    val_in = _pb_str(1, "input") + _pb_bytes(2, type_proto)
    val_out = _pb_str(1, "output") + _pb_bytes(2, type_proto)
    node = _pb_str(1, "input") + _pb_str(2, "output") + _pb_str(4, op_type)
    graph = (
        _pb_bytes(1, node)
        + _pb_str(2, f"astrolab_{op_type.lower()}")
        + _pb_bytes(11, val_in)
        + _pb_bytes(12, val_out)
    )
    opset = _pb_str(1, "") + _pb_int64(2, 13)
    return _pb_int64(1, 7) + _pb_str(2, "AstroLab") + _pb_bytes(7, graph) + _pb_bytes(8, opset)


_SHA256_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_COREML_SHA256_CACHE: dict[tuple[str, str], str] = {}


def _file_sha256(path: Path, *, use_cache: bool = True) -> str:
    """Compute hex SHA-256 of an ONNX file with inode/ctime/mtime/size caching (or direct live read)."""
    st = path.stat()
    key = (str(path.resolve()), int(st.st_ino), int(st.st_ctime_ns), int(st.st_mtime_ns), int(st.st_size))
    if use_cache:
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


def _hub_sha_by_profile() -> dict[str, str]:
    return {
        item["profile"]: item["sha256"].strip().lower()
        for item in OPEN_SOURCE_MODEL_HUB
        if item.get("profile") and item.get("sha256")
    }


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                continue
    return total


def _mlpackage_cache_key(path: Path) -> tuple[str, str]:
    """Build a cache key over all files inside a .mlpackage (inode, ctime, mtime, size) to detect any edit or replacement."""
    resolved = path.resolve()
    h = hashlib.sha256()
    for f in sorted(p for p in resolved.rglob("*") if p.is_file()):
        rel = f.relative_to(resolved).as_posix()
        if rel == "astrolab_provenance.json":
            continue
        try:
            st = f.stat()
            h.update(f"{rel}|{st.st_ino}|{st.st_ctime_ns}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
        except OSError:
            continue
    return (str(resolved), h.hexdigest())


def _coreml_package_sha256(path: Path, *, use_cache: bool = True) -> str:
    """Compute a deterministic SHA-256 content digest for a .mlpackage directory."""
    resolved = path.resolve()
    key = _mlpackage_cache_key(resolved)
    if use_cache:
        cached = _COREML_SHA256_CACHE.get(key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    for f in sorted(p for p in resolved.rglob("*") if p.is_file()):
        rel = f.relative_to(resolved).as_posix()
        if rel == "astrolab_provenance.json":
            continue
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    digest = h.hexdigest().lower()
    _COREML_SHA256_CACHE[key] = digest
    return digest


def _read_coreml_provenance(path: Path) -> dict[str, Any] | None:
    """Read optional astrolab_provenance.json manifest linking a .mlpackage to its source ONNX SHA-256."""
    for cand in (path / "astrolab_provenance.json", path.with_name(f"{path.name}.provenance.json")):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                return None
    return None


def _coreml_matches_onnx_sha(pkg_path: Path, expected_onnx_sha: str, *, use_cache: bool = False) -> bool:
    if not expected_onnx_sha:
        return False
    prov = _read_coreml_provenance(pkg_path)
    if not prov:
        return False
    src_sha = str(prov.get("source_onnx_sha256") or "").strip().lower()
    if src_sha != expected_onnx_sha.strip().lower():
        return False
    expected_pkg_sha = str(prov.get("package_sha256") or "").strip().lower()
    return bool(expected_pkg_sha and expected_pkg_sha == _coreml_package_sha256(pkg_path, use_cache=use_cache))
