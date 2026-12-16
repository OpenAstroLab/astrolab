"""Integration tests for OpenAstroAI v2.1 ONNX plugin profiles, PSF field, RGB models, hub, domain guardrails, and fallback in AstroLab."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from backend.engine import ai_onnx as ai_mod
from backend.engine.ai_onnx import (
    AI_MODEL_PROFILES,
    MODEL_DIR,
    OPEN_SOURCE_MODEL_HUB,
    detect_input_domain,
    run_ai_task,
)
from backend.main import app
from backend.state import workspace


def _make_synthetic_astro(h: int = 128, w: int = 128, *, rgb: bool = False) -> np.ndarray:
    rng = np.random.default_rng(17)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 0.03 + 0.06 * np.exp(-((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) / (2.0 * 24.0 ** 2))
    stars = np.zeros((h, w), dtype=np.float32)
    for sy, sx, amp, sig in [(24, 28, 0.7, 1.8), (44, 96, 0.55, 1.6), (92, 34, 0.45, 2.0), (100, 98, 0.6, 1.7)]:
        stars += amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sig * sig))
    noise = rng.normal(0.0, 0.004, size=(h, w)).astype(np.float32)
    mono = np.clip(bg + stars + noise, 0.0, 1.0).astype(np.float32)
    if not rgb:
        return mono
    # Distinct R/G/B continuum ratio so tests verify channel color preservation
    r = np.clip(mono * 1.15, 0.0, 1.0)
    g = np.clip(mono * 0.85, 0.0, 1.0)
    b = np.clip(mono * 0.60, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def test_openastroai_profiles_and_hub_registered() -> None:
    for key in (
        "openastroai_denoise",
        "openastroai_starsep",
        "openastroai_starsep_rgb",
        "openastroai_deconv",
        "openastroai_deconv_rgb",
    ):
        assert key in AI_MODEL_PROFILES
    assert AI_MODEL_PROFILES["openastroai_denoise"]["default_cond"] == [1.0, 0.65]
    assert AI_MODEL_PROFILES["openastroai_denoise"]["rgb_mode"] == "linked"
    assert AI_MODEL_PROFILES["openastroai_starsep"]["rgb_mode"] == "independent"
    assert AI_MODEL_PROFILES["openastroai_starsep_rgb"]["rgb_mode"] == "linked"
    assert AI_MODEL_PROFILES["openastroai_deconv"]["psf_input_name"] == "psf_map"
    assert AI_MODEL_PROFILES["openastroai_deconv_rgb"]["psf_input_name"] == "psf_map"

    hub_ids = {item["id"]: item for item in OPEN_SOURCE_MODEL_HUB}
    for hid in (
        "openastroai_denoise_v1",
        "openastroai_starsep_v1",
        "openastroai_starsep_rgb_v2",
        "openastroai_deconv_v1",
        "openastroai_deconv_rgb_v2",
    ):
        assert hid in hub_ids
        entry = hub_ids[hid]
        assert entry["url"].startswith("https://github.com/OpenAstroLab/OpenAstroAI/releases/download/")
        assert len(entry["sha256"]) == 64


def test_openastroai_stale_weight_sha256_detection(monkeypatch, tmp_path: Path) -> None:
    from backend.engine.ai_onnx import build_minimal_onnx_test_model, get_onnx_runtime_info

    stale_path = tmp_path / "AstroStarSepNet_fp32.onnx"
    stale_path.write_bytes(build_minimal_onnx_test_model(channels=1))
    monkeypatch.setattr(ai_mod, "MODEL_DIR", tmp_path)

    info = get_onnx_runtime_info()
    assert len(info["models"]) == 1
    assert info["models"][0]["outdated"] is True

    img = _make_synthetic_astro(64, 64, rgb=True)
    _, meta = run_ai_task(img, profile="openastroai_starsep", tile_size=64, overlap=16)
    assert meta.get("weight_outdated") is True
    assert any("SHA-256" in w for w in (meta.get("warnings") or []))


def test_openastroai_domain_diagnostics() -> None:
    rng = np.random.default_rng(7)
    quantized_2d = np.round(np.clip(0.35 + 0.08 * rng.normal(size=(96, 96)), 0.0, 1.0) * 255.0).astype(np.float32) / 255.0
    diag_q = detect_input_domain(quantized_2d)
    assert diag_q["is_quantized_8bit"] is True
    assert diag_q["is_likely_stretched"] is True
    assert len(diag_q["warnings"]) >= 2

    stretched_rgb = np.clip(0.35 + 0.08 * rng.normal(size=(96, 96, 3)), 0.0, 1.0).astype(np.float32)
    diag = detect_input_domain(stretched_rgb)
    assert diag["is_likely_stretched"] is True
    assert len(diag["warnings"]) >= 1

    lin = _make_synthetic_astro(128, 128, rgb=True)
    diag_lin = detect_input_domain(lin)
    assert diag_lin["is_quantized_8bit"] is False
    assert diag_lin["is_likely_stretched"] is False
    assert diag_lin["dynamic_snr"] >= 15.0

    # Low-SNR dark linear sky corner must NOT trigger false stretched warning
    dark_lin = np.clip(0.025 + 0.006 * rng.normal(size=(128, 128, 3)), 0.0, 1.0).astype(np.float32)
    diag_dark = detect_input_domain(dark_lin)
    assert diag_dark["is_likely_stretched"] is False
    assert diag_dark["dynamic_snr"] < 12.0


def test_openastroai_graceful_fallback_when_weights_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ai_mod, "MODEL_DIR", tmp_path)
    img = _make_synthetic_astro(96, 96, rgb=True)

    out_dec, meta_dec = run_ai_task(img, profile="openastroai_deconv", cond_vec=[1.0, 0.6, 0.4])
    assert out_dec.shape == img.shape and np.all(np.isfinite(out_dec))
    assert meta_dec["engine"] == "builtin_bxt_lite"
    assert meta_dec["fallback_used"] is True

    out_den, meta_den = run_ai_task(img, profile="openastroai_denoise", tile_size=64, overlap=16)
    assert out_den.shape == img.shape and np.all(np.isfinite(out_den))
    assert meta_den["engine"] == "builtin_tiled"
    assert meta_den["fallback_used"] is True

    out_sep, meta_sep = run_ai_task(img, profile="openastroai_starsep", tile_size=64, overlap=16)
    assert out_sep.shape == img.shape and np.all(np.isfinite(out_sep))
    assert meta_sep["engine"] == "builtin_tiled"
    assert meta_sep["fallback_used"] is True


def test_openastroai_real_onnx_mono_and_rgb_inference_and_api() -> None:
    for prof_id in (
        "openastroai_denoise",
        "openastroai_starsep",
        "openastroai_starsep_rgb",
        "openastroai_deconv",
        "openastroai_deconv_rgb",
    ):
        fname = AI_MODEL_PROFILES[prof_id]["default_filename"]
        assert (MODEL_DIR / fname).exists(), f"Missing staged ONNX weight: {MODEL_DIR / fname}"

    mono = _make_synthetic_astro(128, 128, rgb=False)
    rgb = _make_synthetic_astro(128, 128, rgb=True)

    # 1. Denoise (mono + RGB linked color preservation, ONNX CPU path with fresh SHA-256)
    out_den_m, meta_den_m = run_ai_task(mono, profile="openastroai_denoise", tile_size=128, overlap=32, prefer_coreml=False)
    out_den_c, meta_den_c = run_ai_task(rgb, profile="openastroai_denoise", tile_size=128, overlap=32, prefer_coreml=False)
    assert meta_den_m["engine"] == "onnxruntime" and meta_den_m["auto_linear_norm"] is True
    assert meta_den_c["rgb_mode"] == "linked"
    assert not meta_den_c.get("weight_outdated")
    assert out_den_m.shape == (128, 128) and np.all(np.isfinite(out_den_m))
    assert out_den_c.shape == (128, 128, 3) and np.all(np.isfinite(out_den_c))
    assert float(np.mean(out_den_c[..., 0])) > float(np.mean(out_den_c[..., 2])) + 0.01

    # 2. StarSep Mono & Native 3-ch StarSep RGB (linked)
    out_sep_c, meta_sep_c = run_ai_task(rgb, profile="openastroai_starsep", tile_size=128, overlap=32, prefer_coreml=False)
    assert meta_sep_c["engine"] == "onnxruntime" and meta_sep_c["rgb_mode"] == "independent"
    assert not meta_sep_c.get("weight_outdated")
    assert out_sep_c.shape == (128, 128, 3) and np.all(np.isfinite(out_sep_c))
    assert float(out_sep_c[24, 28, 0]) < float(rgb[24, 28, 0])

    out_sep_rgb, meta_sep_rgb = run_ai_task(rgb, profile="openastroai_starsep_rgb", tile_size=128, overlap=32, prefer_coreml=False)
    assert meta_sep_rgb["engine"] == "onnxruntime" and meta_sep_rgb["in_channels"] == 3
    assert meta_sep_rgb["rgb_mode"] == "linked"
    assert not meta_sep_rgb.get("weight_outdated")
    assert out_sep_rgb.shape == (128, 128, 3) and np.all(np.isfinite(out_sep_rgb))
    assert float(out_sep_rgb[24, 28, 0]) < float(rgb[24, 28, 0])

    # 3. Deconv Mono+PSF & Native 3-ch Deconv RGB+PSF (3-input psf_map + cond_vec + guard_margin)
    out_dec_c, meta_dec_c = run_ai_task(
        rgb,
        profile="openastroai_deconv",
        tile_size=128,
        overlap=64,
        guard_margin=16,
        cond_vec=[1.0, 0.9, 0.5],
        prefer_coreml=False,
    )
    assert meta_dec_c["engine"] == "onnxruntime" and meta_dec_c["in_channels"] == 1
    assert meta_dec_c["rgb_mode"] == "linked"
    assert "psf_field" in meta_dec_c and meta_dec_c["psf_field"]["n_stars_used"] >= 1
    assert not meta_dec_c.get("weight_outdated")
    assert np.allclose(meta_dec_c["cond_vec"], [1.0, 0.9, 0.5], atol=1e-6)
    assert meta_dec_c["guard_margin"] == 16
    assert out_dec_c.shape == (128, 128, 3) and np.all(np.isfinite(out_dec_c))

    out_dec_rgb, meta_dec_rgb = run_ai_task(
        rgb,
        profile="openastroai_deconv_rgb",
        tile_size=128,
        overlap=64,
        guard_margin=16,
        cond_vec=[1.0, 0.85, 0.65],
        prefer_coreml=False,
    )
    assert meta_dec_rgb["engine"] == "onnxruntime" and meta_dec_rgb["in_channels"] == 3
    assert meta_dec_rgb["rgb_mode"] == "linked"
    assert "psf_field" in meta_dec_rgb and meta_dec_rgb["psf_field"]["n_stars_used"] >= 1
    assert not meta_dec_rgb.get("weight_outdated")
    assert out_dec_rgb.shape == (128, 128, 3) and np.all(np.isfinite(out_dec_rgb))

    # 3a. Native CoreML FP16 fast path (when coremltools & staged .mlpackage exist)
    if ai_mod.ct is not None and (MODEL_DIR / "AstroDenoiseNAFNet_fp16.mlpackage").exists():
        for prof_id in (
            "openastroai_denoise",
            "openastroai_starsep",
            "openastroai_starsep_rgb",
            "openastroai_deconv",
            "openastroai_deconv_rgb",
        ):
            out_cm, meta_cm = run_ai_task(rgb, profile=prof_id, prefer_coreml=True)
            assert meta_cm["engine"] == "coreml" and meta_cm["provider"] == "CoreMLNativeFP16"
            assert out_cm.shape == rgb.shape and np.all(np.isfinite(out_cm))
            assert meta_cm["elapsed_ms"] >= 0.0

    # 3b. Deconv low-SNR dark-corner guardrail (damps sharpening + clamps noise floor)
    rng_low = np.random.default_rng(99)
    dark_corner = np.clip(0.025 + 0.006 * rng_low.normal(size=(128, 128, 3)), 0.0, 1.0).astype(np.float32)
    out_dark, meta_dark = run_ai_task(dark_corner, profile="openastroai_deconv", tile_size=128, overlap=64, guard_margin=16, prefer_coreml=False)
    assert meta_dark.get("deconv_damped") is True
    assert meta_dark["dynamic_snr"] < 15.0
    assert len(meta_dark.get("warnings", [])) >= 1
    assert float(out_dark.max()) <= float(dark_corner.max()) * 1.25 + 1e-4

    # 3c. Deconv stretched-input guardrail + domain_mode="linear" override + StarSep floor clamping
    yy_s, xx_s = np.mgrid[0:128, 0:128].astype(np.float32)
    neb_s = np.where((xx_s > 52) | (yy_s > 52), 0.40, 0.0).astype(np.float32)
    stretched_plate = np.clip(0.32 + neb_s[..., None] + 0.003 * rng_low.normal(size=(128, 128, 3)), 0.0, 1.0).astype(np.float32)
    out_str_dec, meta_str_dec = run_ai_task(
        stretched_plate, profile="openastroai_deconv", tile_size=128, overlap=64, guard_margin=16, cond_vec=[1.0, 0.8, 0.6], prefer_coreml=False
    )
    assert meta_str_dec.get("deconv_damped") is True
    assert meta_str_dec["dynamic_snr"] >= 15.0
    assert np.allclose(meta_str_dec["cond_vec"], [1.0, 0.36, 0.27], atol=1e-5)
    assert float(out_str_dec.max()) <= float(stretched_plate.max()) + 0.25 * (float(stretched_plate.max()) - 0.32) + 1e-2

    _, meta_lin_ovr = run_ai_task(
        stretched_plate,
        profile="openastroai_deconv",
        tile_size=128,
        overlap=64,
        guard_margin=16,
        cond_vec=[1.0, 0.8, 0.6],
        domain_mode="linear",
        prefer_coreml=False,
    )
    assert not meta_lin_ovr.get("deconv_damped")
    assert np.allclose(meta_lin_ovr["cond_vec"], [1.0, 0.8, 0.6], atol=1e-5)

    # 3d. v3.0.1 guardrail: RGB Deconv stretched damping keeps max(s_star, s_non) >= 0.5 (co_gate == 0),
    # and custom 3-cond Denoise advisory helper flags structured_denoise > 0 as non-photometric.
    _, meta_str_rgb = run_ai_task(
        stretched_plate,
        profile="openastroai_deconv_rgb",
        tile_size=128,
        overlap=64,
        guard_margin=16,
        cond_vec=[1.0, 0.85, 0.65],
        prefer_coreml=False,
    )
    assert meta_str_rgb.get("deconv_damped") is True
    assert meta_str_rgb.get("co_gate_guarded") is True
    assert max(meta_str_rgb["cond_vec"][1], meta_str_rgb["cond_vec"][2]) >= 0.5 - 1e-6

    if ai_mod.ct is not None and (MODEL_DIR / "AstroDeconvRGB_fp16.mlpackage").exists():
        _, meta_str_rgb_cm = run_ai_task(
            stretched_plate,
            profile="openastroai_deconv_rgb",
            cond_vec=[1.0, 0.85, 0.65],
            prefer_coreml=True,
        )
        assert meta_str_rgb_cm["engine"] == "coreml"
        assert meta_str_rgb_cm.get("co_gate_guarded") is True
        assert max(meta_str_rgb_cm["cond_vec"][1], meta_str_rgb_cm["cond_vec"][2]) >= 0.5 - 1e-6

    dummy_meta: dict = {}
    ai_mod._append_v30_runtime_advisories(
        dummy_meta,
        expected_c=1,
        eff_task_low="denoise",
        psf_info=None,
        cond_vec=[1.0, 0.65, 0.5],
    )
    assert dummy_meta.get("structured_denoise_non_photometric") is True
    assert any("非测光保真" in w for w in dummy_meta.get("warnings", []))

    out_str_sep, _ = run_ai_task(stretched_plate, profile="openastroai_starsep", tile_size=128, overlap=32, prefer_coreml=False)
    assert float(out_str_sep.min()) >= max(0.0, float(stretched_plate.min()) - 0.06)

    # 4. FastAPI TestClient integration (/api/ai/status, /api/ai/hub, /api/ai/run for Denoise + StarSep-RGB + Deconv-RGB)
    client = TestClient(app)
    hub_res = client.get("/api/ai/hub")
    assert hub_res.status_code == 200
    hub_ids = {item["id"] for item in hub_res.json()["hub"]}
    assert {"openastroai_deconv_v1", "openastroai_starsep_rgb_v2", "openastroai_deconv_rgb_v2"}.issubset(hub_ids)

    doc = workspace.create_document("openastroai_test_rgb.fits", rgb.copy())
    try:
        api_res = client.post(
            "/api/ai/run",
            json={
                "doc_id": doc.id,
                "profile": "openastroai_denoise",
                "cond_vec": [1.0, 0.65],
                "prefer_coreml": True,
                "create_new": True,
            },
        )
        assert api_res.status_code == 200, api_res.text
        payload = api_res.json()
        expected_engine = "coreml" if (ai_mod.ct is not None and (MODEL_DIR / "AstroDenoiseNAFNet_fp16.mlpackage").exists()) else "onnxruntime"
        assert payload["ai_info"]["engine"] == expected_engine
        assert payload["ai_info"]["tile_size"] == 512
        assert payload["ai_info"]["rgb_mode"] == "linked"
        assert payload["created_new"] is True
        workspace.delete_doc(payload["document"]["id"])

        api_rgb = client.post(
            "/api/ai/run",
            json={
                "doc_id": doc.id,
                "profile": "openastroai_starsep_rgb",
                "tile_size": 128,
                "overlap": 32,
                "rgb_mode": "linked",
                "domain_mode": "linear",
                "prefer_coreml": False,
                "create_new": True,
            },
        )
        assert api_rgb.status_code == 200, api_rgb.text
        payload_rgb = api_rgb.json()
        assert payload_rgb["ai_info"]["engine"] == "onnxruntime"
        assert payload_rgb["ai_info"]["in_channels"] == 3
        assert payload_rgb["ai_info"]["rgb_mode"] == "linked"
        assert payload_rgb["ai_info"]["domain_mode"] == "linear"
        workspace.delete_doc(payload_rgb["document"]["id"])
    finally:
        workspace.delete_doc(doc.id)
