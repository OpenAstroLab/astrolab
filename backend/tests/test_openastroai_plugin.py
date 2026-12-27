"""Integration tests for OpenAstroAI v2.1 ONNX plugin profiles, PSF field, RGB models, hub, domain guardrails, and fallback in AstroLab."""

from __future__ import annotations

import json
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
    expected_release_tags = {
        "openastroai_denoise_v1": "/download/v2.1.0/",
        "openastroai_starsep_v1": "/download/v3.0.0/",
        "openastroai_starsep_rgb_v2": "/download/v2.1.0/",
        "openastroai_deconv_v1": "/download/v2.1.0/",
        "openastroai_deconv_rgb_v2": "/download/v3.0.0/",
    }
    for hid, expected_tag in expected_release_tags.items():
        assert hid in hub_ids
        entry = hub_ids[hid]
        assert entry["url"].startswith(f"https://github.com/OpenAstroLab/OpenAstroAI/releases{expected_tag}")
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

    # 3a. Native CoreML FP16 explicit selection + provenance-aware auto-routing
    if ai_mod.ct is not None:
        for prof_id in (
            "openastroai_denoise",
            "openastroai_starsep",
            "openastroai_starsep_rgb",
            "openastroai_deconv",
            "openastroai_deconv_rgb",
        ):
            cm_fn = AI_MODEL_PROFILES[prof_id]["coreml_filename"]
            if (MODEL_DIR / cm_fn).exists():
                out_cm, meta_cm = run_ai_task(rgb, profile=prof_id, model_name=cm_fn, prefer_coreml=True)
                assert meta_cm["engine"] == "coreml" and meta_cm["provider"] == "CoreMLNativeFP16"
                assert len(str(meta_cm.get("model_sha256") or "")) == 64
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
            model_name="AstroDeconvRGB_fp16.mlpackage",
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
        cm_pkg = MODEL_DIR / "AstroDenoiseNAFNet_fp16.mlpackage"
        exp_den_sha = ai_mod._hub_sha_by_filename().get("AstroDenoiseNAFNet_fp32.onnx", "")
        cm_verified = bool(ai_mod.ct is not None and cm_pkg.exists() and ai_mod._coreml_matches_onnx_sha(cm_pkg, exp_den_sha))
        expected_engine = "coreml" if cm_verified else "onnxruntime"
        assert payload["ai_info"]["engine"] == expected_engine
        assert payload["ai_info"]["tile_size"] == 512
        assert payload["ai_info"]["rgb_mode"] == "linked"
        assert payload["created_new"] is True
        assert payload["document"]["name"].endswith("_AI_denoise.fits")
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


def test_openastroai_conditioning_profile_mismatch_and_tiling_guardrails() -> None:
    rgb = _make_synthetic_astro(128, 128, rgb=True)
    rng = np.random.default_rng(123)
    yy_s, xx_s = np.mgrid[0:128, 0:128].astype(np.float32)
    neb_s = np.where((xx_s > 52) | (yy_s > 52), 0.40, 0.0).astype(np.float32)
    stretched_plate = np.clip(0.32 + neb_s[..., None] + 0.003 * rng.normal(size=(128, 128, 3)), 0.0, 1.0).astype(np.float32)

    # 1. Non-finite cond_vec must be rejected without touching document pixels
    client = TestClient(app)
    doc = workspace.create_document("nan_guard.fits", rgb.copy())
    try:
        bad_res = client.post(
            "/api/ai/run",
            json={"doc_id": doc.id, "profile": "openastroai_denoise", "cond_vec": [1.0, "NaN"], "prefer_coreml": False},
        )
        assert bad_res.status_code in (400, 422)
        assert np.all(np.isfinite(workspace.get_doc(doc.id).data))
    finally:
        workspace.delete_doc(doc.id)

    # 2. Profile / model mismatch must raise ValueError (never run Denoise weights under Deconv RGB profile)
    try:
        run_ai_task(
            rgb,
            profile="openastroai_deconv_rgb",
            model_name="AstroDenoiseNAFNet_fp32.onnx",
            prefer_coreml=False,
        )
        assert False, "Expected ValueError on profile/model mismatch"
    except ValueError as exc:
        assert "不兼容" in str(exc)

    # 3. Short 2-element Deconv cond_vec [1.0, 0.85] must canonicalize to [1.0, 0.85, 0.0] and apply damping + co_gate
    _, meta_short = run_ai_task(
        stretched_plate,
        profile="openastroai_deconv_rgb",
        tile_size=128,
        overlap=64,
        guard_margin=16,
        cond_vec=[1.0, 0.85],
        prefer_coreml=False,
    )
    assert meta_short.get("deconv_damped") is True
    assert meta_short.get("co_gate_guarded") is True
    assert max(meta_short["cond_vec"][1], meta_short["cond_vec"][2]) >= 0.5 - 1e-6

    # 4. Rolled-back 2-cond Denoise warns explicitly when caller passes nonzero 3rd CMOS component
    _, meta_trunc = run_ai_task(
        rgb,
        profile="openastroai_denoise",
        tile_size=128,
        overlap=32,
        cond_vec=[1.0, 0.65, 0.5],
        prefer_coreml=False,
    )
    assert meta_trunc.get("cond_vec_truncated") is True
    assert len(meta_trunc["cond_vec"]) == 2
    assert any("未生效" in w for w in (meta_trunc.get("warnings") or []))

    # 5. Custom 3-cond Denoise defaults to zero structured suppression [1.0, 0.65, 0.0]
    vals_den, _ = ai_mod._resolve_effective_cond_vec([1, 3], None, task="denoise")
    vals_dec, _ = ai_mod._resolve_effective_cond_vec([1, 3], None, task="deconv")
    assert np.allclose(vals_den, [1.0, 0.65, 0.0], atol=1e-6)
    assert np.allclose(vals_dec, [1.0, 0.85, 0.65], atol=1e-6)

    # 6. Manual tile_size=256, overlap=256 with profile guard_margin=96 must clamp cleanly on ONNX (matching CoreML)
    out_tile, meta_tile = run_ai_task(
        rgb,
        profile="openastroai_deconv_rgb",
        tile_size=256,
        overlap=256,
        prefer_coreml=False,
    )
    assert out_tile.shape == rgb.shape and np.all(np.isfinite(out_tile))
    assert meta_tile["engine"] == "onnxruntime"
    assert meta_tile["overlap"] < meta_tile["tile_size"] // 2
    assert meta_tile["guard_margin"] * 2 < meta_tile["overlap"]

    # 7. Deterministic case-insensitive & inode-verified profile/model mismatch guard (R2-01, P2-04)
    import tempfile as _tf

    with _tf.TemporaryDirectory() as _td:
        alias_path = Path(_td) / "astrodenoisenafnet_fp32.onnx"
        alias_path.symlink_to((MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx").resolve())
        try:
            run_ai_task(
                rgb,
                profile="openastroai_deconv_rgb",
                model_name=str(alias_path),
                prefer_coreml=False,
            )
            assert False, "Expected ValueError on case-insensitive/samefile profile/model mismatch"
        except ValueError as exc:
            assert "不兼容" in str(exc)

    # 8. Float32 overflow in cond_vec (1e39) and zero-dependency raw non-finite ONNX Reciprocal prediction rejected (R2-02, P2-04)
    try:
        run_ai_task(rgb, profile="openastroai_denoise", cond_vec=[1.0, 1e39], prefer_coreml=False)
        assert False, "Expected ValueError on float32 overflow cond_vec"
    except ValueError as exc:
        assert "float32" in str(exc) or "非有限" in str(exc)

    rec_bytes = ai_mod.build_minimal_onnx_test_model(channels=3, op_type="Reciprocal")
    zeros_img = np.zeros((32, 32, 3), dtype=np.float32)
    try:
        ai_mod.run_onnx_tiled(zeros_img, rec_bytes, tile_size=32, overlap=8, auto_linear_norm=False)
        assert False, "Expected ValueError on non-finite raw ONNX output before clipping"
    except ValueError as exc:
        assert "非有限" in str(exc)

    # 9. Four-control Deconv damping must preserve the 4th control component in place (R2-08)
    prep4 = ai_mod._prepare_ai_inputs(
        stretched_plate,
        auto_linear_norm=True,
        pre_stretch=False,
        target_bg=0.22,
        rgb_mode="linked",
        domain_mode="stretched",
        cond_vec=[1.0, 0.85, 0.65, 0.75],
        task="deconv",
    )
    assert len(prep4["eff_cond_vec"]) == 4 and abs(prep4["eff_cond_vec"][3] - 0.75) < 1e-6
    guarded4, flag4 = ai_mod._guard_rgb_deconv_cogate(
        prep4["orig_cond_vec"],
        prep4["eff_cond_vec"],
        expected_c=3,
        eff_task_low="deconv",
        deconv_damped=True,
    )
    assert flag4 is True and guarded4 is not None and len(guarded4) == 4 and abs(guarded4[3] - 0.75) < 1e-6

    # 10. Dynamic non-multiple tile_size=65 aligns to model stride 16 cleanly (R2-30)
    out_stride, meta_stride = run_ai_task(
        rgb,
        profile="openastroai_deconv_rgb",
        tile_size=65,
        overlap=16,
        guard_margin=0,
        prefer_coreml=False,
    )
    assert out_stride.shape == rgb.shape and np.all(np.isfinite(out_stride))
    assert meta_stride["tile_size"] % 16 == 0 and meta_stride["tile_size"] == 80

    # 11. AI history replay (toggle off -> on), resolved task naming, & pixel-equivalent project round-trip (P0-01, R2-09, R2-10)
    from backend.engine.project import load_project_bytes, save_project_bytes

    doc_replay = workspace.create_document("replay_ai_deconv.fits", stretched_plate.copy())
    try:
        r_run = client.post(
            "/api/ai/run",
            json={
                "doc_id": doc_replay.id,
                "task": "starless",  # API default; profile resolves to deconv
                "profile": "openastroai_deconv_rgb",
                "model_name": "builtin",
                "tile_size": 128,
                "overlap": 64,
                "guard_margin": 16,
                "domain_mode": "stretched",
                "cond_vec": [1.0, 0.85, 0.65],
                "prefer_coreml": False,
                "create_new": False,
            },
        )
        assert r_run.status_code == 200, r_run.text
        d_obj = workspace.get_doc(doc_replay.id)
        orig_pixels = d_obj.data.copy()
        assert "deconv" in d_obj.history[-1].label
        assert d_obj.history[-1].op == "ai_onnx"
        assert d_obj.history[-1].params["task"] == "deconv"
        assert d_obj.history[-1].params["cond_vec"] == [1.0, 0.85, 0.65]
        assert d_obj.history[-1].params["effective_cond_vec"][0] < 0.99

        # Toggle off -> toggle on must reproduce exact pixels (no double damping!)
        t_off = client.post(f"/api/documents/{doc_replay.id}/history/1/toggle")
        assert t_off.status_code == 200
        t_on = client.post(f"/api/documents/{doc_replay.id}/history/1/toggle")
        assert t_on.status_code == 200
        np.testing.assert_allclose(workspace.get_doc(doc_replay.id).data, orig_pixels, atol=1e-5)

        # Project save & load round-trip must also be pixel-identical (P0-01)
        proj_raw = save_project_bytes(workspace.get_doc(doc_replay.id))
        restored = load_project_bytes(proj_raw, workspace)
        try:
            np.testing.assert_allclose(restored.data, orig_pixels, atol=1e-5)
        finally:
            workspace.delete_doc(restored.id)
    finally:
        workspace.delete_doc(doc_replay.id)


def test_openastroai_round3_replay_pinning_transactional_history_and_coreml_cache(tmp_path: Path, monkeypatch) -> None:
    from backend.engine.project import load_project_bytes, save_project_bytes

    rgb = _make_synthetic_astro(96, 96, rgb=True)
    client = TestClient(app)

    # 1. Fallback pinning on project round-trip (P0-02): run with missing weights -> save -> restore with weights present
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    doc_fb = workspace.create_document("fb_pin.fits", rgb.copy())
    try:
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            r_fb = client.post(
                "/api/ai/run",
                json={
                    "doc_id": doc_fb.id,
                    "profile": "openastroai_denoise",
                    "model_name": "builtin",
                    "prefer_coreml": False,
                    "create_new": False,
                },
            )
            assert r_fb.status_code == 200
            assert r_fb.json()["ai_info"]["fallback_used"] is True
            fb_pixels = workspace.get_doc(doc_fb.id).data.copy()
            fb_proj = save_project_bytes(workspace.get_doc(doc_fb.id))
        # Now restore with real ONNX weights present -> must remain fallback with identical pixels!
        restored_fb = load_project_bytes(fb_proj, workspace)
        try:
            np.testing.assert_allclose(restored_fb.data, fb_pixels, atol=1e-6)
        finally:
            workspace.delete_doc(restored_fb.id)
    finally:
        workspace.delete_doc(doc_fb.id)

    # 2. Failed delete/toggle on missing AI weights is transactional (HTTP 400, history & revision untouched) (P0-03, P2-03)
    # Also undone AI step still allows project load when model disappears (P0-02)
    doc_tx = workspace.create_document("tx_hist.fits", rgb.copy())
    try:
        inv_res = client.post("/api/processes/run", json={"doc_id": doc_tx.id, "op": "invert", "params": {}})
        assert inv_res.status_code == 200, inv_res.text
        ai_res = client.post(
            "/api/ai/run",
            json={
                "doc_id": doc_tx.id,
                "profile": "openastroai_denoise",
                "tile_size": 96,
                "overlap": 32,
                "prefer_coreml": False,
                "create_new": False,
            },
        )
        assert ai_res.status_code == 200
        d_tx = workspace.get_doc(doc_tx.id)
        rev_before = d_tx.revision
        len_before = len(d_tx.history)
        px_before = d_tx.data.copy()
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            del_fail = client.delete(f"/api/documents/{doc_tx.id}/history/1")
            assert del_fail.status_code == 400
            tog_fail = client.post(f"/api/documents/{doc_tx.id}/history/1/toggle")
            assert tog_fail.status_code == 400
            assert len(d_tx.history) == len_before
            assert d_tx.revision == rev_before
            np.testing.assert_array_equal(d_tx.data, px_before)

        # Undo AI step, save project, remove weights, and verify load still succeeds (P0-02)
        assert d_tx.jump_history(1) is True
        undone_proj = save_project_bytes(d_tx)
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            rest_undone = load_project_bytes(undone_proj, workspace)
            try:
                assert rest_undone.history_index == 1
                np.testing.assert_allclose(rest_undone.data, d_tx.data, atol=1e-6)
            finally:
                workspace.delete_doc(rest_undone.id)
    finally:
        workspace.delete_doc(doc_tx.id)

    # 3. CoreML package cache invalidates on graph edits & requires package_sha256 in provenance (P1-05)
    pkg = tmp_path / "Mock.mlpackage"
    wdir = pkg / "Data" / "com.apple.CoreML" / "weights"
    wdir.mkdir(parents=True)
    (wdir / "weight.bin").write_bytes(b"weights_v1")
    graph_file = pkg / "Data" / "com.apple.CoreML" / "model.mlmodel"
    graph_file.write_bytes(b"graph_v1")
    sha1 = ai_mod._coreml_package_sha256(pkg)
    # Manifest with only source_onnx_sha256 (missing package_sha256) must NOT pass verification
    (pkg / "astrolab_provenance.json").write_text(json.dumps({"source_onnx_sha256": "a" * 64}), encoding="utf-8")
    assert ai_mod._coreml_matches_onnx_sha(pkg, "a" * 64) is False
    # Manifest with matching package_sha256 passes
    (pkg / "astrolab_provenance.json").write_text(
        json.dumps({"source_onnx_sha256": "a" * 64, "package_sha256": sha1}), encoding="utf-8"
    )
    assert ai_mod._coreml_matches_onnx_sha(pkg, "a" * 64) is True
    # Mutating model.mlmodel while leaving weight.bin untouched invalidates digest & fails verification immediately
    graph_file.write_bytes(b"graph_v2_modified")
    sha2 = ai_mod._coreml_package_sha256(pkg)
    assert sha2 != sha1
    assert ai_mod._coreml_matches_onnx_sha(pkg, "a" * 64) is False

    # 4. External manifest sharing weights with built-in profile must NOT block either profile (P1-06)
    ai_mod.register_external_ai_manifest(
        {"id": "ext_shared_denoise", "name": "Shared Denoise", "task": "denoise", "onnx_file": str((MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx").resolve())}
    )
    try:
        out_ext, meta_ext = run_ai_task(rgb, profile="ext_shared_denoise", tile_size=96, overlap=32, prefer_coreml=False)
        out_orig, meta_orig = run_ai_task(rgb, profile="openastroai_denoise", tile_size=96, overlap=32, prefer_coreml=False)
        assert meta_ext["fallback_used"] is False and meta_orig["fallback_used"] is False
        assert out_ext.shape == rgb.shape and out_orig.shape == rgb.shape
    finally:
        ai_mod.AI_MODEL_PROFILES.pop("ext_shared_denoise", None)
        ai_mod.EXTERNAL_AI_MANIFESTS.pop("ext_shared_denoise", None)


def test_openastroai_round4_concurrency_pinning_masks_ort_and_cache_hardening(tmp_path: Path, monkeypatch) -> None:
    import errno
    import os
    import shutil
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from backend.engine.pipeline import execute_recipe
    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.state import HistoryEntry

    rgb = _make_synthetic_astro(96, 96, rgb=True)
    client = TestClient(app)
    empty_dir = tmp_path / "empty_models_r4"
    empty_dir.mkdir()

    # 1. P0-01: Concurrent delete_step(1) on [original, invert, AI] rejects duplicate and preserves AI step
    doc_conc = workspace.create_document("conc_del.fits", rgb.copy())
    try:
        assert client.post("/api/processes/run", json={"doc_id": doc_conc.id, "op": "invert", "params": {}}).status_code == 200
        assert client.post(
            "/api/ai/run",
            json={"doc_id": doc_conc.id, "profile": "openastroai_denoise", "tile_size": 96, "overlap": 32, "prefer_coreml": False},
        ).status_code == 200
        d_conc = workspace.get_doc(doc_conc.id)
        assert len(d_conc.history) == 3

        barrier = threading.Barrier(2)
        orig_stage = d_conc._stage_replay

        def _sync_stage(*args, **kwargs):
            try:
                barrier.wait(timeout=5.0)
            except threading.BrokenBarrierError:
                pass
            return orig_stage(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(d_conc, "_stage_replay", _sync_stage)
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(client.delete, f"/api/documents/{doc_conc.id}/history/1")
                f2 = pool.submit(client.delete, f"/api/documents/{doc_conc.id}/history/1")
                codes = sorted([f1.result().status_code, f2.result().status_code])
        assert codes == [200, 409]
        assert len(d_conc.history) == 2
        assert d_conc.history[1].op == "ai_onnx"
    finally:
        workspace.delete_doc(doc_conc.id)

    # 2. P0-02: Generic /processes/run missing-weight AI pins fallback on reload, and partial edit_step preserves pins
    doc_proc = workspace.create_document("proc_ai_pin.fits", rgb.copy())
    try:
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            r_proc = client.post(
                "/api/processes/run",
                json={
                    "doc_id": doc_proc.id,
                    "op": "ai_onnx",
                    "params": {"profile": "openastroai_denoise", "model_name": "builtin", "prefer_coreml": False},
                },
            )
            assert r_proc.status_code == 200, r_proc.text
            d_proc = workspace.get_doc(doc_proc.id)
            assert d_proc.history[1].params.get("fallback_used") is True
            assert d_proc.history[1].params.get("pinned_replay") is True
            px_fb = d_proc.data.copy()
            raw_proj = save_project_bytes(d_proc)
        rest_proc = load_project_bytes(raw_proj, workspace)
        try:
            np.testing.assert_allclose(rest_proc.data, px_fb, atol=1e-6)
        finally:
            workspace.delete_doc(rest_proc.id)

        # Partial edit_step on fallback-pinned AI step must keep fallback_used=True even when real weights exist
        e_res = client.post(f"/api/documents/{doc_proc.id}/history/1/edit", json={"params": {"blend_amount": 0.5}})
        assert e_res.status_code == 200, e_res.text
        assert d_proc.history[1].params.get("fallback_used") is True
        assert d_proc.history[1].params.get("pinned_replay") is True
    finally:
        workspace.delete_doc(doc_proc.id)

    # 3. P0-03: Omitted profile + pre_stretch/target_bg round-trips identically, and mutable external preset defaults don't drift replay
    doc_omit = workspace.create_document("omit_prof.fits", rgb.copy())
    try:
        r_omit = client.post(
            "/api/ai/run",
            json={
                "doc_id": doc_omit.id,
                "task": "denoise",
                "profile": None,
                "model_name": "builtin",
                "pre_stretch": True,
                "target_bg": 0.06,
                "prefer_coreml": False,
            },
        )
        assert r_omit.status_code == 200, r_omit.text
        d_omit = workspace.get_doc(doc_omit.id)
        px_omit = d_omit.data.copy()
        proj_omit = save_project_bytes(d_omit)
        rest_omit = load_project_bytes(proj_omit, workspace)
        try:
            np.testing.assert_allclose(rest_omit.data, px_omit, atol=1e-6)
        finally:
            workspace.delete_doc(rest_omit.id)
    finally:
        workspace.delete_doc(doc_omit.id)

    ai_mod.register_external_ai_manifest(
        {
            "id": "ext_mutable_preset",
            "name": "Mutable Preset",
            "task": "denoise",
            "onnx_file": str((MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx").resolve()),
            "default_cond": [1.0, 0.25],
            "target_bg": 0.20,
        }
    )
    doc_mut = workspace.create_document("mut_preset.fits", rgb.copy())
    try:
        r_mut = client.post(
            "/api/ai/run",
            json={"doc_id": doc_mut.id, "profile": "ext_mutable_preset", "tile_size": 96, "overlap": 32, "prefer_coreml": False},
        )
        assert r_mut.status_code == 200, r_mut.text
        px_mut = workspace.get_doc(doc_mut.id).data.copy()
        # Mutate preset defaults after initial run -> toggle off/on must still reproduce original pixels
        ai_mod.AI_MODEL_PROFILES["ext_mutable_preset"]["default_cond"] = [1.0, 0.95]
        ai_mod.AI_MODEL_PROFILES["ext_mutable_preset"]["target_bg"] = 0.05
        assert client.post(f"/api/documents/{doc_mut.id}/history/1/toggle").status_code == 200
        assert client.post(f"/api/documents/{doc_mut.id}/history/1/toggle").status_code == 200
        np.testing.assert_allclose(workspace.get_doc(doc_mut.id).data, px_mut, atol=1e-5)
    finally:
        workspace.delete_doc(doc_mut.id)
        ai_mod.AI_MODEL_PROFILES.pop("ext_mutable_preset", None)
        ai_mod.EXTERNAL_AI_MANIFESTS.pop("ext_mutable_preset", None)

    # 4. P1-02 & P1-03: Failed replay leaves historical WCS untouched, ENOSPC offload keeps RAM intact, and raw ORT Fail -> RuntimeError/400
    doc_wcs = workspace.create_document(
        "wcs_fail.fits",
        rgb.copy(),
        header={"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 48.0, "CRPIX2": 48.0, "CRVAL1": 10.0, "CRVAL2": 20.0},
    )
    try:
        assert client.post("/api/processes/run", json={"doc_id": doc_wcs.id, "op": "invert", "params": {}}).status_code == 200
        assert client.post(
            "/api/ai/run",
            json={"doc_id": doc_wcs.id, "profile": "openastroai_denoise", "tile_size": 96, "overlap": 32, "prefer_coreml": False},
        ).status_code == 200
        d_wcs = workspace.get_doc(doc_wcs.id)
        d_wcs.header["CRPIX1"] = 99.0
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            r_fail = client.post(f"/api/documents/{doc_wcs.id}/history/1/toggle")
            assert r_fail.status_code == 400
        # Historical WCS on step 0 must NOT have been mutated to 99.0 by the failed toggle
        assert d_wcs.history[0].wcs["CRPIX1"] == 48.0

        # Simulated raw ORT Fail-like Exception (not RuntimeError) must normalize to RuntimeError -> HTTP 400 on toggle
        class _FakeOrtFail(Exception):
            pass

        class _BoomSess:
            def get_inputs(self):
                return [type("M", (), {"name": "in", "shape": [1, 3, "h", "w"]})()]

            def get_outputs(self):
                return [type("M", (), {"name": "out", "shape": [1, 3, "h", "w"]})()]

            def run(self, *_a, **_kw):
                raise _FakeOrtFail("simulated ORT Fail")

        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "_open_session", lambda *a, **kw: (_BoomSess(), "CPUExecutionProvider"))
            r_ort = client.post(f"/api/documents/{doc_wcs.id}/history/1/toggle")
            assert r_ort.status_code == 400

        # ENOSPC during mmap offload keeps data in RAM without failing delete_step mid-commit
        def _enospc(*_a, **_kw):
            raise OSError(errno.ENOSPC, "No space left on device")

        with monkeypatch.context() as mp:
            mp.setattr(HistoryEntry, "offload_to_disk", _enospc)
            d_wcs.mmap_threshold_bytes = 1
            r_del_ok = client.delete(f"/api/documents/{doc_wcs.id}/history/1")
            assert r_del_ok.status_code == 200
            assert len(d_wcs.history) == 2
            assert d_wcs.data.shape == rgb.shape
    finally:
        workspace.delete_doc(doc_wcs.id)

    # 5. P1-04 & P1-05: Staged atomic recipe/batch (no partial commit on missing-weight AI) & radial-masked recipe fidelity
    doc_rec = workspace.create_document("recipe_atomic.fits", rgb.copy())
    try:
        px0 = workspace.get_doc(doc_rec.id).data.copy()
        rev0 = workspace.get_doc(doc_rec.id).revision
        bad_steps = [
            {"op": "invert", "label": "反相", "params": {}},
            {"op": "ai_onnx", "label": "Missing AI", "params": {"model_name": "nonexistent_weight_xyz.onnx"}},
        ]
        r_rec = client.post("/api/processes/recipe/run", json={"doc_id": doc_rec.id, "steps": bad_steps})
        assert r_rec.status_code == 400
        assert len(workspace.get_doc(doc_rec.id).history) == 1
        assert workspace.get_doc(doc_rec.id).revision == rev0
        np.testing.assert_array_equal(workspace.get_doc(doc_rec.id).data, px0)

        r_batch = client.post("/api/batch/apply", json={"doc_ids": [doc_rec.id], "steps": bad_steps})
        assert r_batch.status_code == 400
        assert len(workspace.get_doc(doc_rec.id).history) == 1

        # Radial-masked AI denoise export -> replay on unmasked copy must match pixel-for-pixel
        d_rec = workspace.get_doc(doc_rec.id)
        d_rec.mask_spec = {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.35, "ry": 0.35, "feather": 0.12}
        d_rec.mask_enabled = True
        d_rec.mask_inverted = False
        r_masked = client.post(
            "/api/ai/run",
            json={"doc_id": doc_rec.id, "profile": "openastroai_denoise", "tile_size": 96, "overlap": 32, "prefer_coreml": False},
        )
        assert r_masked.status_code == 200
        masked_px = d_rec.data.copy()
        recipe = client.get(f"/api/documents/{doc_rec.id}/recipe").json()
        assert recipe["steps"][0].get("mask_spec") is not None

        out_cli, _ = execute_recipe(rgb.copy(), recipe["steps"])
        np.testing.assert_allclose(out_cli, masked_px, atol=1e-5)

        doc_unmasked = workspace.create_document("unmasked_target.fits", rgb.copy())
        try:
            r_rep = client.post("/api/processes/recipe/run", json={"doc_id": doc_unmasked.id, "steps": recipe["steps"]})
            assert r_rep.status_code == 200, r_rep.text
            np.testing.assert_allclose(workspace.get_doc(doc_unmasked.id).data, masked_px, atol=1e-5)
        finally:
            workspace.delete_doc(doc_unmasked.id)
    finally:
        workspace.delete_doc(doc_rec.id)

    # 6. P1-06: Reserved built-in profile IDs cannot be hijacked by external manifests
    try:
        ai_mod.register_external_ai_manifest(
            {"id": "openastroai_starsep", "name": "Hijack", "task": "starless", "onnx_file": str((MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx").resolve())}
        )
        assert False, "Expected ValueError blocking built-in profile ID overwrite"
    except ValueError as exc:
        assert "内置" in str(exc)

    # 7. P1-07: Same-size replacement with restored mtime invalidates CoreML provenance & pinned ONNX verification immediately
    pkg = tmp_path / "SameSize.mlpackage"
    wdir = pkg / "Data" / "com.apple.CoreML" / "weights"
    wdir.mkdir(parents=True)
    wfile = wdir / "weight.bin"
    wfile.write_bytes(b"AAAA1111BBBB2222")
    st_before = wfile.stat()
    sha_pkg = ai_mod._coreml_package_sha256(pkg)
    (pkg / "astrolab_provenance.json").write_text(
        json.dumps({"source_onnx_sha256": "b" * 64, "package_sha256": sha_pkg}), encoding="utf-8"
    )
    assert ai_mod._coreml_matches_onnx_sha(pkg, "b" * 64) is True
    # Overwrite with SAME byte length and restore exact original mtime (no cache clear!)
    wfile.write_bytes(b"CCCC3333DDDD4444")
    os.utime(wfile, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    assert ai_mod._coreml_matches_onnx_sha(pkg, "b" * 64) is False

    # 8. P2-01 & P2-05: External ONNX outside MODEL_DIR survives toggle, and unrelated-basename symlink exercises samefile()
    ext_onnx = tmp_path / "custom_outside_model.onnx"
    shutil.copy2(MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx", ext_onnx)
    doc_ext = workspace.create_document("ext_onnx_toggle.fits", rgb.copy())
    try:
        r_ext = client.post(
            "/api/ai/run",
            json={
                "doc_id": doc_ext.id,
                "task": "denoise",
                "profile": "custom",
                "model_name": str(ext_onnx),
                "tile_size": 96,
                "overlap": 32,
                "prefer_coreml": False,
            },
        )
        assert r_ext.status_code == 200, r_ext.text
        px_ext = workspace.get_doc(doc_ext.id).data.copy()
        assert workspace.get_doc(doc_ext.id).history[1].params.get("resolved_model_path") == str(ext_onnx.resolve())
        assert client.post(f"/api/documents/{doc_ext.id}/history/1/toggle").status_code == 200
        assert client.post(f"/api/documents/{doc_ext.id}/history/1/toggle").status_code == 200
        np.testing.assert_allclose(workspace.get_doc(doc_ext.id).data, px_ext, atol=1e-5)
    finally:
        workspace.delete_doc(doc_ext.id)

    unrelated_sym = tmp_path / "totally_unrelated_alias.onnx"
    unrelated_sym.symlink_to((MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx").resolve())
    try:
        run_ai_task(rgb, profile="openastroai_deconv_rgb", model_name=str(unrelated_sym), prefer_coreml=False)
        assert False, "Expected ValueError on unrelated-basename symlink via os.path.samefile()"
    except ValueError as exc:
        assert "不兼容" in str(exc)


def test_openastroai_round5_toctou_concurrency_raster_recipe_and_nested_models(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import shutil
    import threading
    import time

    from backend.engine.pipeline import execute_recipe
    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.api import jobs as jobs_api

    rgb = _make_synthetic_astro(64, 64, rgb=True)
    client = TestClient(app)
    empty_dir = tmp_path / "empty_models_r5"
    empty_dir.mkdir()

    # 1. P0-01 & P1-03: Concurrent edit during sync /ai/run rejects stale in-place commit with 409; create_new keeps original WCS
    doc_sync = workspace.create_document(
        "sync_race.fits",
        rgb.copy(),
        header={"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 32.0, "CRPIX2": 32.0, "CRVAL1": 10.0, "CRVAL2": 20.0},
    )
    try:
        real_run_ai = ai_mod.run_ai_task

        def _mutating_run_ai(*args, **kwargs):
            res = real_run_ai(*args, **kwargs)
            # Simulate concurrent invert finishing before /ai/run commits
            assert client.post("/api/processes/run", json={"doc_id": doc_sync.id, "op": "invert", "params": {}}).status_code == 200
            return res

        import backend.api.tools as tools_api

        with monkeypatch.context() as mp:
            mp.setattr(tools_api, "run_ai_task", _mutating_run_ai)
            r_stale = client.post(
                "/api/ai/run",
                json={"doc_id": doc_sync.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
            )
            assert r_stale.status_code == 409

        # create_new=True while doc header/pixels mutate concurrently must inherit ORIGINAL uncropped WCS (P1-03)
        def _crop_during_create_new(*args, **kwargs):
            res = real_run_ai(*args, **kwargs)
            with doc_sync.lock:
                doc_sync.header["CRPIX1"] = 12.0
                doc_sync._bump_revision()
            return res

        with monkeypatch.context() as mp:
            mp.setattr(tools_api, "run_ai_task", _crop_during_create_new)
            r_new = client.post(
                "/api/ai/run",
                json={"doc_id": doc_sync.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False, "create_new": True},
            )
            assert r_new.status_code == 200
            new_doc_id = r_new.json()["document"]["id"]
            try:
                assert workspace.get_doc(new_doc_id).header["CRPIX1"] == 32.0
            finally:
                workspace.delete_doc(new_doc_id)
    finally:
        workspace.delete_doc(doc_sync.id)

    # 2. P0-02: edit_step switching AI model_name -> "builtin" recanonicalizes pins so missing-weight reload matches identically
    doc_ed = workspace.create_document("edit_repin.fits", rgb.copy())
    try:
        r_init = client.post(
            "/api/ai/run",
            json={"doc_id": doc_ed.id, "task": "denoise", "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        )
        assert r_init.status_code == 200
        # Switch model_name -> builtin (triggers pin reset & fresh recanonicalization in edit_step)
        r_ed = client.post(
            f"/api/documents/{doc_ed.id}/history/1/edit",
            json={"params": {"model_name": "builtin", "blend_amount": 0.7}},
        )
        assert r_ed.status_code == 200, r_ed.text
        d_ed = workspace.get_doc(doc_ed.id)
        assert d_ed.history[1].params.get("pinned_replay") is True
        assert d_ed.history[1].params.get("model_sha256")
        px_ed = d_ed.data.copy()
        proj_ed = save_project_bytes(d_ed)
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            rest_ed = load_project_bytes(proj_ed, workspace)
            try:
                np.testing.assert_allclose(rest_ed.data, px_ed, atol=1e-6)
            finally:
                workspace.delete_doc(rest_ed.id)
    finally:
        workspace.delete_doc(doc_ed.id)

    # 3. P0-03: save_project_bytes snapshots under doc.lock (pixels & params always consistent)
    doc_snap = workspace.create_document("proj_atomic.fits", rgb.copy())
    try:
        assert client.post(
            "/api/ai/run",
            json={"doc_id": doc_snap.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        ).status_code == 200
        d_snap = workspace.get_doc(doc_snap.id)
        saved_raw: dict[str, bytes] = {}
        entered = threading.Event()
        release = threading.Event()

        def _hold_and_edit():
            with d_snap.lock:
                entered.set()
                release.wait(timeout=2.0)
                d_snap.history[1].params["blend_amount"] = 0.25
                d_snap.history[1].data = np.full_like(d_snap.data, 0.25)

        def _saver():
            entered.wait(timeout=2.0)
            saved_raw["bytes"] = save_project_bytes(d_snap)

        t1 = threading.Thread(target=_hold_and_edit)
        t2 = threading.Thread(target=_saver)
        t1.start()
        t2.start()
        entered.wait(timeout=2.0)
        time.sleep(0.05)
        assert "bytes" not in saved_raw  # Blocked on doc.lock until mutation finishes
        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        rest_s = load_project_bytes(saved_raw["bytes"], workspace)
        try:
            assert rest_s.history[1].params["blend_amount"] == 0.25
        finally:
            workspace.delete_doc(rest_s.id)
    finally:
        workspace.delete_doc(doc_snap.id)

    # 4. P0-04: ONNX bytes read once & passed directly to ORT (swapping file on disk mid-load cannot run swapped weights under old SHA)
    id_bytes = ai_mod.build_minimal_onnx_test_model(channels=3, op_type="Identity")
    inv_bytes = ai_mod.build_minimal_onnx_test_model(channels=3, op_type="Reciprocal")
    swapped_onnx = tmp_path / "toctou_model.onnx"
    swapped_onnx.write_bytes(id_bytes)
    real_open = ai_mod._open_session

    def _swap_before_open(model_source, prefer_coreml=True, *, content_sha=None, model_bytes=None):
        # Swap file on disk AFTER digest calculation, BEFORE ORT session creation
        swapped_onnx.write_bytes(inv_bytes)
        return real_open(model_source, prefer_coreml=prefer_coreml, content_sha=content_sha, model_bytes=model_bytes)

    with monkeypatch.context() as mp:
        mp.setattr(ai_mod, "_open_session", _swap_before_open)
        out_id, meta_id = run_ai_task(
            rgb,
            task="denoise",
            profile="custom",
            model_name=str(swapped_onnx),
            tile_size=64,
            overlap=16,
            prefer_coreml=False,
        )
    # Output MUST match Identity (the original hashed bytes), NOT Reciprocal!
    assert meta_id["model_sha256"] == hashlib.sha256(id_bytes).hexdigest().lower()
    np.testing.assert_allclose(out_id, rgb, atol=1e-5)

    # 5. P0-05: Cancelling async auto_pipeline does NOT delete a concurrently committed AI edit
    doc_pipe = workspace.create_document("pipe_cancel.fits", rgb.copy())
    try:
        step_entered = threading.Event()
        step_release = threading.Event()
        real_apply = jobs_api.apply_single_step

        def _slow_step(*args, **kwargs):
            step_entered.set()
            step_release.wait(timeout=3.0)
            return real_apply(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(jobs_api, "apply_single_step", _slow_step)
            j_res = client.post("/api/jobs/submit", json={"kind": "auto_pipeline", "doc_id": doc_pipe.id, "params": {"preset": "broadband_nebula"}})
            assert j_res.status_code == 200
            jid = j_res.json()["id"]
            assert step_entered.wait(timeout=3.0)
            # Commit a separate AI edit while preset is running
            ai_c = client.post(
                "/api/ai/run",
                json={"doc_id": doc_pipe.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
            )
            assert ai_c.status_code == 200
            assert len(workspace.get_doc(doc_pipe.id).history) == 2
            # Cancel the preset and let worker observe cancellation
            assert client.post(f"/api/jobs/{jid}/cancel").status_code == 200
            step_release.set()
            for _ in range(50):
                st = client.get(f"/api/jobs/{jid}").json()["status"]
                if st in ("cancelled", "failed", "succeeded"):
                    break
                time.sleep(0.05)
            # The separately committed AI edit MUST still exist!
            assert len(workspace.get_doc(doc_pipe.id).history) == 2
            assert workspace.get_doc(doc_pipe.id).history[1].op == "ai_onnx"
    finally:
        workspace.delete_doc(doc_pipe.id)

    # 6. P1-01, P1-02, P1-04, P1-05, P1-09, P2-01, P2-04: Uppercase AI_ONNX, header/mask 409, raster mask recipe, nested model, v105 400
    doc_upper = workspace.create_document("upper_op.fits", rgb.copy())
    try:
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", empty_dir)
            r_up = client.post(
                "/api/processes/recipe/run",
                json={"doc_id": doc_upper.id, "steps": [{"op": "AI_ONNX", "label": "Upper AI", "params": {"profile": "openastroai_denoise", "model_name": "builtin", "prefer_coreml": False}}]},
            )
            assert r_up.status_code == 200, r_up.text
            d_up = workspace.get_doc(doc_upper.id)
            assert d_up.history[1].op == "ai_onnx"
            assert d_up.history[1].params.get("fallback_used") is True
            px_up = d_up.data.copy()
            proj_up = save_project_bytes(d_up)
        # Reload with real weights installed -> stays fallback with 0.0 error
        rest_up = load_project_bytes(proj_up, workspace)
        try:
            np.testing.assert_allclose(rest_up.data, px_up, atol=1e-6)
        finally:
            workspace.delete_doc(rest_up.id)
    finally:
        workspace.delete_doc(doc_upper.id)

    # P1-02: /header edit during staged toggle returns 409 and preserves CRPIX1
    doc_hdr = workspace.create_document(
        "hdr_race.fits",
        rgb.copy(),
        header={"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 32.0, "CRPIX2": 32.0, "CRVAL1": 10.0, "CRVAL2": 20.0},
    )
    try:
        assert client.post("/api/processes/run", json={"doc_id": doc_hdr.id, "op": "invert", "params": {}}).status_code == 200
        d_hdr = workspace.get_doc(doc_hdr.id)
        orig_stage = d_hdr._stage_replay

        def _edit_hdr_mid_toggle(*args, **kwargs):
            res = orig_stage(*args, **kwargs)
            assert client.post(f"/api/documents/{doc_hdr.id}/header", json={"set_keys": {"CRPIX1": "44.5"}}).status_code == 200
            return res

        with monkeypatch.context() as mp:
            mp.setattr(d_hdr, "_stage_replay", _edit_hdr_mid_toggle)
            r_tog_hdr = client.post(f"/api/documents/{doc_hdr.id}/history/1/toggle")
            assert r_tog_hdr.status_code == 409
        assert d_hdr.header["CRPIX1"] == "44.5"
    finally:
        workspace.delete_doc(doc_hdr.id)

    # P1-04 & P1-05: Mask detach during recipe staging returns 409; all-zero raster mask exported & replayed with 0 delta
    doc_rm = workspace.create_document("raster_mask_doc.fits", rgb.copy())
    doc_zero_mask = workspace.create_document("zero_mask.fits", np.zeros((64, 64), dtype=np.float32))
    try:
        assert client.post(
            "/api/processes/mask/attach",
            json={"doc_id": doc_rm.id, "mask_doc_id": doc_zero_mask.id, "enabled": True, "inverted": False},
        ).status_code == 200

        # P1-04: detach mask mid-recipe staging -> 409
        import backend.api.processes as proc_api

        orig_step = proc_api.apply_single_step

        def _detach_mid_recipe(*args, **kwargs):
            res = orig_step(*args, **kwargs)
            assert client.post("/api/processes/mask/detach", json={"doc_id": doc_rm.id}).status_code == 200
            return res

        with monkeypatch.context() as mp:
            mp.setattr(proc_api, "apply_single_step", _detach_mid_recipe)
            r_m409 = client.post("/api/processes/recipe/run", json={"doc_id": doc_rm.id, "steps": [{"op": "invert", "params": {}}]})
            assert r_m409.status_code == 409

        # Re-attach all-zero raster mask, run AI, export recipe, replay on unmasked copy -> 0 pixel change (P1-05)
        assert client.post(
            "/api/processes/mask/attach",
            json={"doc_id": doc_rm.id, "mask_doc_id": doc_zero_mask.id, "enabled": True, "inverted": False},
        ).status_code == 200
        assert client.post(
            "/api/ai/run",
            json={"doc_id": doc_rm.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        ).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(doc_rm.id).data, rgb, atol=1e-6)
        rec_rm = client.get(f"/api/documents/{doc_rm.id}/recipe").json()
        assert rec_rm["steps"][0]["mask_spec"]["type"] == "raster_inline"
        out_rm, _ = execute_recipe(rgb.copy(), rec_rm["steps"])
        np.testing.assert_allclose(out_rm, rgb, atol=1e-6)
    finally:
        workspace.delete_doc(doc_rm.id)
        workspace.delete_doc(doc_zero_mask.id)

    # P1-09 & P2-01: External model recipe strips local path; nested ONNX inside MODEL_DIR/sub/ replays cleanly across toggle
    nested_root = tmp_path / "nested_models_dir"
    nested_sub = nested_root / "subdir"
    nested_sub.mkdir(parents=True)
    nested_file = nested_sub / "custom_nested.onnx"
    shutil.copy2(MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx", nested_file)
    doc_nest = workspace.create_document("nested_model.fits", rgb.copy())
    try:
        with monkeypatch.context() as mp:
            mp.setattr(ai_mod, "MODEL_DIR", nested_root)
            r_nest = client.post(
                "/api/ai/run",
                json={"doc_id": doc_nest.id, "task": "denoise", "profile": "custom", "model_name": "subdir/custom_nested.onnx", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
            )
            assert r_nest.status_code == 200, r_nest.text
            assert workspace.get_doc(doc_nest.id).history[1].params["model_name"] == "subdir/custom_nested.onnx"
            px_nest = workspace.get_doc(doc_nest.id).data.copy()
            assert client.post(f"/api/documents/{doc_nest.id}/history/1/toggle").status_code == 200
            assert client.post(f"/api/documents/{doc_nest.id}/history/1/toggle").status_code == 200
            np.testing.assert_allclose(workspace.get_doc(doc_nest.id).data, px_nest, atol=1e-5)
    finally:
        workspace.delete_doc(doc_nest.id)

    ext_file = tmp_path / "ext_priv_model.onnx"
    shutil.copy2(MODEL_DIR / "AstroDenoiseNAFNet_fp32.onnx", ext_file)
    doc_priv = workspace.create_document("priv_recipe.fits", rgb.copy())
    try:
        r_priv = client.post(
            "/api/ai/run",
            json={"doc_id": doc_priv.id, "task": "denoise", "profile": "custom", "model_name": str(ext_file), "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        )
        assert r_priv.status_code == 200
        rec_priv_txt = json.dumps(client.get(f"/api/documents/{doc_priv.id}/recipe").json())
        assert str(tmp_path) not in rec_priv_txt
        assert "resolved_model_path" not in rec_priv_txt
    finally:
        workspace.delete_doc(doc_priv.id)

    # P2-04: /api/v105/ai/manifests/register returns HTTP 400 (not 500) for reserved built-in ID
    r_v105 = client.post(
        "/api/v105/ai/manifests/register",
        json={"id": "openastroai_starsep", "name": "Hijack", "task": "starless", "onnx_file": str(ext_file)},
    )
    assert r_v105.status_code == 400


def test_openastroai_round6_job_cancel_lock_dedicated_409_profile_switch_and_recipe_guards(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    import backend.api.jobs as jobs_api
    import backend.api.processes as proc_api
    import backend.api.tools as tools_api
    from backend.engine.project import load_project_bytes, save_project_bytes

    rgb = _make_synthetic_astro(64, 64, rgb=True)
    client = TestClient(app)

    # 1. R6-P0-01: Cancel async process/auto_pipeline while blocked on doc.lock -> worker aborts cleanly with ZERO commit
    doc_can = workspace.create_document("cancel_lock.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    try:
        in_compute = threading.Event()
        release_compute = threading.Event()
        real_run_proc = jobs_api.run_registered_process

        def _signal_then_run(op_id, data, params):
            in_compute.set()
            release_compute.wait(timeout=3.0)
            return real_run_proc(op_id, data, params)

        with monkeypatch.context() as mp:
            mp.setattr(jobs_api, "run_registered_process", _signal_then_run)
            j_res = client.post("/api/jobs/submit", json={"kind": "process", "doc_id": doc_can.id, "op": "invert", "params": {}})
            assert j_res.status_code == 200
            jid = j_res.json()["id"]
            assert in_compute.wait(timeout=3.0)
            # Hold doc.lock while releasing compute so worker blocks right at `with doc.lock:` before begin_commit()
            with doc_can.lock:
                release_compute.set()
                time.sleep(0.08)
                cancel_res = client.post(f"/api/jobs/{jid}/cancel")
                assert cancel_res.status_code == 200
            # Release doc.lock -> worker acquires lock, sees cancel_event in begin_commit(), and MUST NOT mutate pixels!
            for _ in range(50):
                st = client.get(f"/api/jobs/{jid}").json()["status"]
                if st in ("cancelled", "completed", "failed"):
                    break
                time.sleep(0.03)
            assert client.get(f"/api/jobs/{jid}").json()["status"] == "cancelled"
            assert len(doc_can.history) == 1
            np.testing.assert_allclose(doc_can.data, 0.25, atol=1e-6)
    finally:
        workspace.delete_doc(doc_can.id)

    # 2. R6-P0-02: Dedicated /mlt endpoint rejects stale concurrent commit with HTTP 409
    doc_mlt = workspace.create_document("mlt_race.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    try:
        real_mlt = proc_api.mlt_denoise

        def _mlt_with_concurrent_invert(arr, layers):
            out = real_mlt(arr, layers)
            assert client.post("/api/processes/run", json={"doc_id": doc_mlt.id, "op": "invert", "params": {}}).status_code == 200
            return out

        with monkeypatch.context() as mp:
            mp.setattr(proc_api, "mlt_denoise", _mlt_with_concurrent_invert)
            r_mlt = client.post("/api/processes/mlt", json={"doc_id": doc_mlt.id})
            assert r_mlt.status_code == 409
        np.testing.assert_allclose(doc_mlt.data, 0.75, atol=1e-6)
    finally:
        workspace.delete_doc(doc_mlt.id)

    # 3. R6-P1-02: Editing Denoise step to Deconv RGB using ONLY `profile` clears stale model/cond/guard_margin and succeeds
    doc_sw = workspace.create_document("profile_switch.fits", rgb.copy())
    try:
        r_den = client.post(
            "/api/ai/run",
            json={"doc_id": doc_sw.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        )
        assert r_den.status_code == 200
        r_sw = client.post(
            f"/api/documents/{doc_sw.id}/history/1/edit",
            json={"params": {"profile": "openastroai_deconv_rgb"}},
        )
        assert r_sw.status_code == 200, r_sw.text
        p_after = workspace.get_doc(doc_sw.id).history[1].params
        assert p_after["profile"] == "openastroai_deconv_rgb"
        assert p_after["task"] == "deconv"
        assert p_after["model_name"] == "AstroDeconvRGB_fp32.onnx"
        assert p_after["guard_margin"] > 0
        assert len(p_after["cond_vec"]) == 3
    finally:
        workspace.delete_doc(doc_sw.id)

    # 4. R6-P1-03: Disabling upstream crop rejects mismatched downstream raster mask with 400; project save/load preserves active raster mask
    doc_crop = workspace.create_document("crop_mask.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    mask_32 = workspace.create_document("zero32.fits", np.zeros((32, 32), dtype=np.float32))
    try:
        assert client.post(
            "/api/processes/run",
            json={"doc_id": doc_crop.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}},
        ).status_code == 200
        assert client.post(
            "/api/processes/mask/attach",
            json={"doc_id": doc_crop.id, "mask_doc_id": mask_32.id, "enabled": True, "inverted": False},
        ).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": doc_crop.id, "op": "invert", "params": {}}).status_code == 200
        # Disabling crop must fail with HTTP 400 (never silently dropping the 32x32 mask on a 64x64 grid!)
        r_dis = client.post(f"/api/documents/{doc_crop.id}/history/1/toggle")
        assert r_dis.status_code == 400

        # Project round-trip must preserve the active raster mask attachment!
        proj_bytes = save_project_bytes(workspace.get_doc(doc_crop.id), workspace)
        rest_doc = load_project_bytes(proj_bytes, workspace)
        try:
            assert rest_doc.mask_doc_id is not None
            assert rest_doc.mask_doc_id in workspace.documents
            rest_mask = workspace.resolve_mask(rest_doc)
            assert rest_mask is not None and rest_mask.shape == (32, 32)
            assert float(np.max(rest_mask)) == 0.0
        finally:
            if rest_doc.mask_doc_id and rest_doc.mask_doc_id in workspace.documents:
                workspace.delete_doc(rest_doc.mask_doc_id)
            workspace.delete_doc(rest_doc.id)
    finally:
        workspace.delete_doc(doc_crop.id)
        workspace.delete_doc(mask_32.id)

    # 5. R6-P1-04 & R6-P1-05: Mutating attached mask_doc during recipe staging returns 409; astrometry bumps revision under lock
    doc_m = workspace.create_document("mask_mut_target.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    mask_m = workspace.create_document("mask_mut_src.fits", np.zeros((32, 32), dtype=np.float32))
    try:
        assert client.post(
            "/api/processes/mask/attach",
            json={"doc_id": doc_m.id, "mask_doc_id": mask_m.id, "enabled": True, "inverted": False},
        ).status_code == 200
        real_step = proc_api.apply_single_step

        def _invert_mask_mid_recipe(*args, **kwargs):
            res = real_step(*args, **kwargs)
            assert client.post("/api/processes/run", json={"doc_id": mask_m.id, "op": "invert", "params": {}}).status_code == 200
            return res

        with monkeypatch.context() as mp:
            mp.setattr(proc_api, "apply_single_step", _invert_mask_mid_recipe)
            r_stale_m = client.post("/api/processes/recipe/run", json={"doc_id": doc_m.id, "steps": [{"op": "invert", "params": {}}]})
            assert r_stale_m.status_code == 409

        # R6-P1-05: Astrometry completion during staged toggle bumps revision so toggle returns 409 and keeps solved WCS
        assert client.post("/api/processes/run", json={"doc_id": doc_m.id, "op": "invert", "params": {}}).status_code == 200
        d_m = workspace.get_doc(doc_m.id)
        orig_stage = d_m._stage_replay

        def _solve_during_toggle(*args, **kwargs):
            res = orig_stage(*args, **kwargs)
            with monkeypatch.context() as mp2:
                mp2.setattr(
                    tools_api,
                    "solve_astrometry",
                    lambda *a, **kw: ({**d_m.header, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 123.4, "CRVAL2": 45.6, "CRPIX1": 16.0, "CRPIX2": 16.0}, {"ok": True}),
                )
                mp2.setattr(tools_api, "compute_annotations", lambda *a, **kw: {"objects": []})
                r_ast = client.post("/api/astrometry/solve", json={"doc_id": doc_m.id})
                assert r_ast.status_code == 200
            return res

        with monkeypatch.context() as mp:
            mp.setattr(d_m, "_stage_replay", _solve_during_toggle)
            r_tog_ast = client.post(f"/api/documents/{doc_m.id}/history/1/toggle")
            assert r_tog_ast.status_code == 409
        assert d_m.header.get("CRVAL1") == 123.4
    finally:
        workspace.delete_doc(doc_m.id)
        workspace.delete_doc(mask_m.id)

    # 6. R6-P1-09 & R6-P1-06: Truncated (>MAX_HISTORY) history & snapshot restoration reject lossy recipe export with HTTP 400; legacy path labels scrubbed
    doc_tr = workspace.create_document("trunc_recipe.fits", np.full((16, 16, 3), 0.2, dtype=np.float32))
    try:
        for _ in range(20):
            assert client.post("/api/processes/run", json={"doc_id": doc_tr.id, "op": "invert", "params": {}}).status_code == 200
        r_tr = client.get(f"/api/documents/{doc_tr.id}/recipe")
        assert r_tr.status_code == 400
    finally:
        workspace.delete_doc(doc_tr.id)

    doc_sn = workspace.create_document("snap_recipe.fits", np.full((16, 16, 3), 0.2, dtype=np.float32))
    try:
        assert client.post("/api/processes/run", json={"doc_id": doc_sn.id, "op": "invert", "params": {}}).status_code == 200
        snap = doc_sn.create_snapshot("S1")
        doc_sn.restore_snapshot(snap.id)
        r_sn = client.get(f"/api/documents/{doc_sn.id}/recipe")
        assert r_sn.status_code == 400
    finally:
        workspace.delete_doc(doc_sn.id)

    doc_lbl = workspace.create_document("legacy_lbl.fits", np.full((16, 16, 3), 0.2, dtype=np.float32))
    try:
        doc_lbl.push_history(
            label="AI 推理 (/secret/local/path/model.onnx:denoise)",
            params={"model_name": "/secret/local/path/model.onnx", "task": "denoise"},
            new_data=doc_lbl.data.copy(),
            op="ai_onnx",
        )
        rec_lbl = json.dumps(client.get(f"/api/documents/{doc_lbl.id}/recipe").json())
        assert "/secret/local/path" not in rec_lbl
    finally:
        workspace.delete_doc(doc_lbl.id)


def test_openastroai_round7_spcc_spfc_replay_deadlock_mask_nan_and_project_integrity(tmp_path: Path, monkeypatch) -> None:
    import base64
    import io
    import threading
    import time
    import zipfile
    import zlib

    import backend.api.documents as docs_api
    import backend.api.jobs as jobs_api
    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.tests.test_v8 import _synthetic_wcs_orion_plate

    client = TestClient(app)

    # 1. R7-P0-01: Dedicated SPCC and SPFC on WCS plate replay pixel-identically across .astrolab save/reload
    plate, hdr = _synthetic_wcs_orion_plate(distort=(0.65, 1.00, 1.35))
    for ep, body_extra in (
        ("/api/processes/spcc", {"white_ref": "G2V", "sensor_profile": "generic_osc"}),
        ("/api/processes/spfc", {"white_ref": "G2V", "sensor_profile": "generic_osc"}),
    ):
        d_cal = workspace.create_document("orion_cal.fits", plate.copy(), header=dict(hdr))
        try:
            r_cal = client.post(ep, json={"doc_id": d_cal.id, **body_extra})
            assert r_cal.status_code == 200, r_cal.text
            cal_px = workspace.get_doc(d_cal.id).data.copy()
            proj_raw = save_project_bytes(workspace.get_doc(d_cal.id), workspace)
            rest_cal = load_project_bytes(proj_raw, workspace)
            try:
                np.testing.assert_allclose(rest_cal.data, cal_px, atol=1e-5)
            finally:
                workspace.delete_doc(rest_cal.id)
        finally:
            workspace.delete_doc(d_cal.id)

    # 2. R7-P1-01: Cancel ai_run(create_new=True) before commit creates ZERO orphan document
    rgb = _make_synthetic_astro(64, 64, rgb=True)
    doc_cn = workspace.create_document("cn_cancel.fits", rgb.copy())
    try:
        before_ids = set(workspace.documents.keys())
        in_ai = threading.Event()
        rel_ai = threading.Event()
        real_ai = jobs_api.run_ai_task

        def _slow_ai(*args, **kwargs):
            in_ai.set()
            rel_ai.wait(timeout=3.0)
            return real_ai(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(jobs_api, "run_ai_task", _slow_ai)
            j_cn = client.post(
                "/api/jobs/submit",
                json={"kind": "ai_run", "doc_id": doc_cn.id, "params": {"profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False, "create_new": True}},
            )
            assert j_cn.status_code == 200
            jid = j_cn.json()["id"]
            assert in_ai.wait(timeout=3.0)
            assert client.post(f"/api/jobs/{jid}/cancel").status_code == 200
            rel_ai.set()
            for _ in range(50):
                st = client.get(f"/api/jobs/{jid}").json()["status"]
                if st in ("cancelled", "completed", "failed"):
                    break
                time.sleep(0.03)
            assert client.get(f"/api/jobs/{jid}").json()["status"] == "cancelled"
            assert set(workspace.documents.keys()) == before_ids
    finally:
        workspace.delete_doc(doc_cn.id)

    # 3. R7-P1-02: Changing STF midtones during bake_stf rejects stale bake with HTTP 409
    doc_stf = workspace.create_document("stf_race.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    try:
        real_apply_stf = docs_api.apply_stf_params

        def _mutate_stf_mid_bake(data, params):
            out = real_apply_stf(data, params)
            r_u = client.post(f"/api/documents/{doc_stf.id}/stf", json={"stf_params": {"shadows": [0.0, 0.0, 0.0], "midtones": [0.35, 0.35, 0.35], "highlights": [1.0, 1.0, 1.0]}})
            assert r_u.status_code == 200
            return out

        with monkeypatch.context() as mp:
            mp.setattr(docs_api, "apply_stf_params", _mutate_stf_mid_bake)
            r_bk = client.post(f"/api/documents/{doc_stf.id}/stf/apply")
            assert r_bk.status_code == 409
    finally:
        workspace.delete_doc(doc_stf.id)

    # 4. R7-P1-03: Full-form History UI edit (resubmitting old Denoise params + pins with new profile) succeeds cleanly
    doc_ui = workspace.create_document("ui_edit_ai.fits", rgb.copy())
    try:
        assert client.post(
            "/api/ai/run",
            json={"doc_id": doc_ui.id, "profile": "openastroai_denoise", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        ).status_code == 200
        old_full_params = dict(workspace.get_doc(doc_ui.id).history[1].params)
        ui_submitted = {**old_full_params, "profile": "openastroai_deconv_rgb"}
        r_ui = client.post(f"/api/documents/{doc_ui.id}/history/1/edit", json={"params": ui_submitted})
        assert r_ui.status_code == 200, r_ui.text
        new_p = workspace.get_doc(doc_ui.id).history[1].params
        assert new_p["model_name"] == "AstroDeconvRGB_fp32.onnx" and new_p["guard_margin"] > 0
    finally:
        workspace.delete_doc(doc_ui.id)

    # 5. R7-P1-04 & R7-P1-05: Mutual mask A<->B concurrent save has zero deadlock; cropped mask rejects invert with HTTP 400
    doc_a = workspace.create_document("mut_a.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    doc_b = workspace.create_document("mut_b.fits", np.zeros((64, 64, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": doc_a.id, "mask_doc_id": doc_b.id, "enabled": True}).status_code == 200
        assert client.post("/api/processes/mask/attach", json={"doc_id": doc_b.id, "mask_doc_id": doc_a.id, "enabled": True}).status_code == 200
        errs: list[Exception] = []

        def _save_loop(d):
            try:
                for _ in range(5):
                    assert len(save_project_bytes(d, workspace)) > 0
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_save_loop, args=(doc_a,))
        t2 = threading.Thread(target=_save_loop, args=(doc_b,))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive() and not errs

        # R7-P1-05: Crop mask doc B to 32x32 -> inverting doc A MUST return HTTP 400 (never inverting unprotected!)
        assert client.post("/api/processes/mask/detach", json={"doc_id": doc_b.id}).status_code == 200
        assert client.post(
            "/api/processes/run",
            json={"doc_id": doc_b.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}},
        ).status_code == 200
        r_mis = client.post("/api/processes/run", json={"doc_id": doc_a.id, "op": "invert", "params": {}})
        assert r_mis.status_code == 400
        np.testing.assert_allclose(workspace.get_doc(doc_a.id).data, 0.25, atol=1e-6)
    finally:
        workspace.delete_doc(doc_a.id)
        workspace.delete_doc(doc_b.id)

    # 6. R7-P1-06 & R7-P1-11: Missing mask_1.npy fails load; bad initial_wcs cleans up doc; 20-step truncation survives save/reload
    doc_p = workspace.create_document("proj_int.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    doc_pm = workspace.create_document("proj_mask.fits", np.zeros((32, 32), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": doc_p.id, "mask_doc_id": doc_pm.id, "enabled": True}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": doc_p.id, "op": "invert", "params": {}}).status_code == 200
        raw_ok = save_project_bytes(workspace.get_doc(doc_p.id), workspace)

        # Strip mask_1.npy from archive -> load MUST fail cleanly
        buf_no_mask = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_ok), "r") as zin, zipfile.ZipFile(buf_no_mask, "w") as zout:
            for item in zin.infolist():
                if item.filename != "mask_1.npy":
                    zout.writestr(item, zin.read(item.filename))
        before_docs = set(workspace.documents.keys())
        try:
            load_project_bytes(buf_no_mask.getvalue(), workspace)
            assert False, "Expected ValueError on missing mask_1.npy"
        except ValueError:
            pass
        assert set(workspace.documents.keys()) == before_docs

        # Corrupt initial_wcs -> load fails cleanly with ZERO leaked docs
        buf_bad_wcs = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_ok), "r") as zin, zipfile.ZipFile(buf_bad_wcs, "w") as zout:
            for item in zin.infolist():
                if item.filename == "manifest.json":
                    m = json.loads(zin.read(item.filename).decode("utf-8"))
                    m["initial_wcs"] = 123
                    zout.writestr(item, json.dumps(m))
                else:
                    zout.writestr(item, zin.read(item.filename))
        try:
            load_project_bytes(buf_bad_wcs.getvalue(), workspace)
            assert False, "Expected ValueError on invalid initial_wcs"
        except ValueError:
            pass
        assert set(workspace.documents.keys()) == before_docs
    finally:
        workspace.delete_doc(doc_p.id)
        workspace.delete_doc(doc_pm.id)

    # R7-P1-11: 20 inversions -> save -> reload -> recipe export STILL rejected with HTTP 400
    doc_20 = workspace.create_document("trunc20.fits", np.full((16, 16, 3), 0.25, dtype=np.float32))
    try:
        for _ in range(20):
            assert client.post("/api/processes/run", json={"doc_id": doc_20.id, "op": "invert", "params": {}}).status_code == 200
        raw_20 = save_project_bytes(workspace.get_doc(doc_20.id), workspace)
        rest_20 = load_project_bytes(raw_20, workspace)
        try:
            assert rest_20.history_truncated is True
            assert client.get(f"/api/documents/{rest_20.id}/recipe").status_code == 400
        finally:
            workspace.delete_doc(rest_20.id)
    finally:
        workspace.delete_doc(doc_20.id)

    # 7. R7-P1-08 & R7-P1-14: Windows model path stripped in recipe on macOS; NaN inline raster mask rejected with HTTP 400
    doc_win = workspace.create_document("win_path.fits", np.full((16, 16, 3), 0.25, dtype=np.float32))
    try:
        doc_win.push_history(
            label=r"AI 推理 (C:\Users\alice\models\custom.onnx:denoise)",
            params={"model_name": r"C:\Users\alice\models\custom.onnx", "task": "denoise"},
            new_data=doc_win.data.copy(),
            op="ai_onnx",
        )
        rec_win = client.get(f"/api/documents/{doc_win.id}/recipe").json()
        assert rec_win["steps"][0]["params"]["model_name"] == "custom.onnx"
        assert "Users" not in json.dumps(rec_win)

        nan_mask = np.zeros((16, 16), dtype="<f4")
        nan_mask[3, 3] = np.nan
        nan_spec = {
            "type": "raster_inline",
            "shape": [16, 16],
            "zlib_b64": base64.b64encode(zlib.compress(nan_mask.tobytes())).decode("ascii"),
        }
        r_nan = client.post(
            "/api/processes/recipe/run",
            json={"doc_id": doc_win.id, "steps": [{"op": "invert", "params": {}, "mask_spec": nan_spec}]},
        )
        assert r_nan.status_code == 400
        assert np.all(np.isfinite(workspace.get_doc(doc_win.id).data))
    finally:
        workspace.delete_doc(doc_win.id)

    # 8. Memory redline: AI session cache is bounded to 1 active session and WBPP streaming reclaims idle sessions
    from backend.engine.wbpp_streaming import integrate_frames_streaming

    assert ai_mod._MAX_CACHED_SESSIONS == 1
    assert len(ai_mod._ORT_SESSION_CACHE) <= 1
    _st_frames = [np.full((16, 16, 3), 0.2, dtype=np.float32) for _ in range(3)]
    _st_out, _ = integrate_frames_streaming(_st_frames, method="average", strip_rows=8)
    assert _st_out.shape == (16, 16, 3)
    assert len(ai_mod._ORT_SESSION_CACHE) == 0 and len(ai_mod._COREML_MODEL_CACHE) == 0


def test_openastroai_round8_preset_spcc_wcs_deadlock_recipe_mask_stf_project_and_webgl(tmp_path: Path, monkeypatch) -> None:
    import base64
    import io
    import threading
    import time
    import zipfile
    import zlib

    import backend.api.documents as docs_api
    import backend.api.jobs as jobs_api
    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.tests.test_v8 import _synthetic_wcs_orion_plate

    client = TestClient(app)
    plate, hdr = _synthetic_wcs_orion_plate(distort=(0.65, 1.00, 1.35))

    # 1. R8-P0-01: Sync & async auto-pipeline presets (broadband_nebula, galaxy_detail) replay pixel-identically on WCS plate
    for preset_name in ("broadband_nebula", "galaxy_detail"):
        d_pre = workspace.create_document(f"orion_{preset_name}.fits", plate.copy(), header=dict(hdr))
        try:
            r_pre = client.post("/api/processes/auto-pipeline", json={"doc_id": d_pre.id, "preset": preset_name})
            assert r_pre.status_code == 200, r_pre.text
            px_pre = workspace.get_doc(d_pre.id).data.copy()
            raw_pre = save_project_bytes(workspace.get_doc(d_pre.id), workspace)
            rest_pre = load_project_bytes(raw_pre, workspace)
            try:
                np.testing.assert_allclose(rest_pre.data, px_pre, atol=1e-5)
            finally:
                workspace.delete_doc(rest_pre.id)
        finally:
            workspace.delete_doc(d_pre.id)

    d_ap = workspace.create_document("orion_async_bb.fits", plate.copy(), header=dict(hdr))
    try:
        j_ap = client.post("/api/jobs/submit", json={"kind": "auto_pipeline", "doc_id": d_ap.id, "params": {"preset": "broadband_nebula"}})
        assert j_ap.status_code == 200
        jid_ap = j_ap.json()["id"]
        for _ in range(100):
            st = client.get(f"/api/jobs/{jid_ap}").json()["status"]
            if st in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{jid_ap}").json()["status"] == "completed"
        px_ap = workspace.get_doc(d_ap.id).data.copy()
        rest_ap = load_project_bytes(save_project_bytes(workspace.get_doc(d_ap.id), workspace), workspace)
        try:
            np.testing.assert_allclose(rest_ap.data, px_ap, atol=1e-5)
        finally:
            workspace.delete_doc(rest_ap.id)
    finally:
        workspace.delete_doc(d_ap.id)

    # 2. R8-P0-02: SPCC/SPFC on unsolved plate + later header WCS injection replays pixel-identically & preserves added WCS
    for ep in ("/api/processes/spcc", "/api/processes/spfc"):
        d_un = workspace.create_document("orion_unsolved.fits", plate.copy(), header={})
        try:
            assert client.post(ep, json={"doc_id": d_un.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            px_un = workspace.get_doc(d_un.id).data.copy()
            set_wcs = {k: str(v) for k, v in hdr.items() if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")}
            assert client.post(f"/api/documents/{d_un.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            raw_un = save_project_bytes(workspace.get_doc(d_un.id), workspace)
            rest_un = load_project_bytes(raw_un, workspace)
            try:
                np.testing.assert_allclose(rest_un.data, px_un, atol=1e-5)
                assert "CRVAL1" in rest_un.header
            finally:
                workspace.delete_doc(rest_un.id)
        finally:
            workspace.delete_doc(d_un.id)

    # 3. R8-P1-01: Concurrent invert + save_project_bytes when A.id > B.id has ZERO deadlock
    d1 = workspace.create_document("dl_1.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    d2 = workspace.create_document("dl_2.fits", np.zeros((32, 32, 3), dtype=np.float32))
    doc_hi, doc_lo = (d1, d2) if d1.id > d2.id else (d2, d1)
    try:
        assert doc_hi.id > doc_lo.id
        assert client.post("/api/processes/mask/attach", json={"doc_id": doc_hi.id, "mask_doc_id": doc_lo.id, "enabled": True}).status_code == 200
        dl_errs: list[Exception] = []

        def _inv_loop():
            try:
                for _ in range(10):
                    r = client.post("/api/processes/run", json={"doc_id": doc_hi.id, "op": "invert", "params": {}})
                    assert r.status_code in (200, 409)
            except Exception as exc:
                dl_errs.append(exc)

        def _save_loop():
            try:
                for _ in range(10):
                    assert len(save_project_bytes(doc_hi, workspace)) > 0
            except Exception as exc:
                dl_errs.append(exc)

        ta = threading.Thread(target=_inv_loop)
        tb = threading.Thread(target=_save_loop)
        ta.start()
        tb.start()
        ta.join(timeout=8.0)
        tb.join(timeout=8.0)
        assert not ta.is_alive() and not tb.is_alive() and not dl_errs
    finally:
        workspace.delete_doc(d1.id)
        workspace.delete_doc(d2.id)

    # 4. R8-P1-02: Mutating attached zero mask to all-ones during async process job aborts commit & leaves protected pixels 0.25
    d_tgt = workspace.create_document("race_tgt.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    d_msk = workspace.create_document("race_msk.fits", np.zeros((32, 32, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_tgt.id, "mask_doc_id": d_msk.id, "enabled": True}).status_code == 200
        real_run_reg = jobs_api.run_registered_process

        def _mutate_mask_mid_job(op, data, params):
            res = real_run_reg(op, data, params)
            assert client.post("/api/processes/run", json={"doc_id": d_msk.id, "op": "invert", "params": {}}).status_code == 200
            return res

        with monkeypatch.context() as mp:
            mp.setattr(jobs_api, "run_registered_process", _mutate_mask_mid_job)
            jr = client.post("/api/jobs/submit", json={"kind": "process", "doc_id": d_tgt.id, "op": "invert", "params": {}})
            assert jr.status_code == 200
            jid = jr.json()["id"]
            for _ in range(60):
                st = client.get(f"/api/jobs/{jid}").json()["status"]
                if st in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.03)
            assert client.get(f"/api/jobs/{jid}").json()["status"] == "failed"
        np.testing.assert_allclose(workspace.get_doc(d_tgt.id).data, 0.25, atol=1e-6)
    finally:
        workspace.delete_doc(d_tgt.id)
        workspace.delete_doc(d_msk.id)

    # 5. R8-P1-03: Recipe [crop 50%, invert] under 64x64 zero mask returns 400; cropped inline-raster doc returns 400 on mutate & 200 on preview
    d_rec = workspace.create_document("rec_crop_mask.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    d_rec_m = workspace.create_document("rec_zero_mask.fits", np.zeros((64, 64, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_rec.id, "mask_doc_id": d_rec_m.id, "enabled": True}).status_code == 200
        r_rc = client.post(
            "/api/processes/recipe/run",
            json={
                "doc_id": d_rec.id,
                "steps": [
                    {"op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}},
                    {"op": "invert", "params": {}},
                ],
            },
        )
        assert r_rc.status_code == 400
        assert workspace.get_doc(d_rec.id).data.shape == (64, 64, 3)
        np.testing.assert_allclose(workspace.get_doc(d_rec.id).data, 0.25, atol=1e-6)
    finally:
        workspace.delete_doc(d_rec.id)
        workspace.delete_doc(d_rec_m.id)

    d_inl = workspace.create_document("inline_crop.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    try:
        z_mask = np.zeros((64, 64), dtype="<f4")
        inl_spec = {
            "type": "raster_inline",
            "shape": [64, 64],
            "zlib_b64": base64.b64encode(zlib.compress(z_mask.tobytes())).decode("ascii"),
        }
        assert client.post("/api/processes/mask/local", json={"doc_id": d_inl.id, "spec": inl_spec, "enabled": True, "show_overlay": True}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_inl.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_inl.id, "op": "invert", "params": {}}).status_code == 400
        assert client.get(f"/api/documents/{d_inl.id}/preview?show_mask=1").status_code == 200
        assert client.get(f"/api/documents/{d_inl.id}/webgl-base?include_mask=1").status_code == 200
        assert client.get(f"/api/documents/{d_inl.id}/tile/0/0/0?include_mask=1").status_code == 200
    finally:
        workspace.delete_doc(d_inl.id)

    # 6. R8-P1-04: Cropped attached mask survives save/reload (still blocks invert with 400); +Inf active_mask.npy & missing snap_1.npy rejected
    d_p8 = workspace.create_document("p8_tgt.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    d_p8m = workspace.create_document("p8_msk.fits", np.zeros((64, 64, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_p8.id, "mask_doc_id": d_p8m.id, "enabled": True}).status_code == 200
        d_p8.create_snapshot("Snap1")
        raw_valid = save_project_bytes(d_p8, workspace)

        # (a) Crop mask independently -> save -> reload -> mask still attached & blocks invert with 400
        assert client.post("/api/processes/run", json={"doc_id": d_p8m.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
        raw_cropped_m = save_project_bytes(d_p8, workspace)
        rest_cm = load_project_bytes(raw_cropped_m, workspace)
        try:
            assert rest_cm.mask_doc_id is not None
            assert client.post("/api/processes/run", json={"doc_id": rest_cm.id, "op": "invert", "params": {}}).status_code == 400
        finally:
            if rest_cm.mask_doc_id and rest_cm.mask_doc_id in workspace.documents:
                workspace.delete_doc(rest_cm.mask_doc_id)
            workspace.delete_doc(rest_cm.id)

        # (b) +Inf active_mask.npy rejected with HTTP 400
        buf_inf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_valid), "r") as zin, zipfile.ZipFile(buf_inf, "w") as zout:
            for item in zin.infolist():
                if item.filename == "active_mask.npy":
                    inf_arr = np.full((64, 64), np.inf, dtype=np.float32)
                    nb = io.BytesIO()
                    np.save(nb, inf_arr, allow_pickle=False)
                    zout.writestr(item, nb.getvalue())
                else:
                    zout.writestr(item, zin.read(item.filename))
        r_inf = client.post("/api/documents/project/load", files={"file": ("inf_mask.astrolab", buf_inf.getvalue(), "application/zip")})
        assert r_inf.status_code == 400

        # (c) Missing declared snap_1.npy rejected with HTTP 400
        buf_nosnap = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_valid), "r") as zin, zipfile.ZipFile(buf_nosnap, "w") as zout:
            for item in zin.infolist():
                if item.filename != "snap_1.npy":
                    zout.writestr(item, zin.read(item.filename))
        r_nosnap = client.post("/api/documents/project/load", files={"file": ("no_snap.astrolab", buf_nosnap.getvalue(), "application/zip")})
        assert r_nosnap.status_code == 400
    finally:
        workspace.delete_doc(d_p8.id)
        workspace.delete_doc(d_p8m.id)

    # 7. R8-P1-05: Automatic STF refresh increments stf_revision & undo refreshes STF atomically under doc.lock
    d_stf8 = workspace.create_document("stf8.fits", np.full((32, 32, 3), 0.15, dtype=np.float32), stf_enabled=True)
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_stf8.id, "op": "invert", "params": {}}).status_code == 200
        rev_before_auto = d_stf8.stf_revision
        d_stf8.refresh_auto_stf()
        assert d_stf8.stf_revision == rev_before_auto + 1

        real_apply = docs_api.apply_stf_params

        def _auto_refresh_mid_bake(data, params):
            out = real_apply(data, params)
            d_stf8.refresh_auto_stf()
            return out

        with monkeypatch.context() as mp:
            mp.setattr(docs_api, "apply_stf_params", _auto_refresh_mid_bake)
            r_bk8 = client.post(f"/api/documents/{d_stf8.id}/stf/apply")
            assert r_bk8.status_code == 409

        # Undo updates data & stf_params together atomically under doc.lock
        assert client.post(f"/api/documents/{d_stf8.id}/undo").status_code == 200
        assert abs(float(np.mean(d_stf8.data)) - 0.15) < 1e-5
    finally:
        workspace.delete_doc(d_stf8.id)

    # 8. R8-P1-08: WebGL overview cache invalidates when attached mask document changes (alpha 0 -> 1)
    d_gl = workspace.create_document("gl_tgt.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    d_glm = workspace.create_document("gl_msk.fits", np.zeros((32, 32, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_gl.id, "mask_doc_id": d_glm.id, "enabled": True}).status_code == 200
        r_gl0 = client.get(f"/api/documents/{d_gl.id}/webgl-base?include_mask=1")
        assert r_gl0.status_code == 200
        a0 = np.frombuffer(r_gl0.content, dtype=np.float16).reshape(32, 32, 4)[..., 3].astype(np.float32)
        assert float(a0.mean()) < 0.01

        # Invert mask document B -> overview alpha MUST immediately update to 1.0
        assert client.post("/api/processes/run", json={"doc_id": d_glm.id, "op": "invert", "params": {}}).status_code == 200
        r_gl1 = client.get(f"/api/documents/{d_gl.id}/webgl-base?include_mask=1")
        assert r_gl1.status_code == 200
        a1 = np.frombuffer(r_gl1.content, dtype=np.float16).reshape(32, 32, 4)[..., 3].astype(np.float32)
        assert float(a1.mean()) > 0.99
        assert r_gl1.headers["X-Mask-Revision"] != r_gl0.headers["X-Mask-Revision"]
        assert d_gl.summary()["mask_doc_revision"] == d_glm.revision
    finally:
        workspace.delete_doc(d_gl.id)
        workspace.delete_doc(d_glm.id)


def test_openastroai_round9_undo_wcs_mask_delete_empty_spec_disabled_inline_batch_stf_and_cache(tmp_path: Path, monkeypatch) -> None:
    import base64
    import io
    import time
    import zipfile
    import zlib

    import backend.api.jobs as jobs_api
    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.tests.test_v8 import _synthetic_wcs_orion_plate

    client = TestClient(app)
    plate, hdr = _synthetic_wcs_orion_plate(distort=(0.65, 1.00, 1.35))
    set_wcs = {
        k: str(v)
        for k, v in hdr.items()
        if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")
    }

    # 1. R8-P0-02 (Round 9): SPCC/SPFC on unsolved plate -> undo -> /header inject WCS -> redo -> save & reload == 0 diff
    for ep in ("/api/processes/spcc", "/api/processes/spfc"):
        d_u = workspace.create_document("r9_undo_wcs.fits", plate.copy(), header={})
        try:
            assert client.post(ep, json={"doc_id": d_u.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            px_orig = workspace.get_doc(d_u.id).data.copy()
            assert client.post(f"/api/documents/{d_u.id}/undo").status_code == 200
            assert client.post(f"/api/documents/{d_u.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            assert client.post(f"/api/documents/{d_u.id}/redo").status_code == 200
            rest_u = load_project_bytes(save_project_bytes(workspace.get_doc(d_u.id), workspace), workspace)
            try:
                np.testing.assert_allclose(rest_u.data, px_orig, atol=1e-5)
            finally:
                workspace.delete_doc(rest_u.id)
        finally:
            workspace.delete_doc(d_u.id)

    # 2. R8-P1-02 (Round 9): Deleting attached zero mask mid-operation aborts commit & leaves protected pixels 0.25
    d_del_t = workspace.create_document("r9_del_tgt.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    d_del_m = workspace.create_document("r9_del_msk.fits", np.zeros((32, 32, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_del_t.id, "mask_doc_id": d_del_m.id, "enabled": True}).status_code == 200
        real_run_reg = jobs_api.run_registered_process

        def _delete_mask_mid_job(op, data, params):
            res = real_run_reg(op, data, params)
            workspace.delete_doc(d_del_m.id)
            return res

        with monkeypatch.context() as mp:
            mp.setattr(jobs_api, "run_registered_process", _delete_mask_mid_job)
            jr = client.post("/api/jobs/submit", json={"kind": "process", "doc_id": d_del_t.id, "op": "invert", "params": {}})
            assert jr.status_code == 200
            jid = jr.json()["id"]
            for _ in range(60):
                st = client.get(f"/api/jobs/{jid}").json()["status"]
                if st in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.03)
            assert client.get(f"/api/jobs/{jid}").json()["status"] == "failed"
        np.testing.assert_allclose(workspace.get_doc(d_del_t.id).data, 0.25, atol=1e-6)
    finally:
        if d_del_m.id in workspace.documents:
            workspace.delete_doc(d_del_m.id)
        workspace.delete_doc(d_del_t.id)

    # 3. R8-P1-03 (Round 9): Empty mask_spec={} on recipe invert cannot bypass active zero mask after crop
    d_em = workspace.create_document("r9_empty_ms.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    d_emm = workspace.create_document("r9_empty_ms_m.fits", np.zeros((64, 64, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_em.id, "mask_doc_id": d_emm.id, "enabled": True}).status_code == 200
        r_em = client.post(
            "/api/processes/recipe/run",
            json={
                "doc_id": d_em.id,
                "steps": [
                    {"op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}},
                    {"op": "invert", "params": {}, "mask_spec": {}},
                ],
            },
        )
        assert r_em.status_code == 400
        np.testing.assert_allclose(workspace.get_doc(d_em.id).data, 0.25, atol=1e-6)
    finally:
        workspace.delete_doc(d_em.id)
        workspace.delete_doc(d_emm.id)

    # 4. R8-P1-04 (Round 9): Disabled history step carrying +Inf inline raster mask rejected on project load (HTTP 400)
    d_dis = workspace.create_document("r9_dis_inf.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_dis.id, "op": "invert", "params": {}}).status_code == 200
        raw_dis = save_project_bytes(d_dis, workspace)
        inf_m = np.full((32, 32), np.inf, dtype="<f4")
        inf_spec = {
            "type": "raster_inline",
            "shape": [32, 32],
            "zlib_b64": base64.b64encode(zlib.compress(inf_m.tobytes())).decode("ascii"),
        }
        buf_dis = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_dis), "r") as zin, zipfile.ZipFile(buf_dis, "w") as zout:
            for item in zin.infolist():
                if item.filename == "manifest.json":
                    m = json.loads(zin.read(item.filename).decode("utf-8"))
                    m["steps"][0]["enabled"] = False
                    m["steps"][0]["mask_spec"] = inf_spec
                    zout.writestr(item, json.dumps(m))
                else:
                    zout.writestr(item, zin.read(item.filename))
        r_dis = client.post("/api/documents/project/load", files={"file": ("disabled_inf.astrolab", buf_dis.getvalue(), "application/zip")})
        assert r_dis.status_code == 400
    finally:
        workspace.delete_doc(d_dis.id)

    # 5. R8-P1-05 (Round 9): Failed async masked histogram job does NOT disable doc.stf_enabled; batch-export snapshots atomically
    d_hist = workspace.create_document("r9_hist_stf.fits", np.full((64, 64, 3), 0.25, dtype=np.float32), stf_enabled=True)
    d_hm = workspace.create_document("r9_hist_msk.fits", np.zeros((64, 64, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_hist.id, "mask_doc_id": d_hm.id, "enabled": True}).status_code == 200
        # Crop mask so commit fails with MaskMismatchError
        assert client.post("/api/processes/run", json={"doc_id": d_hm.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
        stf_rev_before = d_hist.stf_revision
        jh = client.post("/api/jobs/submit", json={"kind": "process", "doc_id": d_hist.id, "op": "histogram", "params": {"shadows": 0.0, "midtones": 0.3, "highlights": 1.0}})
        assert jh.status_code == 200
        jid_h = jh.json()["id"]
        for _ in range(60):
            st = client.get(f"/api/jobs/{jid_h}").json()["status"]
            if st in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.03)
        assert client.get(f"/api/jobs/{jid_h}").json()["status"] == "failed"
        assert d_hist.stf_enabled is True
        assert d_hist.stf_revision == stf_rev_before

        # Snapshot batch-export succeeds cleanly under doc.lock
        d_hist.create_snapshot("S_batch")
        rb = client.post(f"/api/documents/{d_hist.id}/snapshots/batch-export", json={"fmt": "png", "apply_stf": True, "include_current": True})
        assert rb.status_code == 200
    finally:
        workspace.delete_doc(d_hist.id)
        workspace.delete_doc(d_hm.id)

    # 6. R8-P1-08 (Round 9): Reloaded project with attached mask has mask_revision >= 1 and distinct cache keys on mask_inverted toggle
    d_rl = workspace.create_document("r9_rl_t.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
    d_rlm = workspace.create_document("r9_rl_m.fits", np.zeros((32, 32, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_rl.id, "mask_doc_id": d_rlm.id, "enabled": True}).status_code == 200
        rest_rl = load_project_bytes(save_project_bytes(d_rl, workspace), workspace)
        try:
            mr0 = rest_rl.mask_revision
            r0 = client.get(f"/api/documents/{rest_rl.id}/webgl-base?include_mask=1")
            assert r0.status_code == 200
            a0 = np.frombuffer(r0.content, dtype=np.float16).reshape(32, 32, 4)[..., 3].astype(np.float32)
            assert float(a0.mean()) < 0.01
            assert client.post("/api/processes/mask/attach", json={"doc_id": rest_rl.id, "mask_doc_id": rest_rl.mask_doc_id, "enabled": True, "inverted": True}).status_code == 200
            assert rest_rl.mask_revision > mr0
            r1 = client.get(f"/api/documents/{rest_rl.id}/webgl-base?include_mask=1")
            a1 = np.frombuffer(r1.content, dtype=np.float16).reshape(32, 32, 4)[..., 3].astype(np.float32)
            assert float(a1.mean()) > 0.99
        finally:
            if rest_rl.mask_doc_id and rest_rl.mask_doc_id in workspace.documents:
                workspace.delete_doc(rest_rl.mask_doc_id)
            workspace.delete_doc(rest_rl.id)
    finally:
        workspace.delete_doc(d_rl.id)
        workspace.delete_doc(d_rlm.id)


def test_openastroai_round10_crop_edit_spcc_wcs_preserve_autocrop_and_geometric_recipe_mask() -> None:
    from backend.engine.pipeline import execute_recipe
    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.tests.test_v8 import _synthetic_wcs_orion_plate

    client = TestClient(app)
    plate, hdr = _synthetic_wcs_orion_plate(distort=(0.65, 1.00, 1.35))
    set_wcs = {
        k: str(v)
        for k, v in hdr.items()
        if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")
    }

    # 1. R10-P0: Crop (0.05..0.9) -> SPCC/SPFC -> edit crop to (0.15..0.7) -> save & reload == 0 pixel diff
    for ep in ("/api/processes/spcc", "/api/processes/spfc"):
        d_ce = workspace.create_document("r10_crop_edit.fits", plate.copy(), header=dict(hdr))
        try:
            assert client.post(
                "/api/processes/run",
                json={"doc_id": d_ce.id, "op": "geometry", "params": {"crop_x": 0.05, "crop_y": 0.05, "crop_w": 0.9, "crop_h": 0.9}},
            ).status_code == 200
            assert client.post(ep, json={"doc_id": d_ce.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            assert client.post(
                f"/api/documents/{d_ce.id}/history/1/edit",
                json={"params": {"crop_x": 0.15, "crop_y": 0.15, "crop_w": 0.7, "crop_h": 0.7}},
            ).status_code == 200
            px_edited = workspace.get_doc(d_ce.id).data.copy()
            rest_ce = load_project_bytes(save_project_bytes(workspace.get_doc(d_ce.id), workspace), workspace)
            try:
                np.testing.assert_allclose(rest_ce.data, px_edited, atol=1e-5)
            finally:
                workspace.delete_doc(rest_ce.id)
        finally:
            workspace.delete_doc(d_ce.id)

    # 2. R10-P1 #1: Unsolved SPCC/SPFC -> undo -> /header inject WCS -> redo preserves BOTH pixels (0 diff) AND has_wcs == True
    for ep in ("/api/processes/spcc", "/api/processes/spfc"):
        d_hw = workspace.create_document("r10_has_wcs.fits", plate.copy(), header={})
        try:
            assert client.post(ep, json={"doc_id": d_hw.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            px_orig = workspace.get_doc(d_hw.id).data.copy()
            assert client.post(f"/api/documents/{d_hw.id}/undo").status_code == 200
            assert client.post(f"/api/documents/{d_hw.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            r_redo = client.post(f"/api/documents/{d_hw.id}/redo")
            assert r_redo.status_code == 200
            assert r_redo.json()["document"]["has_wcs"] is True
            rest_hw = load_project_bytes(save_project_bytes(workspace.get_doc(d_hw.id), workspace), workspace)
            try:
                assert rest_hw.summary()["has_wcs"] is True
                np.testing.assert_allclose(rest_hw.data, px_orig, atol=1e-5)
            finally:
                workspace.delete_doc(rest_hw.id)
        finally:
            workspace.delete_doc(d_hw.id)

    # 3. R10-P1 #2: Exported auto_crop recipe (with 32x32 inline mask) applied to bordered 64x64 saves & reloads cleanly (HTTP 200)
    d_ac_src = workspace.create_document("r10_ac_src.fits", np.full((32, 32, 3), 0.3, dtype=np.float32))
    d_ac_m = workspace.create_document("r10_ac_m.fits", np.zeros((32, 32, 3), dtype=np.float32))
    border64 = np.zeros((64, 64, 3), dtype=np.float32)
    border64[8:-8, 8:-8, :] = 0.4
    d_ac_tgt = workspace.create_document("r10_ac_tgt.fits", border64.copy())
    d_ac_batch = workspace.create_document("r10_ac_batch.fits", border64.copy())
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_ac_src.id, "mask_doc_id": d_ac_m.id, "enabled": True}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_ac_src.id, "op": "auto_crop", "params": {"margin_px": 0}}).status_code == 200
        rec = client.get(f"/api/documents/{d_ac_src.id}/recipe").json()
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_ac_tgt.id, "steps": rec["steps"]}).status_code == 200
        assert client.post("/api/batch/apply", json={"doc_ids": [d_ac_batch.id], "steps": rec["steps"]}).status_code == 200
        for d_chk in (d_ac_tgt, d_ac_batch):
            raw_chk = save_project_bytes(workspace.get_doc(d_chk.id), workspace)
            r_load = client.post("/api/documents/project/load", files={"file": ("ac.astrolab", raw_chk, "application/zip")})
            assert r_load.status_code == 200, r_load.text
            workspace.delete_doc(r_load.json()["document"]["id"])
        # Non-dict mask_spec rejected in batch & execute_recipe
        assert client.post("/api/batch/apply", json={"doc_ids": [d_ac_tgt.id], "steps": [{"op": "invert", "params": {}, "mask_spec": []}]}).status_code == 400
        try:
            execute_recipe(border64.copy(), [{"op": "invert", "params": {}, "mask_spec": "bad"}])
            assert False, "Expected ValueError for non-dict mask_spec"
        except ValueError:
            pass
    finally:
        for d_cl in (d_ac_src, d_ac_m, d_ac_tgt, d_ac_batch):
            if d_cl.id in workspace.documents:
                workspace.delete_doc(d_cl.id)

    # 4. R10-P1 #3: Crop 64->32 + radial/linear_gradient mask + recipe invert -> edit or disable crop succeeds (HTTP 200)
    for gspec in (
        {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.35, "ry": 0.35, "feather": 0.15},
        {"type": "linear_gradient", "x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9, "feather": 1.0},
    ):
        d_geo = workspace.create_document("r10_geo_mask.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_geo.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
            assert client.post("/api/processes/mask/local", json={"doc_id": d_geo.id, "spec": gspec, "enabled": True}).status_code == 200
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_geo.id, "steps": [{"op": "invert", "params": {}}]}).status_code == 200
            assert client.post(f"/api/documents/{d_geo.id}/history/1/edit", json={"params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.75, "crop_h": 0.75}}).status_code == 200
            assert client.post(f"/api/documents/{d_geo.id}/history/1/toggle").status_code == 200
        finally:
            workspace.delete_doc(d_geo.id)


def test_openastroai_round11_legacy_spcc_scale_only_recipe_mask_intersect_and_implicit_gradient(monkeypatch, tmp_path: Path) -> None:
    import io
    import zipfile

    from backend.engine.project import load_project_bytes, save_project_bytes
    from backend.tests.test_v8 import _synthetic_wcs_orion_plate

    client = TestClient(app)
    plate, hdr = _synthetic_wcs_orion_plate(distort=(0.65, 1.00, 1.35))
    set_wcs = {
        k: str(v)
        for k, v in hdr.items()
        if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")
    }

    # 1. R11-P0-01: Legacy archive lacking calibration_wcs (saved with WCS injected after blind SPCC/SPFC) replays blind with 0 diff
    for ep in ("/api/processes/spcc", "/api/processes/spfc"):
        d_leg = workspace.create_document("r11_legacy.fits", plate.copy(), header={})
        try:
            assert client.post(ep, json={"doc_id": d_leg.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            px_blind = workspace.get_doc(d_leg.id).data.copy()
            assert client.post(f"/api/documents/{d_leg.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            raw_now = save_project_bytes(workspace.get_doc(d_leg.id), workspace)
            # Strip calibration_wcs from manifest to simulate a baseline 41c41e1 archive
            buf_leg = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(raw_now), "r") as zin, zipfile.ZipFile(buf_leg, "w") as zout:
                for item in zin.infolist():
                    if item.filename == "manifest.json":
                        m = json.loads(zin.read(item.filename).decode("utf-8"))
                        for st in m.get("steps", []):
                            st.pop("calibration_wcs", None)
                        zout.writestr(item, json.dumps(m))
                    else:
                        zout.writestr(item, zin.read(item.filename))
            rest_leg = load_project_bytes(buf_leg.getvalue(), workspace)
            try:
                np.testing.assert_allclose(rest_leg.data, px_blind, atol=1e-5)
            finally:
                workspace.delete_doc(rest_leg.id)
        finally:
            workspace.delete_doc(d_leg.id)

    # 2. R11-P1-01: Scale-only PIXSCALE / EQUINOX headers stay blind when celestial WCS is injected and SPCC/SPFC is toggled off/on
    for init_hdr in ({"PIXSCALE": "60.000"}, {"EQUINOX": "2000.0"}):
        d_sc = workspace.create_document("r11_scale_only.fits", plate.copy(), header=dict(init_hdr))
        try:
            assert client.post("/api/processes/spcc", json={"doc_id": d_sc.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            px_blind = workspace.get_doc(d_sc.id).data.copy()
            assert client.post(f"/api/documents/{d_sc.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            assert client.post(f"/api/documents/{d_sc.id}/history/1/toggle").status_code == 200
            assert client.post(f"/api/documents/{d_sc.id}/history/1/toggle").status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_sc.id).data, px_blind, atol=1e-5)
        finally:
            workspace.delete_doc(d_sc.id)

    # 3. R11-P1-02: Radial-masked invert recipe applied to doc with active zero mask changes ZERO protected pixels
    d_zero = workspace.create_document("r11_zero_tgt.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    d_zm = workspace.create_document("r11_zero_msk.fits", np.zeros((64, 64, 3), dtype=np.float32))
    try:
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_zero.id, "mask_doc_id": d_zm.id, "enabled": True}).status_code == 200
        r_rad = client.post(
            "/api/processes/recipe/run",
            json={
                "doc_id": d_zero.id,
                "steps": [{
                    "op": "invert",
                    "params": {},
                    "mask_spec": {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.35, "ry": 0.35, "feather": 0.1},
                }],
            },
        )
        assert r_rad.status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_zero.id).data, 0.25, atol=1e-6)
    finally:
        workspace.delete_doc(d_zero.id)
        workspace.delete_doc(d_zm.id)

    # 4. R11-P1-03: Implicit linear_gradient spec (no 'type'/'mode') is NOT frozen in recipe; crop edit & toggle succeed (HTTP 200)
    d_imp = workspace.create_document("r11_imp_grad.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_imp.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
        assert client.post("/api/processes/mask/local", json={"doc_id": d_imp.id, "spec": {"x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9}, "enabled": True}).status_code == 200
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_imp.id, "steps": [{"op": "invert", "params": {}}]}).status_code == 200
        assert client.post(f"/api/documents/{d_imp.id}/history/1/edit", json={"params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.75, "crop_h": 0.75}}).status_code == 200
        assert client.post(f"/api/documents/{d_imp.id}/history/1/toggle").status_code == 200
    finally:
        workspace.delete_doc(d_imp.id)

    # 5. R12-P0-01: Legacy archive carrying params={"header": hdr} (ignored on 41c41e1) replays blind with 0 diff
    for op_name in ("spcc", "spfc"):
        d_lp = workspace.create_document("r12_leg_hdr.fits", plate.copy(), header={})
        try:
            assert client.post(f"/api/processes/{op_name}", json={"doc_id": d_lp.id, "white_ref": "G2V", "sensor_profile": "generic_osc"}).status_code == 200
            px_blind = workspace.get_doc(d_lp.id).data.copy()
            raw_now = save_project_bytes(workspace.get_doc(d_lp.id), workspace)
            buf_lp = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(raw_now), "r") as zin, zipfile.ZipFile(buf_lp, "w") as zout:
                for item in zin.infolist():
                    if item.filename == "manifest.json":
                        m = json.loads(zin.read(item.filename).decode("utf-8"))
                        for st in m.get("steps", []):
                            st.pop("calibration_wcs", None)
                            st["params"]["header"] = dict(hdr)
                        zout.writestr(item, json.dumps(m))
                    else:
                        zout.writestr(item, zin.read(item.filename))
            rest_lp = load_project_bytes(buf_lp.getvalue(), workspace)
            try:
                np.testing.assert_allclose(rest_lp.data, px_blind, atol=1e-5)
            finally:
                workspace.delete_doc(rest_lp.id)
        finally:
            workspace.delete_doc(d_lp.id)

    # 6. R12-P1-01: Intersecting implicit linear_gradient + radial recipe mask remains parametric (crop edit & disable -> HTTP 200)
    d_ix = workspace.create_document("r12_intersect.fits", np.full((64, 64, 3), 0.25, dtype=np.float32))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_ix.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
        assert client.post("/api/processes/mask/local", json={"doc_id": d_ix.id, "spec": {"x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9}, "enabled": True}).status_code == 200
        assert client.post(
            "/api/processes/recipe/run",
            json={"doc_id": d_ix.id, "steps": [{"op": "invert", "params": {}, "mask_spec": {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.35, "ry": 0.35, "feather": 0.1}}]},
        ).status_code == 200
        assert client.post(f"/api/documents/{d_ix.id}/history/1/edit", json={"params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.75, "crop_h": 0.75}}).status_code == 200
        assert client.post(f"/api/documents/{d_ix.id}/history/1/toggle").status_code == 200
        rest_ix = load_project_bytes(save_project_bytes(workspace.get_doc(d_ix.id), workspace), workspace)
        try:
            np.testing.assert_allclose(rest_ix.data, workspace.get_doc(d_ix.id).data, atol=1e-5)
        finally:
            workspace.delete_doc(rest_ix.id)
    finally:
        workspace.delete_doc(d_ix.id)

    # 7. R12-P1-02: Recipe under sky_ground semantic mask recomputes mask per step matching separate API calls (0 diff)
    bands = np.zeros((128, 128), dtype=np.float32)
    bands[:40, :] = 0.2
    bands[40:75, :] = 0.1
    bands[75:, :] = 0.9
    d_sg_rec = workspace.create_document("r12_sg_rec.fits", bands.copy())
    d_sg_sep = workspace.create_document("r12_sg_sep.fits", bands.copy())
    try:
        for d_sg in (d_sg_rec, d_sg_sep):
            assert client.post("/api/processes/mask/local", json={"doc_id": d_sg.id, "spec": {"type": "sky_ground", "feather_px": 2}, "enabled": True}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_sg_sep.id, "op": "invert", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_sg_sep.id, "op": "arcsinh", "params": {"stretch_factor": 12}}).status_code == 200
        assert client.post(
            "/api/processes/recipe/run",
            json={"doc_id": d_sg_rec.id, "steps": [{"op": "invert", "params": {}}, {"op": "arcsinh", "params": {"stretch_factor": 12}}]},
        ).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_sg_rec.id).data, workspace.get_doc(d_sg_sep.id).data, atol=1e-5)
    finally:
        workspace.delete_doc(d_sg_rec.id)
        workspace.delete_doc(d_sg_sep.id)

    # 8. R13-P0-01: Solved doc + SPCC/SPFC with explicit params={"header": None} pins blind {} & reloads with 0 diff
    for op_n in ("spcc", "spfc"):
        d_nh = workspace.create_document("r13_null_hdr.fits", plate.copy(), header=dict(hdr))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_nh.id, "op": op_n, "params": {"header": None}}).status_code == 200
            px_nh = workspace.get_doc(d_nh.id).data.copy()
            rest_nh = load_project_bytes(save_project_bytes(workspace.get_doc(d_nh.id), workspace), workspace)
            try:
                np.testing.assert_allclose(rest_nh.data, px_nh, atol=1e-5)
            finally:
                workspace.delete_doc(rest_nh.id)
        finally:
            workspace.delete_doc(d_nh.id)

    # 9. R13-P0-02: Unsolved doc + explicit valid params={"header": hdr} preserves explicit WCS across toggle off/on & reload
    for op_n in ("spcc", "spfc"):
        d_eh = workspace.create_document("r13_exp_hdr.fits", plate.copy(), header={})
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_eh.id, "op": op_n, "params": {"header": dict(hdr)}}).status_code == 200
            px_eh = workspace.get_doc(d_eh.id).data.copy()
            assert client.post(f"/api/documents/{d_eh.id}/history/1/toggle").status_code == 200
            assert client.post(f"/api/documents/{d_eh.id}/history/1/toggle").status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_eh.id).data, px_eh, atol=1e-5)
            rest_eh = load_project_bytes(save_project_bytes(workspace.get_doc(d_eh.id), workspace), workspace)
            try:
                np.testing.assert_allclose(rest_eh.data, px_eh, atol=1e-5)
            finally:
                workspace.delete_doc(rest_eh.id)
        finally:
            workspace.delete_doc(d_eh.id)

    # 10. R13-P1-01: Legacy archives containing arcsinh/scnr/color_calibration with ignored params["header"] load cleanly (HTTP 200)
    for op_n in ("arcsinh", "scnr", "color_calibration"):
        d_ig = workspace.create_document("r13_ign_hdr.fits", np.full((32, 32, 3), 0.25, dtype=np.float32))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_ig.id, "op": op_n, "params": {"header": dict(hdr)}}).status_code == 200
            raw_ig = save_project_bytes(workspace.get_doc(d_ig.id), workspace)
            r_ig = client.post("/api/documents/project/load", files={"file": ("ign.astrolab", raw_ig, "application/zip")})
            assert r_ig.status_code == 200, r_ig.text
            workspace.delete_doc(r_ig.json()["document"]["id"])
        finally:
            workspace.delete_doc(d_ig.id)

    # 11. R13-P1-02: Nested sky_ground inside intersect mask recomputes per step in recipe matching separate API calls
    d_isg_rec = workspace.create_document("r13_isg_rec.fits", bands.copy())
    d_isg_sep = workspace.create_document("r13_isg_sep.fits", bands.copy())
    nested_spec = {
        "type": "intersect",
        "masks": [
            {"type": "sky_ground", "feather_px": 2},
            {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.65, "ry": 0.65, "feather": 0.1},
        ],
    }
    try:
        for d_s in (d_isg_rec, d_isg_sep):
            assert client.post("/api/processes/mask/local", json={"doc_id": d_s.id, "spec": nested_spec, "enabled": True}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_isg_sep.id, "op": "invert", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_isg_sep.id, "op": "arcsinh", "params": {"stretch_factor": 12}}).status_code == 200
        assert client.post(
            "/api/processes/recipe/run",
            json={"doc_id": d_isg_rec.id, "steps": [{"op": "invert", "params": {}}, {"op": "arcsinh", "params": {"stretch_factor": 12}}]},
        ).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_isg_rec.id).data, workspace.get_doc(d_isg_sep.id).data, atol=1e-5)
    finally:
        workspace.delete_doc(d_isg_rec.id)
        workspace.delete_doc(d_isg_sep.id)

    # 12. R14-P0-01: Unsolved full-frame -> crop 20px -> assign solved WCS -> SPCC/SPFC -> disable crop replays blind (not stale cropped WCS)
    for op_name in ("spcc", "spfc"):
        d_c = workspace.create_document(f"r14_p0_{op_name}.fits", plate.copy(), header={})
        d_b = workspace.create_document(f"r14_p0_{op_name}_blind.fits", plate.copy(), header={})
        try:
            assert client.post(
                "/api/processes/run",
                json={"doc_id": d_c.id, "op": "geometry", "params": {"crop_x": 20.0 / 320.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}},
            ).status_code == 200
            crop_hdr = dict(hdr)
            crop_hdr["CRPIX1"] = float(hdr["CRPIX1"]) - 20.0
            workspace.get_doc(d_c.id).header.update(crop_hdr)
            assert client.post("/api/processes/run", json={"doc_id": d_c.id, "op": op_name, "params": {}}).status_code == 200
            # Disable crop -> back to unsolved 320x240 frame, must replay blind matching full-frame blind baseline!
            assert client.post(f"/api/documents/{d_c.id}/history/1/toggle").status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_b.id, "op": op_name, "params": {}}).status_code == 200
            assert workspace.get_doc(d_c.id).summary()["has_wcs"] is False
            np.testing.assert_allclose(workspace.get_doc(d_c.id).data, workspace.get_doc(d_b.id).data, atol=1e-5)
            raw_c = save_project_bytes(workspace.get_doc(d_c.id), workspace)
            r_ld = client.post("/api/documents/project/load", files={"file": ("r14_p0.astrolab", raw_c, "application/zip")})
            assert r_ld.status_code == 200, r_ld.text
            ld_id = r_ld.json()["document"]["id"]
            try:
                np.testing.assert_allclose(workspace.get_doc(ld_id).data, workspace.get_doc(d_b.id).data, atol=1e-5)
            finally:
                workspace.delete_doc(ld_id)
        finally:
            workspace.delete_doc(d_c.id)
            workspace.delete_doc(d_b.id)

    # 13. R14-P1-01: Exported recipe from blind-pinned SPCC/SPFC preserves blind calibration across recipe/batch/CLI replay on solved doc
    from backend.engine.pipeline import execute_recipe

    for op_name in ("spcc", "spfc"):
        d_s = workspace.create_document(f"r14_rec_{op_name}.fits", plate.copy(), header=dict(hdr))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_s.id, "op": op_name, "params": {"header": None}}).status_code == 200
            expected_blind = workspace.get_doc(d_s.id).data.copy()
            # Simulate legacy archive lacking calibration_wcs and params["header"]
            doc_obj = workspace.get_doc(d_s.id)
            doc_obj.history[-1].params.pop("header", None)
            doc_obj.history[-1].calibration_wcs = {}
            rec_r = client.get(f"/api/documents/{d_s.id}/recipe")
            assert rec_r.status_code == 200, rec_r.text
            steps = rec_r.json()["steps"]
            assert steps[0]["params"].get("header", "__MISSING__") is None
            # Replay via /api/processes/recipe/run on solved doc
            assert client.post(f"/api/documents/{d_s.id}/history/0").status_code == 200
            rr = client.post("/api/processes/recipe/run", json={"doc_id": d_s.id, "steps": steps})
            assert rr.status_code == 200, rr.text
            np.testing.assert_allclose(workspace.get_doc(d_s.id).data, expected_blind, atol=1e-5)
            # Replay via /api/batch/apply on solved doc
            assert client.post(f"/api/documents/{d_s.id}/history/0").status_code == 200
            rb = client.post("/api/batch/apply", json={"doc_ids": [d_s.id], "steps": steps})
            assert rb.status_code == 200, rb.text
            np.testing.assert_allclose(workspace.get_doc(d_s.id).data, expected_blind, atol=1e-5)
            # Replay via CLI execute_recipe with solved header
            cli_out, _ = execute_recipe(plate.copy(), steps, header=dict(hdr))
            np.testing.assert_allclose(cli_out, expected_blind, atol=1e-5)
        finally:
            workspace.delete_doc(d_s.id)

    # 14. R14-P1-02: Legacy archive with stale semantic mask_snapshot (64x64) + valid sky_ground mask_spec on 96x96 crop loads cleanly
    d_sem = workspace.create_document("r14_sem_legacy.fits", bands.copy())
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_sem.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.5, "crop_h": 0.5}}).status_code == 200
        assert client.post("/api/processes/mask/local", json={"doc_id": d_sem.id, "spec": {"type": "sky_ground", "feather_px": 2}, "enabled": True}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_sem.id, "op": "invert", "params": {}}).status_code == 200
        # Edit crop to 96x96 (now re-rasterizes sky_ground cleanly instead of failing!)
        assert client.post(f"/api/documents/{d_sem.id}/history/1/edit", json={"params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 0.75, "crop_h": 0.75}}).status_code == 200
        expected_96 = workspace.get_doc(d_sem.id).data.copy()
        # Inject stale 64x64 snapshot as produced by 41c41e1 archives and verify load succeeds with 0 diff
        workspace.get_doc(d_sem.id).history[2].mask_snapshot = np.zeros((64, 64), dtype=np.float32)
        raw_sem = save_project_bytes(workspace.get_doc(d_sem.id), workspace)
        r_sem = client.post("/api/documents/project/load", files={"file": ("legacy_sem.astrolab", raw_sem, "application/zip")})
        assert r_sem.status_code == 200, r_sem.text
        sem_ld_id = r_sem.json()["document"]["id"]
        try:
            np.testing.assert_allclose(workspace.get_doc(sem_ld_id).data, expected_96, atol=1e-5)
            assert workspace.get_doc(sem_ld_id).history[2].mask_snapshot.shape == (96, 96)
        finally:
            workspace.delete_doc(sem_ld_id)
    finally:
        workspace.delete_doc(d_sem.id)

    # 15. R14-P1-05: Switching RAW mode after history truncation resets history_truncated=False so recipe export succeeds
    fake_dng = tmp_path / "r14_raw_reset.dng"
    fake_dng.write_bytes(b"FAKE_DNG")
    d_raw = workspace.create_document("r14_raw_reset.dng", np.full((32, 32, 3), 0.2, dtype=np.float32), source_path=str(fake_dng))
    try:
        workspace.get_doc(d_raw.id).history_truncated = True
        assert client.get(f"/api/documents/{d_raw.id}/recipe").status_code == 400
        with monkeypatch.context() as mp:
            mp.setattr(
                "backend.api.documents.load_image_bytes",
                lambda fn, rb, raw_mode=None: (np.full((32, 32, 3), 0.25, dtype=np.float32), {"FORMAT": "RAW", "RAW_MODE": raw_mode}),
            )
            r_sw = client.post(f"/api/documents/{d_raw.id}/raw-mode", json={"raw_mode": "cfa"})
        assert r_sw.status_code == 200, r_sw.text
        assert workspace.get_doc(d_raw.id).history_truncated is False
        assert client.post("/api/processes/run", json={"doc_id": d_raw.id, "op": "invert", "params": {}}).status_code == 200
        r_rec_ok = client.get(f"/api/documents/{d_raw.id}/recipe")
        assert r_rec_ok.status_code == 200, r_rec_ok.text
        assert len(r_rec_ok.json()["steps"]) == 1 and r_rec_ok.json()["steps"][0]["op"] == "invert"
        # Also persists cleanly through project save/reload!
        raw_p = save_project_bytes(workspace.get_doc(d_raw.id), workspace)
        r_pld = client.post("/api/documents/project/load", files={"file": ("r14_raw.astrolab", raw_p, "application/zip")})
        assert r_pld.status_code == 200, r_pld.text
        pld_id = r_pld.json()["document"]["id"]
        try:
            r_rec_ld = client.get(f"/api/documents/{pld_id}/recipe")
            assert r_rec_ld.status_code == 200, r_rec_ld.text
            assert len(r_rec_ld.json()["steps"]) == 1
        finally:
            workspace.delete_doc(pld_id)
    finally:
        workspace.delete_doc(d_raw.id)

    # 16. R14 bonus: Malformed non-dict header (e.g. header=True) on generic SPCC/SPFC returns HTTP 200 blind, never HTTP 500
    for op_name in ("spcc", "spfc"):
        d_bool = workspace.create_document(f"r14_bool_{op_name}.fits", plate.copy(), header=dict(hdr))
        try:
            r_b = client.post("/api/processes/run", json={"doc_id": d_bool.id, "op": op_name, "params": {"header": True}})
            assert r_b.status_code == 200, r_b.text
            assert workspace.get_doc(d_bool.id).history[-1].calibration_wcs == {}
        finally:
            workspace.delete_doc(d_bool.id)

    # 17. R15-P1-06: /api/processes/preview for SPCC/SPFC on solved Orion plate (STF off) matches committed /api/processes/run (0/255 diff)
    from PIL import Image

    for op_name in ("spcc", "spfc"):
        d_pv = workspace.create_document(f"r15_pv_{op_name}.fits", plate.copy(), header=dict(hdr), stf_enabled=False)
        try:
            r_prev = client.post("/api/processes/preview", json={"doc_id": d_pv.id, "op": op_name, "params": {}, "max_dim": 960})
            assert r_prev.status_code == 200, r_prev.text
            prev_rgb = np.asarray(Image.open(io.BytesIO(r_prev.content)).convert("RGB"), dtype=np.int16)
            r_run = client.post("/api/processes/run", json={"doc_id": d_pv.id, "op": op_name, "params": {}})
            assert r_run.status_code == 200, r_run.text
            commit_rgb = np.round(np.clip(workspace.get_doc(d_pv.id).data, 0.0, 1.0) * 255.0).astype(np.int16)
            max_px_diff = int(np.max(np.abs(prev_rgb - commit_rgb)))
            assert max_px_diff <= 1, f"Preview disagreed with commit for {op_name}: max diff={max_px_diff}/255"
        finally:
            workspace.delete_doc(d_pv.id)

    # 18. R16-P0-01: Reversible geometry edit on TAN-SIP WCS (flip_h False -> True -> False) recovers exact solved SPCC/SPFC calibration
    sip_hdr = {
        **dict(hdr),
        "CTYPE1": "RA---TAN-SIP",
        "CTYPE2": "DEC--TAN-SIP",
        "A_ORDER": 2,
        "B_ORDER": 2,
        "A_2_0": 1e-6,
        "B_0_2": 1e-6,
    }
    for op_name in ("spcc", "spfc"):
        d_sip = workspace.create_document(f"r16_sip_{op_name}.fits", plate.copy(), header=dict(sip_hdr))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_sip.id, "op": "geometry", "params": {"flip_h": False}}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_sip.id, "op": op_name, "params": {}}).status_code == 200
            initial_solved = workspace.get_doc(d_sip.id).data.copy()
            # Flip horizontally -> SIP WCS discarded -> temporarily blind
            assert client.post(f"/api/documents/{d_sip.id}/history/1/edit", json={"params": {"flip_h": True}}).status_code == 200
            assert workspace.get_doc(d_sip.id).summary()["has_wcs"] is False
            # Also verify recovery survives save/reload while flipped!
            raw_mid = save_project_bytes(workspace.get_doc(d_sip.id), workspace)
            r_mid = client.post("/api/documents/project/load", files={"file": ("mid_sip.astrolab", raw_mid, "application/zip")})
            assert r_mid.status_code == 200, r_mid.text
            mid_id = r_mid.json()["document"]["id"]
            try:
                # Reverse flip back to False on both live and reloaded doc -> must recover exact solved calibration!
                for tid in (d_sip.id, mid_id):
                    assert client.post(f"/api/documents/{tid}/history/1/edit", json={"params": {"flip_h": False}}).status_code == 200
                    assert workspace.get_doc(tid).summary()["has_wcs"] is True
                    np.testing.assert_allclose(workspace.get_doc(tid).data, initial_solved, atol=1e-5)
                    rec_after = client.get(f"/api/documents/{tid}/recipe").json()["steps"]
                    assert "header" not in rec_after[1]["params"]
            finally:
                workspace.delete_doc(mid_id)
        finally:
            workspace.delete_doc(d_sip.id)

    # 19. R16-P1-05 & R17-P1-05: SPCC/SPFC preview matches commit (0/255 diff) for sparse ROI (152,110,128,96) AND downsampled max_dim=128 with explicit & implicit WCS
    import cv2

    for roi_test in ({"x": 64, "y": 42, "w": 220, "h": 160}, {"x": 152, "y": 110, "w": 128, "h": 96}):
        for op_name in ("spcc", "spfc"):
            d_epv = workspace.create_document(f"r16_epv_{op_name}.fits", plate.copy(), header={}, stf_enabled=False)
            try:
                r_prev = client.post(
                    "/api/processes/preview",
                    json={"doc_id": d_epv.id, "op": op_name, "params": {"header": dict(hdr)}, "max_dim": 960, "preview_roi": roi_test},
                )
                assert r_prev.status_code == 200, r_prev.text
                prev_rgb = np.asarray(Image.open(io.BytesIO(r_prev.content)).convert("RGB"), dtype=np.int16)
                r_ds = client.post(
                    "/api/processes/preview",
                    json={"doc_id": d_epv.id, "op": op_name, "params": {"header": dict(hdr)}, "max_dim": 128},
                )
                assert r_ds.status_code == 200, r_ds.text
                ds_rgb = np.asarray(Image.open(io.BytesIO(r_ds.content)).convert("RGB"), dtype=np.int16)
                r_run = client.post("/api/processes/run", json={"doc_id": d_epv.id, "op": op_name, "params": {"header": dict(hdr)}})
                assert r_run.status_code == 200, r_run.text
                committed_f32 = workspace.get_doc(d_epv.id).data
                commit_full = np.round(np.clip(committed_f32, 0.0, 1.0) * 255.0).astype(np.int16)
                commit_roi = commit_full[roi_test["y"] : roi_test["y"] + roi_test["h"], roi_test["x"] : roi_test["x"] + roi_test["w"]]
                assert int(np.max(np.abs(prev_rgb - commit_roi))) == 0
                resized_commit = cv2.resize(committed_f32, (ds_rgb.shape[1], ds_rgb.shape[0]), interpolation=cv2.INTER_AREA)
                resized_rgb = np.round(np.clip(resized_commit, 0.0, 1.0) * 255.0).astype(np.int16)
                assert int(np.max(np.abs(ds_rgb - resized_rgb))) <= 1
            finally:
                workspace.delete_doc(d_epv.id)

    # 20. R18-P0-01 & R18-P1-01: Unsolved -> crop 20px -> assign WCS -> SPCC/SPFC -> identical crop edit, toggle off+on, save/reload, and exported recipe replay all match 0.000000 diff
    crop20 = {"crop_x": 20.0 / 320.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}
    crop_wcs_set = {
        k: str(float(v) - 20.0 if k == "CRPIX1" else v)
        for k, v in hdr.items()
        if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")
    }
    for op_name in ("spcc", "spfc"):
        d_r18 = workspace.create_document(f"r18_postcrop_{op_name}.fits", plate.copy(), header={})
        d_orig = workspace.create_document(f"r18_replay_orig_{op_name}.fits", plate.copy(), header={})
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_r18.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_r18.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_r18.id, "op": op_name, "params": {}}).status_code == 200
            expected_cal = workspace.get_doc(d_r18.id).data.copy()

            # R18-P1-01 & R19-P0-03: Export recipe BEFORE editing and replay on original unsolved plate via recipe API, batch API, and CLI; disabling replayed crop falls back cleanly to blind
            rec_r18 = client.get(f"/api/documents/{d_r18.id}/recipe")
            assert rec_r18.status_code == 200, rec_r18.text
            steps_r18 = rec_r18.json()["steps"]
            assert isinstance(steps_r18[0].get("wcs_anchor"), dict) and "header" not in steps_r18[1]["params"]
            # R20-P0-02: Changing exported crop [20:320] -> [0:300] before replay must reject stale 140.5 anchor and run blind
            edited_steps = [
                {**steps_r18[0], "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}},
                dict(steps_r18[1]),
            ]
            d_ed = workspace.create_document(f"r20_ed_{op_name}.fits", plate.copy(), header={})
            d_ed_bl = workspace.create_document(f"r20_ed_bl_{op_name}.fits", plate.copy(), header={})
            try:
                assert client.post("/api/processes/recipe/run", json={"doc_id": d_ed.id, "steps": edited_steps}).status_code == 200
                assert client.post("/api/processes/run", json={"doc_id": d_ed_bl.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}}).status_code == 200
                assert client.post("/api/processes/run", json={"doc_id": d_ed_bl.id, "op": op_name, "params": {}}).status_code == 200
                assert workspace.get_doc(d_ed.id).summary()["has_wcs"] is False
                np.testing.assert_allclose(workspace.get_doc(d_ed.id).data, workspace.get_doc(d_ed_bl.id).data, atol=1e-5)
                cli_ed, _ = execute_recipe(plate.copy(), edited_steps, header={})
                np.testing.assert_allclose(cli_ed, workspace.get_doc(d_ed_bl.id).data, atol=1e-5)
            finally:
                workspace.delete_doc(d_ed.id)
                workspace.delete_doc(d_ed_bl.id)
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_orig.id, "steps": steps_r18}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_orig.id).data, expected_cal, atol=1e-5)
            # R19-P0-03: Disabling the replayed crop must drop WCS and run blind (not stale cropped CRPIX1=140.5!)
            d_bl_ref = workspace.create_document(f"r19_bl_ref_{op_name}.fits", plate.copy(), header={})
            try:
                assert client.post("/api/processes/run", json={"doc_id": d_bl_ref.id, "op": op_name, "params": {}}).status_code == 200
                expected_full_blind = workspace.get_doc(d_bl_ref.id).data.copy()
                assert client.post(f"/api/documents/{d_orig.id}/history/1/toggle").status_code == 200
                assert workspace.get_doc(d_orig.id).summary()["has_wcs"] is False
                np.testing.assert_allclose(workspace.get_doc(d_orig.id).data, expected_full_blind, atol=1e-5)
                assert client.post(f"/api/documents/{d_orig.id}/history/1/toggle").status_code == 200
                assert workspace.get_doc(d_orig.id).summary()["has_wcs"] is True
                np.testing.assert_allclose(workspace.get_doc(d_orig.id).data, expected_cal, atol=1e-5)
            finally:
                workspace.delete_doc(d_bl_ref.id)
            assert client.post(f"/api/documents/{d_orig.id}/history/0").status_code == 200
            assert client.post("/api/batch/apply", json={"doc_ids": [d_orig.id], "steps": steps_r18}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_orig.id).data, expected_cal, atol=1e-5)
            cli_r18, _ = execute_recipe(plate.copy(), steps_r18, header={})
            np.testing.assert_allclose(cli_r18, expected_cal, atol=1e-5)

            # R18-P0-01a: Resubmit identical crop params via /history/1/edit -> exact 0 diff & has_wcs=True
            assert client.post(f"/api/documents/{d_r18.id}/history/1/edit", json={"params": dict(crop20)}).status_code == 200
            assert workspace.get_doc(d_r18.id).summary()["has_wcs"] is True
            np.testing.assert_allclose(workspace.get_doc(d_r18.id).data, expected_cal, atol=1e-5)

            # R18-P0-01b: Toggle crop OFF (must become blind & has_wcs=False per R14-P0-01!), save/reload, then toggle crop BACK ON -> recovers exact solved pixels!
            assert client.post(f"/api/documents/{d_r18.id}/history/1/toggle").status_code == 200
            assert workspace.get_doc(d_r18.id).summary()["has_wcs"] is False
            raw_off = save_project_bytes(workspace.get_doc(d_r18.id), workspace)
            r_off = client.post("/api/documents/project/load", files={"file": ("r18_off.astrolab", raw_off, "application/zip")})
            assert r_off.status_code == 200, r_off.text
            off_id = r_off.json()["document"]["id"]
            try:
                for tid in (d_r18.id, off_id):
                    assert client.post(f"/api/documents/{tid}/history/1/toggle").status_code == 200
                    assert workspace.get_doc(tid).summary()["has_wcs"] is True
                    np.testing.assert_allclose(workspace.get_doc(tid).data, expected_cal, atol=1e-5)
            finally:
                workspace.delete_doc(off_id)
        finally:
            workspace.delete_doc(d_r18.id)
            workspace.delete_doc(d_orig.id)

    # 21. R19-P0-01: Chained crops (crop1 [0:300] -> crop2 [10:290] -> assign WCS -> SPCC/SPFC) -> editing crop1 to [20:320] clears stale WCS
    for op_name in ("spcc", "spfc"):
        d_ch = workspace.create_document(f"r19_chain_{op_name}.fits", plate.copy(), header={})
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_ch.id, "op": "geometry", "params": {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_ch.id, "op": "geometry", "params": {"crop_x": 10.0 / 300.0, "crop_y": 0.0, "crop_w": 280.0 / 300.0, "crop_h": 1.0}}).status_code == 200
            ch_wcs = {
                k: str(float(v) - 10.0 if k == "CRPIX1" else v)
                for k, v in hdr.items()
                if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")
            }
            assert client.post(f"/api/documents/{d_ch.id}/header", json={"set_keys": ch_wcs, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_ch.id, "op": op_name, "params": {}}).status_code == 200
            # Shift first crop to [20:320] (same output size 300x240!) -> stale WCS on crop2 must NOT be reused!
            assert client.post(
                f"/api/documents/{d_ch.id}/history/1/edit",
                json={"params": {"crop_x": 20.0 / 320.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}},
            ).status_code == 200
            assert workspace.get_doc(d_ch.id).summary()["has_wcs"] is False
            assert workspace.get_doc(d_ch.id).history[3].calibration_wcs == {}
        finally:
            workspace.delete_doc(d_ch.id)

    # 22. R19-P0-02: Solved 180.5 -> crop 20px -> user corrects CRPIX1 to 140.5 -> SPCC/SPFC -> identical crop edit keeps corrected 140.5
    hdr_180 = {**dict(hdr), "CRPIX1": f"{float(hdr['CRPIX1']) + 20.0:.2f}"}
    for op_name in ("spcc", "spfc"):
        d_corr = workspace.create_document(f"r19_corr_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_corr.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_corr.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_corr.id, "op": op_name, "params": {}}).status_code == 200
            expected_corr = workspace.get_doc(d_corr.id).data.copy()
            assert client.post(f"/api/documents/{d_corr.id}/history/1/edit", json={"params": dict(crop20)}).status_code == 200
            assert abs(float(workspace.get_doc(d_corr.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
            np.testing.assert_allclose(workspace.get_doc(d_corr.id).data, expected_corr, atol=1e-5)
        finally:
            workspace.delete_doc(d_corr.id)

    # 23. R19-P1-01: Unsolved plate -> SCNR (same grid) -> inject WCS -> SPCC/SPFC -> exported recipe replays exact calibrated pixels on original unsolved plate
    for op_name in ("spcc", "spfc"):
        d_scnr = workspace.create_document(f"r19_scnr_{op_name}.fits", plate.copy(), header={})
        d_scnr_rep = workspace.create_document(f"r19_scnr_rep_{op_name}.fits", plate.copy(), header={})
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_scnr.id, "op": "scnr", "params": {"amount": 0.2}}).status_code == 200
            assert client.post(f"/api/documents/{d_scnr.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_scnr.id, "op": op_name, "params": {}}).status_code == 200
            expected_scnr = workspace.get_doc(d_scnr.id).data.copy()
            rec_sc = client.get(f"/api/documents/{d_scnr.id}/recipe").json()["steps"]
            assert isinstance(rec_sc[1].get("fallback_wcs"), dict)
            # R20-P0-01: Applying SCNR->inject(160.5)->SPCC recipe to a DIFFERENT solved target (180.5) must preserve target 180.5 and keep 180.5 after two undos
            d_sh = workspace.create_document(f"r20_shift_{op_name}.fits", plate.copy(), header=dict(hdr_180))
            try:
                assert client.post("/api/processes/recipe/run", json={"doc_id": d_sh.id, "steps": rec_sc}).status_code == 200
                assert abs(float(workspace.get_doc(d_sh.id).header["CRPIX1"]) - float(hdr_180["CRPIX1"])) < 1e-3
                assert client.post(f"/api/documents/{d_sh.id}/history/0").status_code == 200
                assert abs(float(workspace.get_doc(d_sh.id).header["CRPIX1"]) - float(hdr_180["CRPIX1"])) < 1e-3
                np.testing.assert_allclose(workspace.get_doc(d_sh.id).data, plate, atol=1e-6)
                cli_hdr_sh = dict(hdr_180)
                execute_recipe(plate.copy(), rec_sc, header=cli_hdr_sh)
                assert abs(float(cli_hdr_sh["CRPIX1"]) - float(hdr_180["CRPIX1"])) < 1e-3
            finally:
                workspace.delete_doc(d_sh.id)
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_scnr_rep.id, "steps": rec_sc}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_scnr_rep.id).data, expected_scnr, atol=1e-5)
            assert client.post(f"/api/documents/{d_scnr_rep.id}/history/0").status_code == 200
            assert client.post("/api/batch/apply", json={"doc_ids": [d_scnr_rep.id], "steps": rec_sc}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_scnr_rep.id).data, expected_scnr, atol=1e-5)
            cli_sc, _ = execute_recipe(plate.copy(), rec_sc, header={})
            np.testing.assert_allclose(cli_sc, expected_scnr, atol=1e-5)
        finally:
            workspace.delete_doc(d_scnr.id)
            workspace.delete_doc(d_scnr_rep.id)

    # 24. R20-P0-03: crop1 [0:300] -> inject 160.5 -> crop2 [20:300] -> SPCC/SPFC -> export/replay -> disable ONLY crop2 keeps 160.5
    for op_name in ("spcc", "spfc"):
        d_m1 = workspace.create_document(f"r20_mc_src_{op_name}.fits", plate.copy(), header={})
        d_m2 = workspace.create_document(f"r20_mc_rep_{op_name}.fits", plate.copy(), header={})
        try:
            c1 = {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}
            c2 = {"crop_x": 20.0 / 300.0, "crop_y": 0.0, "crop_w": 280.0 / 300.0, "crop_h": 1.0}
            assert client.post("/api/processes/run", json={"doc_id": d_m1.id, "op": "geometry", "params": c1}).status_code == 200
            assert client.post(f"/api/documents/{d_m1.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_m1.id, "op": "geometry", "params": c2}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_m1.id, "op": op_name, "params": {}}).status_code == 200
            rec_mc = client.get(f"/api/documents/{d_m1.id}/recipe").json()["steps"]
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_m2.id, "steps": rec_mc}).status_code == 200
            # Disable ONLY crop2 on both source and replayed doc -> both must match at 160.5!
            assert client.post(f"/api/documents/{d_m1.id}/history/2/toggle").status_code == 200
            assert client.post(f"/api/documents/{d_m2.id}/history/2/toggle").status_code == 200
            assert workspace.get_doc(d_m2.id).summary()["has_wcs"] is True
            np.testing.assert_allclose(workspace.get_doc(d_m2.id).data, workspace.get_doc(d_m1.id).data, atol=1e-5)
        finally:
            workspace.delete_doc(d_m1.id)
            workspace.delete_doc(d_m2.id)

    # 25. R20-P0-04: History truncation rebases surviving crop anchor key so identical crop edit retains 140.5
    d_tr = workspace.create_document("r20_trunc_anchor.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_tr.id, "op": "scnr", "params": {"amount": 0.0}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_tr.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_tr.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        for _ in range(17):
            assert client.post("/api/processes/run", json={"doc_id": d_tr.id, "op": "scnr", "params": {"amount": 0.0}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_tr.id, "op": "spcc", "params": {}}).status_code == 200
        assert workspace.get_doc(d_tr.id).history_truncated is True
        expected_tr = workspace.get_doc(d_tr.id).data.copy()
        crop_idx = next(i for i, e in enumerate(workspace.get_doc(d_tr.id).history) if e.op == "geometry")
        assert client.post(f"/api/documents/{d_tr.id}/history/{crop_idx}/edit", json={"params": dict(crop20)}).status_code == 200
        assert workspace.get_doc(d_tr.id).summary()["has_wcs"] is True
        np.testing.assert_allclose(workspace.get_doc(d_tr.id).data, expected_tr, atol=1e-5)
    finally:
        workspace.delete_doc(d_tr.id)

    # 26. R20-P1-01: 160.5 -> crop 20px -> set 160.5 -> SPCC -> correct to 140.5 -> export/replay keeps final header at 140.5 and matches pixels
    d_p11 = workspace.create_document("r20_p11_src.fits", plate.copy(), header=dict(hdr))
    d_p11_r = workspace.create_document("r20_p11_rep.fits", plate.copy(), header=dict(hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_p11.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_p11.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p11.id, "op": "spcc", "params": {}}).status_code == 200
        assert client.post(f"/api/documents/{d_p11.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        expected_p11 = workspace.get_doc(d_p11.id).data.copy()
        rec_p11 = client.get(f"/api/documents/{d_p11.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_p11_r.id, "steps": rec_p11}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_p11_r.id).data, expected_p11, atol=1e-5)
        assert abs(float(workspace.get_doc(d_p11_r.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
    finally:
        workspace.delete_doc(d_p11.id)
        workspace.delete_doc(d_p11_r.id)

    # 27. R20-P1-02: Solve unsolved DNG -> switch RAW mode -> SPCC -> export -> replay on fresh unsolved DNG calibrates identically
    fake_dng2 = tmp_path / "r20_raw_wcs.dng"
    fake_dng2.write_bytes(b"FAKE_DNG_2")
    d_raw2 = workspace.create_document("r20_raw_wcs.dng", plate.copy(), header={}, source_path=str(fake_dng2))
    d_raw_fresh = workspace.create_document("r20_raw_fresh.dng", plate.copy(), header={})
    try:
        assert client.post(f"/api/documents/{d_raw2.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        with monkeypatch.context() as mp:
            mp.setattr(
                "backend.api.documents.load_image_bytes",
                lambda fn, rb, raw_mode=None: (plate.copy(), {"FORMAT": "RAW", "RAW_MODE": raw_mode}),
            )
            assert client.post(f"/api/documents/{d_raw2.id}/raw-mode", json={"raw_mode": "photo_wb"}).status_code == 200
        assert workspace.get_doc(d_raw2.id).initial_has_wcs is False
        assert client.post("/api/processes/run", json={"doc_id": d_raw2.id, "op": "spcc", "params": {}}).status_code == 200
        expected_raw_cal = workspace.get_doc(d_raw2.id).data.copy()
        rec_raw = client.get(f"/api/documents/{d_raw2.id}/recipe").json()["steps"]
        assert isinstance(rec_raw[0].get("fallback_wcs"), dict)
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_raw_fresh.id, "steps": rec_raw}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_raw_fresh.id).data, expected_raw_cal, atol=1e-5)
    finally:
        workspace.delete_doc(d_raw2.id)
        workspace.delete_doc(d_raw_fresh.id)

    # 28. R21-P0-01: Solved 180.5 -> crop [20:320] -> inject 140.5 -> SPCC/SPFC -> edit crop to [0:300] BEFORE export -> exported recipe must NOT resurrect dormant 140.5 anchor
    crop0 = {"crop_x": 0.0, "crop_y": 0.0, "crop_w": 300.0 / 320.0, "crop_h": 1.0}
    for op_name in ("spcc", "spfc"):
        d_r21_1 = workspace.create_document(f"r21_p01_src_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        d_r21_1r = workspace.create_document(f"r21_p01_rep_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_r21_1.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_r21_1.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_r21_1.id, "op": op_name, "params": {}}).status_code == 200
            assert client.post(f"/api/documents/{d_r21_1.id}/history/1/edit", json={"params": dict(crop0)}).status_code == 200
            expected_180 = workspace.get_doc(d_r21_1.id).data.copy()
            assert abs(float(workspace.get_doc(d_r21_1.id).header["CRPIX1"]) - float(hdr_180["CRPIX1"])) < 1e-3
            rec_r21_1 = client.get(f"/api/documents/{d_r21_1.id}/recipe").json()["steps"]
            assert "wcs_anchor" not in rec_r21_1[0]
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_r21_1r.id, "steps": rec_r21_1}).status_code == 200
            assert abs(float(workspace.get_doc(d_r21_1r.id).header["CRPIX1"]) - float(hdr_180["CRPIX1"])) < 1e-3
            np.testing.assert_allclose(workspace.get_doc(d_r21_1r.id).data, expected_180, atol=1e-5)
            cli_hdr_1 = dict(hdr_180)
            cli_1, _ = execute_recipe(plate.copy(), rec_r21_1, header=cli_hdr_1)
            assert abs(float(cli_hdr_1["CRPIX1"]) - float(hdr_180["CRPIX1"])) < 1e-3
            np.testing.assert_allclose(cli_1, expected_180, atol=1e-5)
        finally:
            workspace.delete_doc(d_r21_1.id)
            workspace.delete_doc(d_r21_1r.id)

    # 29. R21-P0-02: SCNR(0) -> crop [20:320] -> inject 140.5 -> SPCC -> shift crop [0:300] (dormant!) -> 17 SCNR(0) overflow -> identical [0:300] edit must stay blind
    d_r21_2 = workspace.create_document("r21_p02_overflow_dormant.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r21_2.id, "op": "scnr", "params": {"amount": 0.0}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r21_2.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r21_2.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r21_2.id, "op": "spcc", "params": {}}).status_code == 200
        assert client.post(f"/api/documents/{d_r21_2.id}/history/2/edit", json={"params": dict(crop0)}).status_code == 200
        assert workspace.get_doc(d_r21_2.id).summary()["has_wcs"] is False
        expected_blind_p02 = workspace.get_doc(d_r21_2.id).data.copy()
        for _ in range(17):
            assert client.post("/api/processes/run", json={"doc_id": d_r21_2.id, "op": "scnr", "params": {"amount": 0.0}}).status_code == 200
        assert workspace.get_doc(d_r21_2.id).history_truncated is True
        crop_idx2 = next(i for i, e in enumerate(workspace.get_doc(d_r21_2.id).history) if e.op == "geometry")
        assert client.post(f"/api/documents/{d_r21_2.id}/history/{crop_idx2}/edit", json={"params": dict(crop0)}).status_code == 200
        assert workspace.get_doc(d_r21_2.id).summary()["has_wcs"] is False
        np.testing.assert_allclose(workspace.get_doc(d_r21_2.id).data, expected_blind_p02, atol=1e-5)
    finally:
        workspace.delete_doc(d_r21_2.id)

    # 30. R21-P0-03 & R21-P1-01: Origin-injected fallback_wcs is chain-scoped (rejects edited crop [0:300]) AND survives re-export/replay cleanly
    d_r21_3 = workspace.create_document("r21_p03_src.fits", plate.copy(), header={})
    d_r21_3_ed = workspace.create_document("r21_p03_ed.fits", plate.copy(), header={})
    d_r21_3_re1 = workspace.create_document("r21_p11_re1.fits", plate.copy(), header={})
    d_r21_3_re2 = workspace.create_document("r21_p11_re2.fits", plate.copy(), header={})
    try:
        assert client.post(f"/api/documents/{d_r21_3.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r21_3.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r21_3.id, "op": "spcc", "params": {}}).status_code == 200
        expected_p03_cal = workspace.get_doc(d_r21_3.id).data.copy()
        rec_p03 = client.get(f"/api/documents/{d_r21_3.id}/recipe").json()["steps"]
        assert isinstance(rec_p03[1].get("fallback_wcs"), dict) and "key" in rec_p03[1]["fallback_wcs"]
        # Editing crop [20:320] -> [0:300] must reject stale fallback_wcs (140.5)
        rec_p03_ed = [{**rec_p03[0], "params": dict(crop0)}, dict(rec_p03[1])]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r21_3_ed.id, "steps": rec_p03_ed}).status_code == 200
        assert workspace.get_doc(d_r21_3_ed.id).history[2].calibration_wcs == {}
        # R21-P1-01: Unmodified replay -> re-export -> replay again retains exact calibration!
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r21_3_re1.id, "steps": rec_p03}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r21_3_re1.id).data, expected_p03_cal, atol=1e-5)
        rec_p03_reexp = client.get(f"/api/documents/{d_r21_3_re1.id}/recipe").json()["steps"]
        assert isinstance(rec_p03_reexp[1].get("fallback_wcs"), dict)
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r21_3_re2.id, "steps": rec_p03_reexp}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r21_3_re2.id).data, expected_p03_cal, atol=1e-5)
    finally:
        workspace.delete_doc(d_r21_3.id)
        workspace.delete_doc(d_r21_3_ed.id)
        workspace.delete_doc(d_r21_3_re1.id)
        workspace.delete_doc(d_r21_3_re2.id)

    # 31. R21-P0-04: AutoCrop(margin_px=0) on 20-left-black-column plate -> inject 140.5 -> export -> replay on 20-right-black-column plate rejects stale anchor via pixel_transform mismatch
    plate_left_pad = plate.copy()
    plate_left_pad[:, :20, :] = 0.0
    plate_right_pad = plate.copy()
    plate_right_pad[:, -20:, :] = 0.0
    d_ac_l = workspace.create_document("r21_ac_left.fits", plate_left_pad, header={})
    d_ac_r = workspace.create_document("r21_ac_right.fits", plate_right_pad, header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_ac_l.id, "op": "auto_crop", "params": {"margin_px": 0}}).status_code == 200
        assert client.post(f"/api/documents/{d_ac_l.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_ac_l.id, "op": "spcc", "params": {}}).status_code == 200
        rec_ac = client.get(f"/api/documents/{d_ac_l.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_ac_r.id, "steps": rec_ac}).status_code == 200
        assert workspace.get_doc(d_ac_r.id).summary()["has_wcs"] is False
        assert workspace.get_doc(d_ac_r.id).history[2].calibration_wcs == {}
    finally:
        workspace.delete_doc(d_ac_l.id)
        workspace.delete_doc(d_ac_r.id)

    # 32. R21-P0-05: Strict _wcs_dicts_equivalent rejects distinct CRVAL1 (180.000150 vs 180.000000), AND flipped SIP target rejects unrelated TAN anchor
    hdr_ra0 = {**dict(hdr_180), "CRVAL1": "180.000000"}
    hdr_ra150 = {**dict(hdr_180), "CRVAL1": "180.000150"}
    d_ra0 = workspace.create_document("r21_ra0.fits", plate.copy(), header=dict(hdr_ra0))
    d_ra150 = workspace.create_document("r21_ra150.fits", plate.copy(), header=dict(hdr_ra150))
    d_un_flip = workspace.create_document("r21_un_flip.fits", plate.copy(), header={})
    d_sip_flip = workspace.create_document("r21_sip_flip.fits", plate.copy(), header=dict(sip_hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_ra0.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_ra0.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        rec_ra0 = client.get(f"/api/documents/{d_ra0.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_ra150.id, "steps": rec_ra0}).status_code == 200
        assert abs(float(workspace.get_doc(d_ra150.id).header["CRVAL1"]) - 180.000150) < 1e-7

        assert client.post("/api/processes/run", json={"doc_id": d_un_flip.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
        assert client.post(f"/api/documents/{d_un_flip.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        rec_flip = client.get(f"/api/documents/{d_un_flip.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_sip_flip.id, "steps": rec_flip}).status_code == 200
        assert workspace.get_doc(d_sip_flip.id).summary()["has_wcs"] is False
    finally:
        workspace.delete_doc(d_ra0.id)
        workspace.delete_doc(d_ra150.id)
        workspace.delete_doc(d_un_flip.id)
        workspace.delete_doc(d_sip_flip.id)

    # 33. R21-P0-06 & R21-P1-03: AI denoise (and blind SPCC) before anchored crop exports zero local paths AND replays its own valid anchor cleanly
    d_ai_anc = workspace.create_document("r21_ai_anc.fits", plate.copy(), header={})
    d_ai_rep = workspace.create_document("r21_ai_rep.fits", plate.copy(), header={})
    d_bl_anc = workspace.create_document("r21_bl_anc.fits", plate.copy(), header={})
    d_bl_rep = workspace.create_document("r21_bl_rep.fits", plate.copy(), header={})
    try:
        # AI denoise (builtin/external) -> crop -> inject 140.5 -> SPFC -> export/replay
        assert client.post(
            "/api/ai/run",
            json={"doc_id": d_ai_anc.id, "task": "denoise", "model_name": "builtin", "tile_size": 64, "overlap": 16, "prefer_coreml": False},
        ).status_code == 200
        # Inject synthetic machine-local resolved_model_path & external model path to verify R21-P1-03 scrubbing inside wcs_anchor.key too
        workspace.get_doc(d_ai_anc.id).history[1].params["resolved_model_path"] = "/Users/secret_user/models/custom_denoise.onnx"
        assert client.post("/api/processes/run", json={"doc_id": d_ai_anc.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_ai_anc.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_ai_anc.id, "op": "spfc", "params": {}}).status_code == 200
        expected_ai_spfc = workspace.get_doc(d_ai_anc.id).data.copy()
        rec_ai_anc = client.get(f"/api/documents/{d_ai_anc.id}/recipe").json()["steps"]
        assert "secret_user" not in json.dumps(rec_ai_anc)
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_ai_rep.id, "steps": rec_ai_anc}).status_code == 200
        assert workspace.get_doc(d_ai_rep.id).summary()["has_wcs"] is True
        np.testing.assert_allclose(workspace.get_doc(d_ai_rep.id).data, expected_ai_spfc, atol=1e-5)

        # Blind SPCC -> crop -> inject 140.5 -> SPFC -> export/replay
        assert client.post("/api/processes/run", json={"doc_id": d_bl_anc.id, "op": "spcc", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_bl_anc.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_bl_anc.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_bl_anc.id, "op": "spfc", "params": {}}).status_code == 200
        expected_bl_spfc = workspace.get_doc(d_bl_anc.id).data.copy()
        rec_bl_anc = client.get(f"/api/documents/{d_bl_anc.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_bl_rep.id, "steps": rec_bl_anc}).status_code == 200
        assert workspace.get_doc(d_bl_rep.id).summary()["has_wcs"] is True
        np.testing.assert_allclose(workspace.get_doc(d_bl_rep.id).data, expected_bl_spfc, atol=1e-5)
    finally:
        workspace.delete_doc(d_ai_anc.id)
        workspace.delete_doc(d_ai_rep.id)
        workspace.delete_doc(d_bl_anc.id)
        workspace.delete_doc(d_bl_rep.id)

    # 34. R21-P1-02: Replaying R20-P1-01 recipe then resubmitting identical crop retains 160.5 calibration & 140.5 header (while changing crop re-tracks live WCS)
    d_p12_src = workspace.create_document("r21_p12_src.fits", plate.copy(), header=dict(hdr))
    d_p12_rep = workspace.create_document("r21_p12_rep.fits", plate.copy(), header=dict(hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_p12_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_p12_src.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p12_src.id, "op": "spcc", "params": {}}).status_code == 200
        assert client.post(f"/api/documents/{d_p12_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        expected_p12 = workspace.get_doc(d_p12_src.id).data.copy()
        rec_p12 = client.get(f"/api/documents/{d_p12_src.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_p12_rep.id, "steps": rec_p12}).status_code == 200
        assert client.post(f"/api/documents/{d_p12_rep.id}/history/1/edit", json={"params": dict(crop20)}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_p12_rep.id).data, expected_p12, atol=1e-5)
        assert abs(float(workspace.get_doc(d_p12_rep.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
    finally:
        workspace.delete_doc(d_p12_src.id)
        workspace.delete_doc(d_p12_rep.id)

    # 35. R21-P1-06: Passing an astropy fits.Header directly to execute_recipe updates WCS in place (20px crop shifts CRPIX1 160.5 -> 140.5)
    from astropy.io import fits as astropy_fits

    fh_wcs = astropy_fits.Header()
    for k, v in hdr.items():
        if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
            fh_wcs[k] = str(v)
        elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
            fh_wcs[k] = float(v)
    fh_wcs.add_history("original observation")
    execute_recipe(plate.copy(), [{"op": "geometry", "params": dict(crop20)}], header=fh_wcs)
    assert abs(float(fh_wcs["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3

    # 36. R22-P0-01: Browser JSON roundtrip (JS serializing 1.0 -> 1, 0.0 -> 0) preserves embedded wcs_anchor signatures identically
    def _js_json_roundtrip(obj):
        def _conv(x):
            if isinstance(x, bool):
                return x
            if isinstance(x, float) and x.is_integer():
                return int(x)
            if isinstance(x, list):
                return [_conv(v) for v in x]
            if isinstance(x, dict):
                return {k: _conv(v) for k, v in x.items()}
            return x
        return json.loads(json.dumps(_conv(obj)))

    d_js_src = workspace.create_document("r22_js_src.fits", plate.copy(), header={})
    d_js_rep = workspace.create_document("r22_js_rep.fits", plate.copy(), header={})
    try:
        assert client.post(
            "/api/ai/run",
            json={"doc_id": d_js_src.id, "task": "denoise", "model_name": "builtin", "tile_size": 64, "overlap": 16, "prefer_coreml": False, "blend_amount": 1.0},
        ).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_js_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_js_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_js_src.id, "op": "spfc", "params": {}}).status_code == 200
        expected_js = workspace.get_doc(d_js_src.id).data.copy()
        rec_js = _js_json_roundtrip(client.get(f"/api/documents/{d_js_src.id}/recipe").json()["steps"])
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_js_rep.id, "steps": rec_js}).status_code == 200
        assert workspace.get_doc(d_js_rep.id).summary()["has_wcs"] is True
        np.testing.assert_allclose(workspace.get_doc(d_js_rep.id).data, expected_js, atol=1e-5)
    finally:
        workspace.delete_doc(d_js_src.id)
        workspace.delete_doc(d_js_rep.id)

    # 37. R22-P0-02: Replaying a solved flip_h + corrected WCS recipe under an all-zero mask MUST discard WCS (never installing flipped WCS over unchanged pixels)
    d_mf_src = workspace.create_document("r22_mf_src.fits", plate.copy(), header=dict(hdr))
    d_mf_tgt = workspace.create_document("r22_mf_tgt.fits", plate.copy(), header=dict(hdr))
    d_mf_zero = workspace.create_document("r22_mf_zero.fits", np.zeros(plate.shape[:2], dtype=np.float32))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_mf_src.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
        assert client.post(f"/api/documents/{d_mf_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        rec_mf = client.get(f"/api/documents/{d_mf_src.id}/recipe").json()["steps"]
        assert client.post("/api/processes/mask/attach", json={"doc_id": d_mf_tgt.id, "mask_doc_id": d_mf_zero.id, "enabled": True}).status_code == 200
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_mf_tgt.id, "steps": rec_mf}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_mf_tgt.id).data, plate, atol=1e-6)
        assert workspace.get_doc(d_mf_tgt.id).summary()["has_wcs"] is False
    finally:
        workspace.delete_doc(d_mf_src.id)
        workspace.delete_doc(d_mf_tgt.id)
        workspace.delete_doc(d_mf_zero.id)

    # 38. R22-P0-03: Horizontally flipping a solved SIP doc BEFORE applying an unsolved-origin recipe rejects unrelated TAN anchors & fallback WCS
    d_un_r22 = workspace.create_document("r22_un_src.fits", plate.copy(), header={})
    d_sip_pre = workspace.create_document("r22_sip_pre.fits", plate.copy(), header=dict(sip_hdr))
    try:
        assert client.post(f"/api/documents/{d_un_r22.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_un_r22.id, "op": "spcc", "params": {}}).status_code == 200
        rec_un_fb = client.get(f"/api/documents/{d_un_r22.id}/recipe").json()["steps"]
        assert client.post("/api/processes/run", json={"doc_id": d_sip_pre.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
        assert workspace.get_doc(d_sip_pre.id).summary()["has_wcs"] is False
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_sip_pre.id, "steps": rec_un_fb}).status_code == 200
        assert workspace.get_doc(d_sip_pre.id).history[-1].calibration_wcs == {}
    finally:
        workspace.delete_doc(d_un_r22.id)
        workspace.delete_doc(d_sip_pre.id)

    # 39. R22-P0-04: Solved 180.5 -> correct original to 160.5 -> crop 20 -> correct to 130.5 -> SPCC stays classified as solved origin (180.5 accepts 130.5, unsolved rejects 130.5)
    wcs_130 = {**crop_wcs_set, "CRPIX1": f"{float(hdr['CRPIX1']) - 30.0:.2f}"}
    d_p04_src = workspace.create_document("r22_p04_src.fits", plate.copy(), header=dict(hdr_180))
    d_p04_180 = workspace.create_document("r22_p04_180.fits", plate.copy(), header=dict(hdr_180))
    d_p04_un = workspace.create_document("r22_p04_un.fits", plate.copy(), header={})
    try:
        assert client.post(f"/api/documents/{d_p04_src.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p04_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_p04_src.id}/header", json={"set_keys": wcs_130, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p04_src.id, "op": "spcc", "params": {}}).status_code == 200
        rec_p04 = client.get(f"/api/documents/{d_p04_src.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_p04_180.id, "steps": rec_p04}).status_code == 200
        assert abs(float(workspace.get_doc(d_p04_180.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 30.0)) < 1e-3
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_p04_un.id, "steps": rec_p04}).status_code == 200
        assert workspace.get_doc(d_p04_un.id).summary()["has_wcs"] is False
    finally:
        workspace.delete_doc(d_p04_src.id)
        workspace.delete_doc(d_p04_180.id)
        workspace.delete_doc(d_p04_un.id)

    # 40. R22-P0-05: Unsolved -> crop [0:300] -> inject 180.5 -> crop [20:300] -> correct to 140.5 -> SPCC/SPFC replays second anchor (140.5) cleanly
    d_p05_src = workspace.create_document("r22_p05_src.fits", plate.copy(), header={})
    d_p05_rep = workspace.create_document("r22_p05_rep.fits", plate.copy(), header={})
    try:
        c2_r22 = {"crop_x": 20.0 / 300.0, "crop_y": 0.0, "crop_w": 280.0 / 300.0, "crop_h": 1.0}
        wcs_180_set = {**set_wcs, "CRPIX1": hdr_180["CRPIX1"]}
        assert client.post("/api/processes/run", json={"doc_id": d_p05_src.id, "op": "geometry", "params": dict(crop0)}).status_code == 200
        assert client.post(f"/api/documents/{d_p05_src.id}/header", json={"set_keys": wcs_180_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p05_src.id, "op": "geometry", "params": c2_r22}).status_code == 200
        assert client.post(f"/api/documents/{d_p05_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p05_src.id, "op": "spcc", "params": {}}).status_code == 200
        expected_p05 = workspace.get_doc(d_p05_src.id).data.copy()
        rec_p05 = client.get(f"/api/documents/{d_p05_src.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_p05_rep.id, "steps": rec_p05}).status_code == 200
        assert abs(float(workspace.get_doc(d_p05_rep.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
        np.testing.assert_allclose(workspace.get_doc(d_p05_rep.id).data, expected_p05, atol=1e-5)
    finally:
        workspace.delete_doc(d_p05_src.id)
        workspace.delete_doc(d_p05_rep.id)

    # 41. R22-P0-06: Solved 180.5 -> crop 20 -> SPCC (160.5) -> correct header to 140.5; replaying on distinct solved 160.5 target rejects BOTH anchor and calibration_override_wcs
    d_p06_src = workspace.create_document("r22_p06_src.fits", plate.copy(), header=dict(hdr_180))
    d_p06_160 = workspace.create_document("r22_p06_160.fits", plate.copy(), header=dict(hdr))
    d_p06_ref = workspace.create_document("r22_p06_ref.fits", plate.copy(), header=dict(hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_p06_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p06_src.id, "op": "spcc", "params": {}}).status_code == 200
        assert client.post(f"/api/documents/{d_p06_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        rec_p06 = client.get(f"/api/documents/{d_p06_src.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_p06_160.id, "steps": rec_p06}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p06_ref.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_p06_ref.id, "op": "spcc", "params": {}}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_p06_160.id).data, workspace.get_doc(d_p06_ref.id).data, atol=1e-5)
    finally:
        workspace.delete_doc(d_p06_src.id)
        workspace.delete_doc(d_p06_160.id)
        workspace.delete_doc(d_p06_ref.id)

    # 42. R22-P1-01, R22-P1-02, R22-P1-03: Unsolved inject->SPCC->correct replays cleanly; scale-only target preserves fallback across identical SCNR edit; toggle crop off/on preserves both fallback & override across project reload
    d_r22_p11 = workspace.create_document("r22_p11_src.fits", plate.copy(), header={})
    d_r22_p11_t = workspace.create_document("r22_p11_tgt.fits", plate.copy(), header={})
    d_r22_sc = workspace.create_document("r22_scale_only.fits", plate.copy(), header={"PIXSCALE": "1.2", "EQUINOX": "2000.0"})
    d_r22_tog = workspace.create_document("r22_tog_src.fits", plate.copy(), header={})
    d_r22_tog_r = workspace.create_document("r22_tog_rep.fits", plate.copy(), header={})
    try:
        # R22-P1-01
        assert client.post(f"/api/documents/{d_r22_p11.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r22_p11.id, "op": "spcc", "params": {}}).status_code == 200
        expected_r22_p11 = workspace.get_doc(d_r22_p11.id).data.copy()
        assert client.post(f"/api/documents/{d_r22_p11.id}/header", json={"set_keys": {**set_wcs, "CRPIX1": hdr_180["CRPIX1"]}, "delete_keys": []}).status_code == 200
        rec_r22_p11 = client.get(f"/api/documents/{d_r22_p11.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r22_p11_t.id, "steps": rec_r22_p11}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r22_p11_t.id).data, expected_r22_p11, atol=1e-5)

        # R22-P1-02: scale-only target + SCNR(0) -> SPCC fallback -> identical SCNR(0) edit keeps calibration
        rec_scnr_fb = [{"op": "scnr", "params": {"amount": 0.0}}, *rec_r22_p11]
        rec_scnr_fb[1] = {**rec_r22_p11[0], "fallback_wcs": rec_r22_p11[0]["fallback_wcs"]["wcs"]}
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r22_sc.id, "steps": rec_scnr_fb}).status_code == 200
        expected_sc_fb = workspace.get_doc(d_r22_sc.id).data.copy()
        assert client.post(f"/api/documents/{d_r22_sc.id}/history/1/edit", json={"params": {"amount": 0.0}}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r22_sc.id).data, expected_sc_fb, atol=1e-5)

        # R22-P1-03: crop -> SPCC fallback toggled off -> saved/reloaded -> toggled on restores exact calibration
        assert client.post(f"/api/documents/{d_r22_tog.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r22_tog.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r22_tog.id, "op": "spcc", "params": {}}).status_code == 200
        expected_tog = workspace.get_doc(d_r22_tog.id).data.copy()
        rec_tog = client.get(f"/api/documents/{d_r22_tog.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r22_tog_r.id, "steps": rec_tog}).status_code == 200
        assert client.post(f"/api/documents/{d_r22_tog_r.id}/history/1/toggle").status_code == 200
        raw_tog = save_project_bytes(workspace.get_doc(d_r22_tog_r.id), workspace)
        r_tog_ld = client.post("/api/documents/project/load", files={"file": ("tog_fb.astrolab", raw_tog, "application/zip")})
        assert r_tog_ld.status_code == 200, r_tog_ld.text
        tog_ld_id = r_tog_ld.json()["document"]["id"]
        try:
            for tid in (d_r22_tog_r.id, tog_ld_id):
                assert client.post(f"/api/documents/{tid}/history/1/toggle").status_code == 200
                np.testing.assert_allclose(workspace.get_doc(tid).data, expected_tog, atol=1e-5)
        finally:
            workspace.delete_doc(tog_ld_id)
    finally:
        workspace.delete_doc(d_r22_p11.id)
        workspace.delete_doc(d_r22_p11_t.id)
        workspace.delete_doc(d_r22_sc.id)
        workspace.delete_doc(d_r22_tog.id)
        workspace.delete_doc(d_r22_tog_r.id)

    # 43. R22-P1-04 & R22-P1-05: Free-text PIXSCALE="60 arcsec/pix" header edit returns HTTP 200 & valid recipe export; explicit SPCC header FILENAME path stripped from exported params and wcs_anchor.key
    d_r22_hdr = workspace.create_document("r22_pixscale_text.fits", plate.copy(), header=dict(hdr))
    d_r22_fn = workspace.create_document("r22_fn_strip.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r22_hdr.id, "op": "spcc", "params": {}}).status_code == 200
        rev_before = workspace.get_doc(d_r22_hdr.id).revision
        r_pix = client.post(f"/api/documents/{d_r22_hdr.id}/header", json={"set_keys": {"PIXSCALE": "60 arcsec/pix"}, "delete_keys": []})
        assert r_pix.status_code == 200, r_pix.text
        assert workspace.get_doc(d_r22_hdr.id).revision > rev_before
        assert client.get(f"/api/documents/{d_r22_hdr.id}/recipe").status_code == 200

        explicit_hdr_with_path = {**dict(hdr), "FILENAME": "/Users/Alice/raw/orion.fits"}
        assert client.post("/api/processes/run", json={"doc_id": d_r22_fn.id, "op": "spcc", "params": {"header": explicit_hdr_with_path}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r22_fn.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r22_fn.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        rec_fn = client.get(f"/api/documents/{d_r22_fn.id}/recipe").json()["steps"]
        rec_fn_str = json.dumps(rec_fn)
        assert "/Users/Alice" not in rec_fn_str and "FILENAME" not in rec_fn_str
        assert "CRVAL1" in rec_fn[0]["params"]["header"]
    finally:
        workspace.delete_doc(d_r22_hdr.id)
        workspace.delete_doc(d_r22_fn.id)

    # 44. R23-P0-01: Solved 180.5 -> correct 160.5 -> SCNR(0) -> export -> replay on 180.5 -> correct 130.5 -> SPCC -> resubmit identical SCNR keeps 130.5 (live & across project reload)
    d_r23_1s = workspace.create_document("r23_p01_src.fits", plate.copy(), header=dict(hdr_180))
    d_r23_1r = workspace.create_document("r23_p01_rep.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post(f"/api/documents/{d_r23_1s.id}/header", json={"set_keys": set_wcs, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r23_1s.id, "op": "scnr", "params": {"amount": 0.0}}).status_code == 200
        rec_r23_1 = client.get(f"/api/documents/{d_r23_1s.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r23_1r.id, "steps": rec_r23_1}).status_code == 200
        assert client.post(f"/api/documents/{d_r23_1r.id}/header", json={"set_keys": wcs_130, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r23_1r.id, "op": "spcc", "params": {}}).status_code == 200
        expected_130 = workspace.get_doc(d_r23_1r.id).data.copy()
        raw_r23_1 = save_project_bytes(workspace.get_doc(d_r23_1r.id), workspace)
        r_ld_1 = client.post("/api/documents/project/load", files={"file": ("r23_p01.astrolab", raw_r23_1, "application/zip")})
        assert r_ld_1.status_code == 200, r_ld_1.text
        ld_1_id = r_ld_1.json()["document"]["id"]
        try:
            for tid in (d_r23_1r.id, ld_1_id):
                assert client.post(f"/api/documents/{tid}/history/1/edit", json={"params": {"amount": 0.0}}).status_code == 200
                assert abs(float(workspace.get_doc(tid).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 30.0)) < 1e-3
                np.testing.assert_allclose(workspace.get_doc(tid).data, expected_130, atol=1e-5)
        finally:
            workspace.delete_doc(ld_1_id)
    finally:
        workspace.delete_doc(d_r23_1s.id)
        workspace.delete_doc(d_r23_1r.id)

    # 45. R23-P0-02: Unsolved -> inject SIP -> flip_h -> 19 SCNR(0) history truncation -> applying unsolved-origin anchored crop recipe STILL rejects unrelated TAN calibration
    d_r23_2_src = workspace.create_document("r23_p02_un_src.fits", plate.copy(), header={})
    d_r23_2_tgt = workspace.create_document("r23_p02_trunc_sip.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r23_2_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r23_2_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r23_2_src.id, "op": "spcc", "params": {}}).status_code == 200
        rec_un_crop = client.get(f"/api/documents/{d_r23_2_src.id}/recipe").json()["steps"]

        sip_set = {k: str(v) for k, v in sip_hdr.items() if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "A_ORDER", "B_ORDER", "A_2_0", "B_0_2")}
        assert client.post(f"/api/documents/{d_r23_2_tgt.id}/header", json={"set_keys": sip_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r23_2_tgt.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
        for _ in range(19):
            assert client.post("/api/processes/run", json={"doc_id": d_r23_2_tgt.id, "op": "scnr", "params": {"amount": 0.0}}).status_code == 200
        assert workspace.get_doc(d_r23_2_tgt.id).history_truncated is True
        assert workspace.get_doc(d_r23_2_tgt.id).truncated_had_wcs is True
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r23_2_tgt.id, "steps": rec_un_crop}).status_code == 200
        assert workspace.get_doc(d_r23_2_tgt.id).summary()["has_wcs"] is False
        assert workspace.get_doc(d_r23_2_tgt.id).history[-1].calibration_wcs == {}
    finally:
        workspace.delete_doc(d_r23_2_src.id)
        workspace.delete_doc(d_r23_2_tgt.id)

    # 46. R23-P0-03: 41c41e1-style project archive (has initial_wcs=180.5 & active cropped header=160.5, no initial_wcs_snapshot/initial_has_wcs) loads origin snapshot from initial_wcs so exported crop yields 140.5 on 160.5 target
    d_r23_3 = workspace.create_document("r23_p03_legacy.fits", plate.copy(), header=dict(hdr_180))
    d_r23_3_t = workspace.create_document("r23_p03_tgt160.fits", plate.copy(), header=dict(hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r23_3.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        raw_cur = save_project_bytes(workspace.get_doc(d_r23_3.id), workspace)
        # Strip post-41c41e1 manifest fields to simulate exact 41c41e1 archive
        buf_41 = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_cur), "r") as zin, zipfile.ZipFile(buf_41, "w") as zout:
            for item in zin.infolist():
                if item.filename == "manifest.json":
                    m41 = json.loads(zin.read(item.filename).decode("utf-8"))
                    m41.pop("initial_wcs_snapshot", None)
                    m41.pop("initial_has_wcs", None)
                    m41.pop("truncated_had_wcs", None)
                    zout.writestr(item, json.dumps(m41))
                else:
                    zout.writestr(item, zin.read(item.filename))
        r_41 = client.post("/api/documents/project/load", files={"file": ("legacy_41.astrolab", buf_41.getvalue(), "application/zip")})
        assert r_41.status_code == 200, r_41.text
        id_41 = r_41.json()["document"]["id"]
        try:
            rec_41 = client.get(f"/api/documents/{id_41}/recipe").json()["steps"]
            assert "wcs_anchor" not in rec_41[0]
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_r23_3_t.id, "steps": rec_41}).status_code == 200
            assert abs(float(workspace.get_doc(d_r23_3_t.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
        finally:
            workspace.delete_doc(id_41)
    finally:
        workspace.delete_doc(d_r23_3.id)
        workspace.delete_doc(d_r23_3_t.id)

    # 47. R23-P0-04: Alternate-only celestial WCS (CTYPE1A/CRPIX1A=180.5) rejects unsolved-origin anchored crop recipe and preserves CRPIX1A=160.5 across API, batch, and CLI
    alt_hdr = {
        "CTYPE1A": "RA---TAN",
        "CTYPE2A": "DEC--TAN",
        "CUNIT1A": "deg",
        "CUNIT2A": "deg",
        "CRVAL1A": float(hdr_180["CRVAL1"]),
        "CRVAL2A": float(hdr_180["CRVAL2"]),
        "CRPIX1A": float(hdr_180["CRPIX1"]),
        "CRPIX2A": float(hdr_180["CRPIX2"]),
        "CD1_1A": float(hdr_180["CD1_1"]),
        "CD1_2A": float(hdr_180["CD1_2"]),
        "CD2_1A": float(hdr_180["CD2_1"]),
        "CD2_2A": float(hdr_180["CD2_2"]),
    }
    d_r23_4s = workspace.create_document("r23_p04_un.fits", plate.copy(), header={})
    d_r23_4a = workspace.create_document("r23_p04_alt.fits", plate.copy(), header=dict(alt_hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r23_4s.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r23_4s.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        rec_alt_test = client.get(f"/api/documents/{d_r23_4s.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r23_4a.id, "steps": rec_alt_test}).status_code == 200
        ah = workspace.get_doc(d_r23_4a.id).header
        assert "CRPIX1" not in ah and abs(float(ah["CRPIX1A"]) - float(hdr["CRPIX1"])) < 1e-3
        cli_alt_hdr = dict(alt_hdr)
        execute_recipe(plate.copy(), rec_alt_test, header=cli_alt_hdr)
        assert "CRPIX1" not in cli_alt_hdr and abs(float(cli_alt_hdr["CRPIX1A"]) - float(hdr["CRPIX1"])) < 1e-3
    finally:
        workspace.delete_doc(d_r23_4s.id)
        workspace.delete_doc(d_r23_4a.id)

    # 48. R23-P0-05 & R23-P1-01: Solved SIP -> flip_h -> inject TAN -> SPCC -> delete WCS -> export emits solved-origin calibration_override_wcs (NOT fallback_wcs), matching SIP target & rejecting unsolved target; WCSNAME path scrubbed from exported recipe
    d_r23_5s = workspace.create_document("r23_p05_sip_src.fits", plate.copy(), header=dict(sip_hdr))
    d_r23_5t = workspace.create_document("r23_p05_sip_tgt.fits", plate.copy(), header=dict(sip_hdr))
    d_r23_5u = workspace.create_document("r23_p05_un_tgt.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r23_5s.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
        tan_with_wcsname = {**set_wcs, "WCSNAME": "/Users/Alice/raw/M42.fits"}
        assert client.post(f"/api/documents/{d_r23_5s.id}/header", json={"set_keys": tan_with_wcsname, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r23_5s.id, "op": "spcc", "params": {}}).status_code == 200
        expected_r23_5 = workspace.get_doc(d_r23_5s.id).data.copy()
        # Delete all WCS cards after SPCC
        del_keys = list(workspace.get_doc(d_r23_5s.id).header.keys())
        assert client.post(f"/api/documents/{d_r23_5s.id}/header", json={"set_keys": {}, "delete_keys": del_keys}).status_code == 200
        rec_r23_5 = client.get(f"/api/documents/{d_r23_5s.id}/recipe").json()["steps"]
        assert "/Users/Alice" not in json.dumps(rec_r23_5)
        assert "fallback_wcs" not in rec_r23_5[1] and isinstance(rec_r23_5[1].get("calibration_override_wcs"), dict)
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r23_5t.id, "steps": rec_r23_5}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r23_5t.id).data, expected_r23_5, atol=1e-5)
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r23_5u.id, "steps": rec_r23_5}).status_code == 200
        assert workspace.get_doc(d_r23_5u.id).history[-1].calibration_wcs == {}
    finally:
        workspace.delete_doc(d_r23_5s.id)
        workspace.delete_doc(d_r23_5t.id)
        workspace.delete_doc(d_r23_5u.id)

    # 49. R24-P0-01: Unsolved -> crop 20 -> inject 140.5 -> SPCC/SPFC -> jump to history 0 -> inject 210.5 -> resubmit identical crop -> jump to history 2 produces 190.5 (never resurrecting stale 140.5)
    wcs_210_set = {**set_wcs, "CRPIX1": f"{float(hdr['CRPIX1']) + 50.0:.2f}"}
    hdr_210 = {**dict(hdr), "CRPIX1": f"{float(hdr['CRPIX1']) + 50.0:.2f}"}
    for op_name in ("spcc", "spfc"):
        d_r24_1 = workspace.create_document(f"r24_p01_{op_name}.fits", plate.copy(), header={})
        d_r24_1ref = workspace.create_document(f"r24_p01_ref_{op_name}.fits", plate.copy(), header=dict(hdr_210))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_r24_1.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_r24_1.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_r24_1.id, "op": op_name, "params": {}}).status_code == 200
            assert client.post(f"/api/documents/{d_r24_1.id}/history/0").status_code == 200
            assert client.post(f"/api/documents/{d_r24_1.id}/header", json={"set_keys": wcs_210_set, "delete_keys": []}).status_code == 200
            assert client.post(f"/api/documents/{d_r24_1.id}/history/1/edit", json={"params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_r24_1.id}/history/2").status_code == 200

            assert client.post("/api/processes/run", json={"doc_id": d_r24_1ref.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_r24_1ref.id, "op": op_name, "params": {}}).status_code == 200
            assert abs(float(workspace.get_doc(d_r24_1.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) + 30.0)) < 1e-3
            np.testing.assert_allclose(workspace.get_doc(d_r24_1.id).data, workspace.get_doc(d_r24_1ref.id).data, atol=1e-5)
        finally:
            workspace.delete_doc(d_r24_1.id)
            workspace.delete_doc(d_r24_1ref.id)

    # 50. R24-P0-02: Solved 180.5 -> crop 20 -> correct 140.5 -> SPCC/SPFC -> delete WCS cards -> resubmit identical crop retains 140.5 calibration live & across .astrolab reload
    for op_name in ("spcc", "spfc"):
        d_r24_2 = workspace.create_document(f"r24_p02_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_r24_2.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_r24_2.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_r24_2.id, "op": op_name, "params": {}}).status_code == 200
            expected_r24_2 = workspace.get_doc(d_r24_2.id).data.copy()
            del_keys_2 = list(workspace.get_doc(d_r24_2.id).header.keys())
            assert client.post(f"/api/documents/{d_r24_2.id}/header", json={"set_keys": {}, "delete_keys": del_keys_2}).status_code == 200
            raw_r24_2 = save_project_bytes(workspace.get_doc(d_r24_2.id), workspace)
            r_ld_24 = client.post("/api/documents/project/load", files={"file": (f"r24_p02_{op_name}.astrolab", raw_r24_2, "application/zip")})
            assert r_ld_24.status_code == 200, r_ld_24.text
            ld_24_id = r_ld_24.json()["document"]["id"]
            try:
                for tid in (d_r24_2.id, ld_24_id):
                    assert client.post(f"/api/documents/{tid}/history/1/edit", json={"params": dict(crop20)}).status_code == 200
                    assert workspace.get_doc(tid).summary()["has_wcs"] is False
                    np.testing.assert_allclose(workspace.get_doc(tid).data, expected_r24_2, atol=1e-5)
            finally:
                workspace.delete_doc(ld_24_id)
        finally:
            workspace.delete_doc(d_r24_2.id)

    # 51. R24-P0-03: Solved 180.5 -> rotate 17 deg -> correct CRPIX -> SPCC/SPFC -> delete WCS -> export/replay matches across API, batch, and CLI with full float64 precision
    for op_name in ("spcc", "spfc"):
        d_r24_3s = workspace.create_document(f"r24_p03_src_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        d_r24_3a = workspace.create_document(f"r24_p03_api_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        d_r24_3b = workspace.create_document(f"r24_p03_bat_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_r24_3s.id, "op": "geometry", "params": {"rotate_deg": 17.0}}).status_code == 200
            rot_wcs = {
                **{k: str(v) for k, v in workspace.get_doc(d_r24_3s.id).header.items() if k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")},
                "CRPIX1": "160.6680334744",
                "CRPIX2": "120.3756617697",
                "WCSNAME": '"Alice Smith"@example.org alice@example.org-2026-01-01 拍摄路径/data/alice/obs/M42.fits',
            }
            assert client.post(f"/api/documents/{d_r24_3s.id}/header", json={"set_keys": rot_wcs, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_r24_3s.id, "op": op_name, "params": {}}).status_code == 200
            expected_r24_3 = workspace.get_doc(d_r24_3s.id).data.copy()
            del_keys_3 = list(workspace.get_doc(d_r24_3s.id).header.keys())
            assert client.post(f"/api/documents/{d_r24_3s.id}/header", json={"set_keys": {}, "delete_keys": del_keys_3}).status_code == 200
            rec_r24_3 = client.get(f"/api/documents/{d_r24_3s.id}/recipe").json()["steps"]
            rec_r24_3_str = json.dumps(rec_r24_3)
            for forbidden in ("Alice Smith", "example.org", "/data/alice"):
                assert forbidden not in rec_r24_3_str
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_r24_3a.id, "steps": rec_r24_3}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_r24_3a.id).data, expected_r24_3, atol=1e-5)
            assert client.post("/api/batch/apply", json={"doc_ids": [d_r24_3b.id], "steps": rec_r24_3}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_r24_3b.id).data, expected_r24_3, atol=1e-5)
            cli_r24_3, _ = execute_recipe(plate.copy(), rec_r24_3, header=dict(hdr_180))
            np.testing.assert_allclose(cli_r24_3, expected_r24_3, atol=1e-5)
        finally:
            workspace.delete_doc(d_r24_3s.id)
            workspace.delete_doc(d_r24_3a.id)
            workspace.delete_doc(d_r24_3b.id)

    # 52. R24-P0-04: Unsolved -> attach all-ones mask -> flip_h -> detach mask -> inject flipped TAN -> SPCC/SPFC -> export/replay matches across API, batch, and CLI, while replaying under an active zero mask STILL rejects the anchor!
    d_ones = workspace.create_document("r24_ones_mask.fits", np.ones(plate.shape[:2], dtype=np.float32))
    d_zeros = workspace.create_document("r24_zeros_mask.fits", np.zeros(plate.shape[:2], dtype=np.float32))
    try:
        for op_name in ("spcc", "spfc"):
            d_r24_4s = workspace.create_document(f"r24_p04_src_{op_name}.fits", plate.copy(), header={})
            d_r24_4a = workspace.create_document(f"r24_p04_api_{op_name}.fits", plate.copy(), header={})
            d_r24_4b = workspace.create_document(f"r24_p04_bat_{op_name}.fits", plate.copy(), header={})
            d_r24_4z = workspace.create_document(f"r24_p04_zero_{op_name}.fits", plate.copy(), header={})
            try:
                assert client.post("/api/processes/mask/attach", json={"doc_id": d_r24_4s.id, "mask_doc_id": d_ones.id, "enabled": True}).status_code == 200
                assert client.post("/api/processes/run", json={"doc_id": d_r24_4s.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
                assert client.post("/api/processes/mask/detach", json={"doc_id": d_r24_4s.id}).status_code == 200
                flipped_tan = {
                    **set_wcs,
                    "CRPIX1": f"{plate.shape[1] + 1.0 - float(hdr['CRPIX1']):.2f}",
                    "CD1_1": f"{-float(hdr['CD1_1']):.8f}",
                }
                assert client.post(f"/api/documents/{d_r24_4s.id}/header", json={"set_keys": flipped_tan, "delete_keys": []}).status_code == 200
                assert client.post("/api/processes/run", json={"doc_id": d_r24_4s.id, "op": op_name, "params": {}}).status_code == 200
                expected_r24_4 = workspace.get_doc(d_r24_4s.id).data.copy()
                rec_r24_4 = client.get(f"/api/documents/{d_r24_4s.id}/recipe").json()["steps"]
                assert client.post("/api/processes/recipe/run", json={"doc_id": d_r24_4a.id, "steps": rec_r24_4}).status_code == 200
                assert workspace.get_doc(d_r24_4a.id).summary()["has_wcs"] is True
                np.testing.assert_allclose(workspace.get_doc(d_r24_4a.id).data, expected_r24_4, atol=1e-5)
                assert client.post("/api/batch/apply", json={"doc_ids": [d_r24_4b.id], "steps": rec_r24_4}).status_code == 200
                np.testing.assert_allclose(workspace.get_doc(d_r24_4b.id).data, expected_r24_4, atol=1e-5)
                cli_r24_4, _ = execute_recipe(plate.copy(), rec_r24_4, header={})
                np.testing.assert_allclose(cli_r24_4, expected_r24_4, atol=1e-5)
                # Active zero mask on target changes effective mask digest -> MUST reject flipped anchor!
                assert client.post("/api/processes/mask/attach", json={"doc_id": d_r24_4z.id, "mask_doc_id": d_zeros.id, "enabled": True}).status_code == 200
                assert client.post("/api/processes/recipe/run", json={"doc_id": d_r24_4z.id, "steps": rec_r24_4}).status_code == 200
                assert workspace.get_doc(d_r24_4z.id).summary()["has_wcs"] is False
                assert workspace.get_doc(d_r24_4z.id).history[-1].calibration_wcs == {}
            finally:
                for d_tmp in (d_r24_4s, d_r24_4a, d_r24_4b, d_r24_4z):
                    workspace.delete_doc(d_tmp.id)
    finally:
        workspace.delete_doc(d_ones.id)
        workspace.delete_doc(d_zeros.id)

    # 53. R25-P0-01 & R25-P1-01 & R25-P1-02: Distinct 4th-order SIP coefficients (A_4_0=1e-13 vs 5.1e-12) NEVER overwrite each other across API, batch, and CLI; dotted-date email, quoted-at email, and pure-CJK path in WCSNAME are stripped from exported recipes
    sip_r25_src = {
        "CTYPE1": "RA---TAN-SIP",
        "CTYPE2": "DEC--TAN-SIP",
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "CRVAL1": 83.822,
        "CRVAL2": -5.391,
        "CRPIX1": 1024.5,
        "CRPIX2": 32.5,
        "CD1_1": -0.0005,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": 0.0005,
        "A_ORDER": 4,
        "B_ORDER": 4,
        "A_4_0": 1e-13,
        "B_0_2": 1e-7,
    }
    sip_r25_tgt = {**sip_r25_src, "A_4_0": 5.1e-12}
    wide_img = np.full((64, 2048, 3), 0.25, dtype=np.float32)
    crop128 = {"crop_x": 128.0 / 2048.0, "crop_y": 0.0, "crop_w": 1920.0 / 2048.0, "crop_h": 1.0}
    d_sip25_s = workspace.create_document("r25_sip_src.fits", wide_img.copy(), header=dict(sip_r25_src))
    d_sip25_a = workspace.create_document("r25_sip_api.fits", wide_img.copy(), header=dict(sip_r25_tgt))
    d_sip25_b = workspace.create_document("r25_sip_bat.fits", wide_img.copy(), header=dict(sip_r25_tgt))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_sip25_s.id, "op": "geometry", "params": dict(crop128)}).status_code == 200
        for bad_wcsname in (
            "alice@example.org.2026-12-27",
            'Contact "alice@lab"@example.org',
            "拍摄路径/资料/张三/天文/M42.fits",
        ):
            assert client.post(
                f"/api/documents/{d_sip25_s.id}/header",
                json={"set_keys": {"CRPIX1": "876.5", "WCSNAME": bad_wcsname}, "delete_keys": []},
            ).status_code == 200
            rec_check = json.dumps(client.get(f"/api/documents/{d_sip25_s.id}/recipe").json()["steps"], ensure_ascii=False)
            for forbidden in ("example.org", "alice@lab", "拍摄路径", "张三"):
                assert forbidden not in rec_check
        rec_sip25 = client.get(f"/api/documents/{d_sip25_s.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_sip25_a.id, "steps": rec_sip25}).status_code == 200
        assert abs(float(workspace.get_doc(d_sip25_a.id).header["CRPIX1"]) - 896.5) < 1e-6
        assert abs(float(workspace.get_doc(d_sip25_a.id).header["A_4_0"]) - 5.1e-12) < 1e-15
        assert client.post("/api/batch/apply", json={"doc_ids": [d_sip25_b.id], "steps": rec_sip25}).status_code == 200
        assert abs(float(workspace.get_doc(d_sip25_b.id).header["CRPIX1"]) - 896.5) < 1e-6
        assert abs(float(workspace.get_doc(d_sip25_b.id).header["A_4_0"]) - 5.1e-12) < 1e-15
        cli_sip_hdr = dict(sip_r25_tgt)
        execute_recipe(wide_img.copy(), rec_sip25, header=cli_sip_hdr)
        assert abs(float(cli_sip_hdr["CRPIX1"]) - 896.5) < 1e-6
        assert abs(float(cli_sip_hdr["A_4_0"]) - 5.1e-12) < 1e-15
    finally:
        workspace.delete_doc(d_sip25_s.id)
        workspace.delete_doc(d_sip25_a.id)
        workspace.delete_doc(d_sip25_b.id)

    # 54. R25-P0-02: Unsolved-origin recipe (crop 20 -> inject 140.5 -> SPFC) rejects pre-flipped unsolved targets across API, batch, and CLI while matching untouched original plate cleanly
    d_r25_2s = workspace.create_document("r25_p02_src.fits", plate.copy(), header={})
    d_r25_2fa = workspace.create_document("r25_p02_flip_api.fits", plate.copy(), header={})
    d_r25_2fb = workspace.create_document("r25_p02_flip_bat.fits", plate.copy(), header={})
    d_r25_2ok = workspace.create_document("r25_p02_ok.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r25_2s.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r25_2s.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r25_2s.id, "op": "spfc", "params": {}}).status_code == 200
        expected_r25_2 = workspace.get_doc(d_r25_2s.id).data.copy()
        rec_r25_2 = client.get(f"/api/documents/{d_r25_2s.id}/recipe").json()["steps"]
        # Original untouched plate still matches cleanly
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r25_2ok.id, "steps": rec_r25_2}).status_code == 200
        assert workspace.get_doc(d_r25_2ok.id).summary()["has_wcs"] is True
        np.testing.assert_allclose(workspace.get_doc(d_r25_2ok.id).data, expected_r25_2, atol=1e-5)
        # Pre-flipped unsolved target MUST reject unsolved-origin anchor across API, batch, and CLI!
        for d_fl in (d_r25_2fa, d_r25_2fb):
            assert client.post("/api/processes/run", json={"doc_id": d_fl.id, "op": "geometry", "params": {"flip_h": True}}).status_code == 200
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r25_2fa.id, "steps": rec_r25_2}).status_code == 200
        assert workspace.get_doc(d_r25_2fa.id).summary()["has_wcs"] is False
        assert workspace.get_doc(d_r25_2fa.id).history[-1].calibration_wcs == {}
        assert client.post("/api/batch/apply", json={"doc_ids": [d_r25_2fb.id], "steps": rec_r25_2}).status_code == 200
        assert workspace.get_doc(d_r25_2fb.id).summary()["has_wcs"] is False
        assert workspace.get_doc(d_r25_2fb.id).history[-1].calibration_wcs == {}
        cli_fl_hdr: dict[str, Any] = {}
        flipped_plate = np.ascontiguousarray(plate[:, ::-1, :])
        execute_recipe(flipped_plate, rec_r25_2, header=cli_fl_hdr)
        assert "CRPIX1" not in cli_fl_hdr
    finally:
        for d_tmp in (d_r25_2s, d_r25_2fa, d_r25_2fb, d_r25_2ok):
            workspace.delete_doc(d_tmp.id)

    # 55. R26-P0-01: 3-HDU FITS with DET2IM/D2IMDIS lookup distortion table matches original on replay (0 diff) and NEVER overwrites an otherwise identical table-free target (preserves 160.5)
    det2im_hdr = {
        **dict(hdr_180),
        "D2IMDIS1": "Lookup",
        "D2IMDIS2": "Lookup",
        "D2IM1.EXTVER": 1,
        "D2IM2.EXTVER": 2,
        "D2IM1.NAXES": 2,
        "D2IM1.AXIS.1": 1,
        "D2IM1.AXIS.2": 2,
    }
    for op_name in ("spcc", "spfc"):
        d_d2_src = workspace.create_document(f"r26_d2_src_{op_name}.fits", plate.copy(), header=dict(det2im_hdr))
        d_d2_orig = workspace.create_document(f"r26_d2_orig_{op_name}.fits", plate.copy(), header=dict(det2im_hdr))
        d_d2_free = workspace.create_document(f"r26_d2_free_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        d_d2_ref = workspace.create_document(f"r26_d2_ref_{op_name}.fits", plate.copy(), header=dict(hdr_180))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_d2_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{d_d2_src.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_d2_src.id, "op": op_name, "params": {}}).status_code == 200
            expected_d2_orig = workspace.get_doc(d_d2_src.id).data.copy()
            rec_d2 = client.get(f"/api/documents/{d_d2_src.id}/recipe").json()["steps"]
            assert "D2IMDIS1" not in json.dumps(rec_d2)
            assert "expected_origin_lookup_digest" in rec_d2[0]["wcs_anchor"]
            # Original 3-HDU lookup doc replays identically (140.5)
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_d2_orig.id, "steps": rec_d2}).status_code == 200
            assert abs(float(workspace.get_doc(d_d2_orig.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
            np.testing.assert_allclose(workspace.get_doc(d_d2_orig.id).data, expected_d2_orig, atol=1e-5)
            # Table-free target rejects lookup anchor and keeps 160.5!
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_d2_free.id, "steps": rec_d2}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_d2_ref.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_d2_ref.id, "op": op_name, "params": {}}).status_code == 200
            assert abs(float(workspace.get_doc(d_d2_free.id).header["CRPIX1"]) - float(hdr["CRPIX1"])) < 1e-3
            np.testing.assert_allclose(workspace.get_doc(d_d2_free.id).data, workspace.get_doc(d_d2_ref.id).data, atol=1e-5)
            cli_free_hdr = dict(hdr_180)
            cli_free_out, _ = execute_recipe(plate.copy(), rec_d2, header=cli_free_hdr)
            assert abs(float(cli_free_hdr["CRPIX1"]) - float(hdr["CRPIX1"])) < 1e-3
            np.testing.assert_allclose(cli_free_out, workspace.get_doc(d_d2_ref.id).data, atol=1e-5)
        finally:
            for d_tmp in (d_d2_src, d_d2_orig, d_d2_free, d_d2_ref):
                workspace.delete_doc(d_tmp.id)

    # 56. R26-P0-02: Fortran D-exponent CRPIX1='160.50D+00' parses identically in SPCC/SPFC across live run, recipe replay, batch, and CLI
    for op_name in ("spcc", "spfc"):
        d_dexp_s = workspace.create_document(f"r26_dexp_s_{op_name}.fits", plate.copy(), header=dict(hdr))
        d_dexp_r = workspace.create_document(f"r26_dexp_r_{op_name}.fits", plate.copy(), header=dict(hdr))
        try:
            assert client.post(
                f"/api/documents/{d_dexp_s.id}/header",
                json={"set_keys": {"CRPIX1": f"{float(hdr['CRPIX1']):.2f}D+00"}, "delete_keys": []},
            ).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_dexp_s.id, "op": op_name, "params": {}}).status_code == 200
            expected_dexp = workspace.get_doc(d_dexp_s.id).data.copy()
            rec_dexp = client.get(f"/api/documents/{d_dexp_s.id}/recipe").json()["steps"]
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_dexp_r.id, "steps": rec_dexp}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_dexp_r.id).data, expected_dexp, atol=1e-5)
            cli_dexp, _ = execute_recipe(plate.copy(), rec_dexp, header=dict(hdr))
            np.testing.assert_allclose(cli_dexp, expected_dexp, atol=1e-5)
        finally:
            workspace.delete_doc(d_dexp_s.id)
            workspace.delete_doc(d_dexp_r.id)

    # 57. R26-P0-03: Equivalent celestial projection (LONPOLE=0 with negated diagonal CD) produces identical SPCC & SPFC outputs to LONPOLE=180
    hdr_lp180 = {**dict(hdr), "LONPOLE": "180.0"}
    hdr_lp0 = {
        **dict(hdr),
        "LONPOLE": "0.0",
        "CD1_1": f"{-float(hdr['CD1_1']):.10e}",
        "CD1_2": f"{-float(hdr['CD1_2']):.10e}",
        "CD2_1": f"{-float(hdr['CD2_1']):.10e}",
        "CD2_2": f"{-float(hdr['CD2_2']):.10e}",
    }
    for op_name in ("spcc", "spfc"):
        d_lp180 = workspace.create_document(f"r26_lp180_{op_name}.fits", plate.copy(), header=dict(hdr_lp180))
        d_lp0 = workspace.create_document(f"r26_lp0_{op_name}.fits", plate.copy(), header=dict(hdr_lp0))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_lp180.id, "op": op_name, "params": {}}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_lp0.id, "op": op_name, "params": {}}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_lp0.id).data, workspace.get_doc(d_lp180.id).data, atol=1e-5)
        finally:
            workspace.delete_doc(d_lp180.id)
            workspace.delete_doc(d_lp0.id)

    # 58. R26-P1-03 & R26-P1-04: Recipe WCSNAME scrubbing for dotted-alnum emails, IPv4 literal emails, spaced paths (ASCII & CJK), and .astrolab paths
    d_r26_priv = workspace.create_document("r26_priv_wcsname.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r26_priv.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        for bad_val, forbids in (
            ("Contact alice@example.org.M42", ("example.org", "alice@")),
            ("alice@[192.0.2.1]", ("192.0.2.1", "alice@")),
            ("obs/Alice Smith/M42.fits", ("Alice Smith", "obs/")),
            ("raw/alice/M42.astrolab", ("raw/alice",)),
            ("raw/田中 太郎/M42.fits", ("田中 太郎", "raw/")),
        ):
            assert client.post(
                f"/api/documents/{d_r26_priv.id}/header",
                json={"set_keys": {"CRPIX1": "143.5", "WCSNAME": bad_val}, "delete_keys": []},
            ).status_code == 200
            rec_priv = json.dumps(client.get(f"/api/documents/{d_r26_priv.id}/recipe").json()["steps"], ensure_ascii=False)
            for fb in forbids:
                assert fb not in rec_priv, f"Leaked {fb!r} for WCSNAME={bad_val!r} in recipe"
    finally:
        workspace.delete_doc(d_r26_priv.id)

    # 59. R27-P0-01: Two real 3-HDU FITS files with IDENTICAL primary headers & pixels but DIFFERENT DET2IM binary payloads (+20 vs 0 px) NEVER accept each other's recipe anchor across API, batch, CLI, and project reload
    from backend.engine.io_handler import load_image_bytes

    def _build_3hdu_orion(dx_offset: float) -> bytes:
        ph = astropy_fits.Header()
        for k, v in hdr_180.items():
            if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                ph[k] = str(v)
            elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                ph[k] = float(v)
        ph["D2IMDIS1"] = "Lookup"
        ph["D2IMDIS2"] = "Lookup"
        ph["D2IM1.EXTVER"] = 1
        ph["D2IM2.EXTVER"] = 2
        h0 = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph)
        h1 = astropy_fits.ImageHDU(np.full((2, 2), dx_offset, dtype=np.float32), name="D2IMARR", ver=1)
        h2 = astropy_fits.ImageHDU(np.zeros((2, 2), dtype=np.float32), name="D2IMARR", ver=2)
        b = io.BytesIO()
        astropy_fits.HDUList([h0, h1, h2]).writeto(b)
        return b.getvalue()

    raw_d2_p20 = _build_3hdu_orion(20.0)
    raw_d2_0 = _build_3hdu_orion(0.0)
    up_20 = client.post("/api/documents/upload", files={"file": ("orion_d2_20.fits", raw_d2_p20, "application/fits")})
    up_20_dup = client.post("/api/documents/upload", files={"file": ("orion_d2_20_dup.fits", raw_d2_p20, "application/fits")})
    up_0_api = client.post("/api/documents/upload", files={"file": ("orion_d2_0_api.fits", raw_d2_0, "application/fits")})
    up_0_bat = client.post("/api/documents/upload", files={"file": ("orion_d2_0_bat.fits", raw_d2_0, "application/fits")})
    up_0_ref = client.post("/api/documents/upload", files={"file": ("orion_d2_0_ref.fits", raw_d2_0, "application/fits")})
    assert all(r.status_code == 200 for r in (up_20, up_20_dup, up_0_api, up_0_bat, up_0_ref))
    id_20, id_20_dup, id_0_api, id_0_bat, id_0_ref = [r.json()["document"]["id"] for r in (up_20, up_20_dup, up_0_api, up_0_bat, up_0_ref)]
    try:
        assert client.post("/api/processes/run", json={"doc_id": id_20, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{id_20}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": id_20, "op": "spfc", "params": {}}).status_code == 200
        expected_d2_20 = workspace.get_doc(id_20).data.copy()
        rec_d2_real = client.get(f"/api/documents/{id_20}/recipe").json()["steps"]
        # Same +20 3-HDU FITS replays identically (140.5)
        assert client.post("/api/processes/recipe/run", json={"doc_id": id_20_dup, "steps": rec_d2_real}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(id_20_dup).data, expected_d2_20, atol=1e-5)
        # Different 0-offset 3-HDU FITS rejects +20 anchor across API, batch, & CLI!
        assert client.post("/api/processes/run", json={"doc_id": id_0_ref, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": id_0_ref, "op": "spfc", "params": {}}).status_code == 200
        expected_d2_0_own = workspace.get_doc(id_0_ref).data.copy()
        assert client.post("/api/processes/recipe/run", json={"doc_id": id_0_api, "steps": rec_d2_real}).status_code == 200
        assert workspace.get_doc(id_0_api).summary()["has_wcs"] is False
        np.testing.assert_allclose(workspace.get_doc(id_0_api).data, expected_d2_0_own, atol=1e-5)
        assert client.post("/api/batch/apply", json={"doc_ids": [id_0_bat], "steps": rec_d2_real}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(id_0_bat).data, expected_d2_0_own, atol=1e-5)
        cli_d2_arr, cli_d2_hdr = load_image_bytes("orion_d2_0.fits", raw_d2_0)
        cli_d2_out, _ = execute_recipe(cli_d2_arr, rec_d2_real, header=cli_d2_hdr)
        np.testing.assert_allclose(cli_d2_out, expected_d2_0_own, atol=1e-5)
    finally:
        for tid in (id_20, id_20_dup, id_0_api, id_0_bat, id_0_ref):
            workspace.delete_doc(tid)

    # 60. R27-P0-02: Unsolved -> crop 20 -> assign 140.5 -> crop 10 -> delete all WCS cards -> export & replay keeps WCS deleted (never resurrecting 130.5) across API, batch, & CLI
    crop10_after20 = {"crop_x": 10.0 / 300.0, "crop_y": 0.0, "crop_w": 290.0 / 300.0, "crop_h": 1.0}
    d_r27_2s = workspace.create_document("r27_p02_src.fits", plate.copy(), header={})
    d_r27_2a = workspace.create_document("r27_p02_api.fits", plate.copy(), header={})
    d_r27_2b = workspace.create_document("r27_p02_bat.fits", plate.copy(), header={})
    d_r27_2ref = workspace.create_document("r27_p02_ref.fits", plate.copy(), header={})
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r27_2s.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r27_2s.id}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r27_2s.id, "op": "geometry", "params": dict(crop10_after20)}).status_code == 200
        del_all_27 = list(workspace.get_doc(d_r27_2s.id).header.keys())
        assert client.post(f"/api/documents/{d_r27_2s.id}/header", json={"set_keys": {}, "delete_keys": del_all_27}).status_code == 200
        rec_r27_2 = client.get(f"/api/documents/{d_r27_2s.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r27_2a.id, "steps": rec_r27_2}).status_code == 200
        assert workspace.get_doc(d_r27_2a.id).summary()["has_wcs"] is False
        assert "CRPIX1" not in workspace.get_doc(d_r27_2a.id).header
        assert client.post("/api/processes/run", json={"doc_id": d_r27_2a.id, "op": "spfc", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r27_2ref.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r27_2ref.id, "op": "geometry", "params": dict(crop10_after20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_r27_2ref.id, "op": "spfc", "params": {}}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r27_2a.id).data, workspace.get_doc(d_r27_2ref.id).data, atol=1e-5)
        assert client.post("/api/batch/apply", json={"doc_ids": [d_r27_2b.id], "steps": rec_r27_2}).status_code == 200
        assert workspace.get_doc(d_r27_2b.id).summary()["has_wcs"] is False
        cli_27_hdr: dict[str, Any] = {}
        execute_recipe(plate.copy(), rec_r27_2, header=cli_27_hdr)
        assert "CRPIX1" not in cli_27_hdr
    finally:
        for d_tmp in (d_r27_2s, d_r27_2a, d_r27_2b, d_r27_2ref):
            workspace.delete_doc(d_tmp.id)

    # 61. R27-P0-03: Fine-scale TAN (CD=-1e-9 deg/px, CRVAL1=180.0 vs 180.00000001 -> 10 px shift) rejects anchor across API, batch, & CLI
    fine_h1 = {
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
        "CRPIX1": 180.5, "CRPIX2": 120.5, "CRVAL1": 180.0, "CRVAL2": 0.0,
        "CD1_1": -1e-9, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 1e-9,
    }
    fine_h2 = {**fine_h1, "CRVAL1": 180.00000001}
    d_f1 = workspace.create_document("r27_fine1.fits", plate.copy(), header=dict(fine_h1))
    d_f2_api = workspace.create_document("r27_fine2_api.fits", plate.copy(), header=dict(fine_h2))
    d_f2_bat = workspace.create_document("r27_fine2_bat.fits", plate.copy(), header=dict(fine_h2))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_f1.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_f1.id}/header", json={"set_keys": {"CRPIX1": "140.5"}, "delete_keys": []}).status_code == 200
        rec_fine = client.get(f"/api/documents/{d_f1.id}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_f2_api.id, "steps": rec_fine}).status_code == 200
        assert abs(float(workspace.get_doc(d_f2_api.id).header["CRPIX1"]) - 160.5) < 1e-6
        assert float(workspace.get_doc(d_f2_api.id).header["CRVAL1"]) == 180.00000001
        assert client.post("/api/batch/apply", json={"doc_ids": [d_f2_bat.id], "steps": rec_fine}).status_code == 200
        assert abs(float(workspace.get_doc(d_f2_bat.id).header["CRPIX1"]) - 160.5) < 1e-6
        cli_f2 = dict(fine_h2)
        execute_recipe(plate.copy(), rec_fine, header=cli_f2)
        assert abs(float(cli_f2["CRPIX1"]) - 160.5) < 1e-6
        assert float(cli_f2["CRVAL1"]) == 180.00000001
    finally:
        for d_tmp in (d_f1, d_f2_api, d_f2_bat):
            workspace.delete_doc(d_tmp.id)

    # 62. R27-P1-03 & R27-P1-04: Lowercase ipv6 literal & apostrophe/parenthesis relative paths stripped from exported recipe WCSNAME
    d_r27_priv = workspace.create_document("r27_priv_wcsname.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r27_priv.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        for bad_val, forbids in (
            ("alice@[ipv6:2001:db8::1]", ("2001:db8", "alice@")),
            ("obs/Alice O'Neil/M42.fits", ("Alice O'Neil", "obs/")),
            ("raw/alice/M42 (L).fits", ("raw/alice",)),
        ):
            assert client.post(
                f"/api/documents/{d_r27_priv.id}/header",
                json={"set_keys": {"CRPIX1": "143.5", "WCSNAME": bad_val}, "delete_keys": []},
            ).status_code == 200
            rec_p27 = json.dumps(client.get(f"/api/documents/{d_r27_priv.id}/recipe").json()["steps"], ensure_ascii=False)
            for fb in forbids:
                assert fb not in rec_p27, f"Leaked {fb!r} for WCSNAME={bad_val!r} in recipe"
    finally:
        workspace.delete_doc(d_r27_priv.id)

    # 63. R28-P0-01 & R28-P0-02: Primary -TAB WCS (with RA coordinate offset) AND auxiliary BinTable TZERO2=0 vs TZERO2=20 NEVER accept foreign recipe anchors across API, batch, & CLI
    def _build_tab_orion(ra_offset_deg: float = 0.0, tzero2: float = 0.0, with_alt_tan: bool = False) -> bytes:
        ph = astropy_fits.Header()
        ph["CTYPE1"] = "RA---TAB"
        ph["CTYPE2"] = "DEC--TAB"
        ph["CUNIT1"] = "deg"
        ph["CUNIT2"] = "deg"
        ph["PS1_0"] = "WCS-TAB"
        ph["PS1_1"] = "COORDS"
        ph["PS2_0"] = "WCS-TAB"
        ph["PS2_1"] = "COORDS"
        ph["PV1_3"] = 1
        ph["PV2_3"] = 2
        if with_alt_tan:
            ph["CTYPE1A"] = "RA---TAN"
            ph["CTYPE2A"] = "DEC--TAN"
            ph["CRVAL1A"] = float(hdr_180["CRVAL1"])
            ph["CRVAL2A"] = float(hdr_180["CRVAL2"])
            ph["CRPIX1A"] = float(hdr_180["CRPIX1"])
            ph["CRPIX2A"] = float(hdr_180["CRPIX2"])
            ph["CD1_1A"] = float(hdr_180["CD1_1"])
            ph["CD2_2A"] = float(hdr_180["CD2_2"])
        h0 = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph)
        coords = np.zeros((1, 2, 2, 2), dtype=np.float64)
        coords[0, :, :, 0] = np.array([[83.0, 84.0], [83.0, 84.0]]) + ra_offset_deg
        coords[0, :, :, 1] = np.array([[-6.0, -6.0], [-5.0, -5.0]])
        idx_col = np.array([[1.0, 320.0]], dtype=np.float64)
        c1 = astropy_fits.Column(name="COORDS", format="8D", dim="(2,2,2)", array=coords)
        c2 = astropy_fits.Column(name="INDEX1", format="2D", dim="(2)", array=idx_col)
        h_tab = astropy_fits.BinTableHDU.from_columns([c1, c2], name="WCS-TAB")
        if tzero2 != 0.0:
            h_tab.header["TZERO2"] = tzero2
        else:
            h_tab.header["TZERO2"] = 0.0
        b = io.BytesIO()
        astropy_fits.HDUList([h0, h_tab]).writeto(b)
        return b.getvalue()

    for case_tag, raw_a, raw_b in (
        ("tab_ra", _build_tab_orion(ra_offset_deg=0.01), _build_tab_orion(ra_offset_deg=0.0)),
        ("tab_tzero", _build_tab_orion(tzero2=0.0, with_alt_tan=True), _build_tab_orion(tzero2=20.0, with_alt_tan=True)),
    ):
        u_s = client.post("/api/documents/upload", files={"file": (f"{case_tag}_s.fits", raw_a, "application/fits")})
        u_same = client.post("/api/documents/upload", files={"file": (f"{case_tag}_same.fits", raw_a, "application/fits")})
        u_diff = client.post("/api/documents/upload", files={"file": (f"{case_tag}_diff.fits", raw_b, "application/fits")})
        u_ref = client.post("/api/documents/upload", files={"file": (f"{case_tag}_ref.fits", raw_b, "application/fits")})
        assert all(r.status_code == 200 for r in (u_s, u_same, u_diff, u_ref))
        ids_t = [r.json()["document"]["id"] for r in (u_s, u_same, u_diff, u_ref)]
        try:
            assert workspace.get_doc(ids_t[0]).initial_has_wcs is True
            assert client.post("/api/processes/run", json={"doc_id": ids_t[0], "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{ids_t[0]}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": ids_t[0], "op": "spfc", "params": {}}).status_code == 200
            exp_same = workspace.get_doc(ids_t[0]).data.copy()
            rec_tab = client.get(f"/api/documents/{ids_t[0]}/recipe").json()["steps"]
            assert client.post("/api/processes/recipe/run", json={"doc_id": ids_t[1], "steps": rec_tab}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(ids_t[1]).data, exp_same, atol=1e-5)
            assert client.post("/api/processes/run", json={"doc_id": ids_t[3], "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": ids_t[3], "op": "spfc", "params": {}}).status_code == 200
            exp_diff = workspace.get_doc(ids_t[3]).data.copy()
            assert client.post("/api/processes/recipe/run", json={"doc_id": ids_t[2], "steps": rec_tab}).status_code == 200
            assert workspace.get_doc(ids_t[2]).summary()["has_wcs"] is False
            np.testing.assert_allclose(workspace.get_doc(ids_t[2]).data, exp_diff, atol=1e-5)
            cli_ta, cli_th = load_image_bytes(f"{case_tag}_b.fits", raw_b)
            cli_tout, _ = execute_recipe(cli_ta, rec_tab, header=cli_th)
            np.testing.assert_allclose(cli_tout, exp_diff, atol=1e-5)
        finally:
            for tid in ids_t:
                workspace.delete_doc(tid)

    # 64. R28-P0-03: Partial WCS deletion (deleting 10 celestial cards while retaining PIXSCALE=60 or EQUINOX=2000) keeps celestial cards deleted on replay across API, batch, & CLI
    for keep_k, keep_v in (("PIXSCALE", "60"), ("EQUINOX", "2000")):
        d_p28s = workspace.create_document(f"r28_part_src_{keep_k}.fits", plate.copy(), header={})
        d_p28a = workspace.create_document(f"r28_part_api_{keep_k}.fits", plate.copy(), header={})
        d_p28b = workspace.create_document(f"r28_part_bat_{keep_k}.fits", plate.copy(), header={})
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_p28s.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(
                f"/api/documents/{d_p28s.id}/header",
                json={"set_keys": {**crop_wcs_set, keep_k: keep_v}, "delete_keys": []},
            ).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_p28s.id, "op": "geometry", "params": dict(crop10_after20)}).status_code == 200
            cel_del = [k for k in workspace.get_doc(d_p28s.id).header if k != keep_k]
            assert client.post(f"/api/documents/{d_p28s.id}/header", json={"set_keys": {}, "delete_keys": cel_del}).status_code == 200
            rec_part = client.get(f"/api/documents/{d_p28s.id}/recipe").json()["steps"]
            assert client.post("/api/processes/recipe/run", json={"doc_id": d_p28a.id, "steps": rec_part}).status_code == 200
            assert workspace.get_doc(d_p28a.id).summary()["has_wcs"] is False
            assert "CRPIX1" not in workspace.get_doc(d_p28a.id).header and keep_k in workspace.get_doc(d_p28a.id).header
            assert client.post("/api/batch/apply", json={"doc_ids": [d_p28b.id], "steps": rec_part}).status_code == 200
            assert workspace.get_doc(d_p28b.id).summary()["has_wcs"] is False
            assert "CRPIX1" not in workspace.get_doc(d_p28b.id).header
            cli_ph: dict[str, Any] = {}
            execute_recipe(plate.copy(), rec_part, header=cli_ph)
            assert "CRPIX1" not in cli_ph and keep_k in cli_ph
        finally:
            for d_tmp in (d_p28s, d_p28a, d_p28b):
                workspace.delete_doc(d_tmp.id)

    # 65. R28-P1-03 & R28-P1-04: Recipe WCSNAME scrubbing for adjacent tags, brackets, commas, atext emails (!, ?), and percent-encoded decomposed Unicode domains
    d_r28_priv = workspace.create_document("r28_priv_wcsname.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r28_priv.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        for bad_val, forbids in (
            ("raw/alice/M42(L).fits", ("raw/alice",)),
            ("raw/alice/M42 (L)_001.fits", ("raw/alice",)),
            ("raw/alice/M42 [L].fits", ("raw/alice",)),
            ("observations/Smith, Jane/M42.fits", ("Smith, Jane", "observations/")),
            ("alice!@example.org", ("example.org", "alice!")),
            ("alice?@example.org", ("example.org", "alice?")),
            ("alice%40cafe%CC%81.fr", ("cafe", "alice%40", "alice@")),
        ):
            assert client.post(
                f"/api/documents/{d_r28_priv.id}/header",
                json={"set_keys": {"CRPIX1": "143.5", "WCSNAME": bad_val}, "delete_keys": []},
            ).status_code == 200
            rec_p28 = json.dumps(client.get(f"/api/documents/{d_r28_priv.id}/recipe").json()["steps"], ensure_ascii=False)
            for fb in forbids:
                assert fb not in rec_p28, f"Leaked {fb!r} for WCSNAME={bad_val!r} in recipe"
    finally:
        workspace.delete_doc(d_r28_priv.id)

    # 66. R29-P0-01: Variable-length PD()/QD() FITS BinTable heap payloads produce distinct auxiliary hashes and strictly reject foreign recipe anchors
    for vlf_fmt in ("PD()", "QD()"):
        def _build_vlf_tab(idx_vec: list[float], fmt_code: str = vlf_fmt) -> bytes:
            ph = astropy_fits.Header()
            ph["CTYPE1"] = "RA---TAB"
            ph["CTYPE2"] = "DEC--TAB"
            ph["CUNIT1"] = "deg"
            ph["CUNIT2"] = "deg"
            ph["PS1_0"] = "WCS-TAB"
            ph["PS1_1"] = "COORDS"
            ph["PS1_2"] = "INDEX1"
            ph["PS2_0"] = "WCS-TAB"
            ph["PS2_1"] = "COORDS"
            ph["PV1_3"] = 1
            ph["PV2_3"] = 2
            h0 = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph)
            coords = np.zeros((1, 2, 2, 2), dtype=np.float64)
            coords[0, :, :, 0] = np.array([[83.0, 84.0], [83.0, 84.0]])
            coords[0, :, :, 1] = np.array([[-6.0, -6.0], [-5.0, -5.0]])
            c1 = astropy_fits.Column(name="COORDS", format="8D", dim="(2,2,2)", array=coords)
            v_arr = np.empty(1, dtype=object)
            v_arr[0] = np.array(idx_vec, dtype=np.float64)
            c2 = astropy_fits.Column(name="INDEX1", format=fmt_code, array=v_arr)
            h_tab = astropy_fits.BinTableHDU.from_columns([c1, c2], name="WCS-TAB")
            b = io.BytesIO()
            astropy_fits.HDUList([h0, h_tab]).writeto(b)
            return b.getvalue()

        raw_v1 = _build_vlf_tab([1.0, 320.0])
        raw_v2 = _build_vlf_tab([21.0, 340.0])
        _, hv1 = load_image_bytes("v1.fits", raw_v1)
        _, hv2 = load_image_bytes("v2.fits", raw_v2)
        assert hv1["_WCS_AUX_HDU_HASH"] != hv2["_WCS_AUX_HDU_HASH"]
        uv1 = client.post("/api/documents/upload", files={"file": (f"vlf1_{vlf_fmt[:2]}.fits", raw_v1, "application/fits")})
        uv2 = client.post("/api/documents/upload", files={"file": (f"vlf2_{vlf_fmt[:2]}.fits", raw_v2, "application/fits")})
        uv_ref = client.post("/api/documents/upload", files={"file": (f"vlfref_{vlf_fmt[:2]}.fits", raw_v2, "application/fits")})
        id_v1, id_v2, id_vr = [r.json()["document"]["id"] for r in (uv1, uv2, uv_ref)]
        try:
            assert client.post("/api/processes/run", json={"doc_id": id_v1, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post(f"/api/documents/{id_v1}/header", json={"set_keys": crop_wcs_set, "delete_keys": []}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": id_v1, "op": "spfc", "params": {}}).status_code == 200
            rec_v = client.get(f"/api/documents/{id_v1}/recipe").json()["steps"]
            assert client.post("/api/processes/run", json={"doc_id": id_vr, "op": "geometry", "params": dict(crop20)}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": id_vr, "op": "spfc", "params": {}}).status_code == 200
            assert client.post("/api/processes/recipe/run", json={"doc_id": id_v2, "steps": rec_v}).status_code == 200
            assert workspace.get_doc(id_v2).summary()["has_wcs"] is False
            np.testing.assert_allclose(workspace.get_doc(id_v2).data, workspace.get_doc(id_vr).data, atol=1e-5)
        finally:
            for tid in (id_v1, id_v2, id_vr):
                workspace.delete_doc(tid)

    # 67. R29-P0-02: Unreferenced auxiliary extensions named WCSDVARR/WCS-TAB/D2IMARR/DET2IM on a plain TAN FITS NEVER destroy valid TAN WCS on crop + SPFC
    d_tan_ctrl = workspace.create_document("r29_tan_ctrl.fits", plate.copy(), header=dict(hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_tan_ctrl.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_tan_ctrl.id, "op": "spfc", "params": {}}).status_code == 200
        expected_tan_ctrl = workspace.get_doc(d_tan_ctrl.id).data.copy()
        for ext_name in ("WCSDVARR", "WCS-TAB", "D2IMARR", "DET2IM"):
            ph_u = astropy_fits.Header()
            for k, v in hdr.items():
                if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                    ph_u[k] = str(v)
                elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                    ph_u[k] = float(v)
            b_u = io.BytesIO()
            astropy_fits.HDUList([
                astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_u),
                astropy_fits.ImageHDU(np.zeros((24, 32), dtype=np.float32), name=ext_name),
            ]).writeto(b_u)
            up_u = client.post("/api/documents/upload", files={"file": (f"unref_{ext_name}.fits", b_u.getvalue(), "application/fits")})
            assert up_u.status_code == 200
            id_u = up_u.json()["document"]["id"]
            try:
                assert "_WCS_AUX_HDU_HASH" not in workspace.get_doc(id_u).header
                assert client.post("/api/processes/run", json={"doc_id": id_u, "op": "geometry", "params": dict(crop20)}).status_code == 200
                assert abs(float(workspace.get_doc(id_u).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
                assert client.post("/api/processes/run", json={"doc_id": id_u, "op": "spfc", "params": {}}).status_code == 200
                np.testing.assert_allclose(workspace.get_doc(id_u).data, expected_tan_ctrl, atol=1e-5)
            finally:
                workspace.delete_doc(id_u)
    finally:
        workspace.delete_doc(d_tan_ctrl.id)

    # 68. R29-P0-03: Origin CRPIX edit on a CPDIS lookup-table FITS -> invert -> crop 20 -> export & replay preserves active CPDIS lookups across invert so post-crop WCS stays discarded across API, batch, & CLI
    cpdis_hdr = {
        **dict(hdr),
        "CPDIS1": "Lookup",
        "CPDIS2": "Lookup",
        "DP1.EXTVER": 1,
        "DP2.EXTVER": 2,
    }
    d_cp_s = workspace.create_document("r29_cpdis_src.fits", plate.copy(), header=dict(cpdis_hdr))
    d_cp_a = workspace.create_document("r29_cpdis_api.fits", plate.copy(), header=dict(cpdis_hdr))
    d_cp_b = workspace.create_document("r29_cpdis_bat.fits", plate.copy(), header=dict(cpdis_hdr))
    try:
        assert client.post(
            f"/api/documents/{d_cp_s.id}/header",
            json={"set_keys": {"CRPIX1": f"{float(hdr['CRPIX1']) + 1.0:.2f}"}, "delete_keys": []},
        ).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_cp_s.id, "op": "invert", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_cp_s.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert workspace.get_doc(d_cp_s.id).summary()["has_wcs"] is False
        rec_cp = client.get(f"/api/documents/{d_cp_s.id}/recipe").json()["steps"]
        assert "CPDIS1" not in json.dumps(rec_cp)
        assert rec_cp[0]["wcs_anchor"].get("preserve_lookup_cards") is True
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_cp_a.id, "steps": rec_cp}).status_code == 200
        assert workspace.get_doc(d_cp_a.id).summary()["has_wcs"] is False
        assert "CRPIX1" not in workspace.get_doc(d_cp_a.id).header
        assert client.post("/api/batch/apply", json={"doc_ids": [d_cp_b.id], "steps": rec_cp}).status_code == 200
        assert workspace.get_doc(d_cp_b.id).summary()["has_wcs"] is False
        cli_cp_hdr = dict(cpdis_hdr)
        execute_recipe(plate.copy(), rec_cp, header=cli_cp_hdr)
        assert "CRPIX1" not in cli_cp_hdr
    finally:
        for d_tmp in (d_cp_s, d_cp_a, d_cp_b):
            workspace.delete_doc(d_tmp.id)

    # 69. R29-P1-02 & R29-P1-03: Recipe WCSNAME scrubbing for adjacent/filename commas, ISO-8601 dir timestamps, and trailing-apostrophe emails (raw & percent-encoded)
    d_r29_priv = workspace.create_document("r29_priv_wcsname.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r29_priv.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        for bad_val, forbids in (
            ("observations/Smith,Jane/M42.fits", ("Smith,Jane", "observations/")),
            ("raw/alice/M42, L.fits", ("raw/alice",)),
            ("raw/alice/2026-02-01T00:23:00Z/M42.fits", ("raw/alice", "2026-02-01T00:23:00Z")),
            ("alice'@example.org", ("example.org", "alice'")),
            ("alice%27%40example.org", ("example.org", "alice%27", "alice'")),
        ):
            assert client.post(
                f"/api/documents/{d_r29_priv.id}/header",
                json={"set_keys": {"CRPIX1": "143.5", "WCSNAME": bad_val}, "delete_keys": []},
            ).status_code == 200
            rec_p29 = json.dumps(client.get(f"/api/documents/{d_r29_priv.id}/recipe").json()["steps"], ensure_ascii=False)
            for fb in forbids:
                assert fb not in rec_p29, f"Leaked {fb!r} for WCSNAME={bad_val!r} in recipe"
    finally:
        workspace.delete_doc(d_r29_priv.id)

    # 70. R30-P0-01 & R30-P0-02: Deleting only CPERR1 on a WCSDVARR/CPDIS FITS still preserves active CPDIS across invert->crop20 replay (API/batch/CLI/project), while deleting ALL physical CPDIS/DP/CPERR cards drops synthetic _WCS_AUX_HDU_HASH so crop20+SPFC matches clean TAN
    def _build_wcsdvarr_orion() -> bytes:
        ph = astropy_fits.Header()
        for k, v in hdr.items():
            if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                ph[k] = str(v)
            elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                ph[k] = float(v)
        ph["CPDIS1"] = "Lookup"
        ph["CPDIS2"] = "Lookup"
        ph["CPERR1"] = 0.01
        ph["DP1.EXTVER"] = 1
        ph["DP2.EXTVER"] = 2
        ph["DP1.NAXES"] = 2
        ph["DP2.NAXES"] = 2
        ph["DP1.AXIS.1"] = 1
        ph["DP1.AXIS.2"] = 2
        ph["DP2.AXIS.1"] = 1
        ph["DP2.AXIS.2"] = 2
        h0 = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph)
        h1 = astropy_fits.ImageHDU(np.full((2, 2), 20.0, dtype=np.float32), name="WCSDVARR", ver=1)
        h2 = astropy_fits.ImageHDU(np.zeros((2, 2), dtype=np.float32), name="WCSDVARR", ver=2)
        b = io.BytesIO()
        astropy_fits.HDUList([h0, h1, h2]).writeto(b)
        return b.getvalue()

    raw_dv = _build_wcsdvarr_orion()
    u_dv_s = client.post("/api/documents/upload", files={"file": ("dv_src.fits", raw_dv, "application/fits")})
    u_dv_a = client.post("/api/documents/upload", files={"file": ("dv_api.fits", raw_dv, "application/fits")})
    u_dv_b = client.post("/api/documents/upload", files={"file": ("dv_bat.fits", raw_dv, "application/fits")})
    u_dv_clean = client.post("/api/documents/upload", files={"file": ("dv_clean.fits", raw_dv, "application/fits")})
    d_dv_ctrl = workspace.create_document("r30_tan_ctrl.fits", plate.copy(), header=dict(hdr))
    id_dvs, id_dva, id_dvb, id_dvc = [r.json()["document"]["id"] for r in (u_dv_s, u_dv_a, u_dv_b, u_dv_clean)]
    try:
        # R30-P0-01: Delete only CPERR1 -> invert -> crop 20 -> export & replay discards post-crop WCS across API, batch, & CLI
        assert client.post(f"/api/documents/{id_dvs}/header", json={"set_keys": {}, "delete_keys": ["CPERR1"]}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": id_dvs, "op": "invert", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": id_dvs, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert workspace.get_doc(id_dvs).summary()["has_wcs"] is False
        rec_dv = client.get(f"/api/documents/{id_dvs}/recipe").json()["steps"]
        assert rec_dv[0]["wcs_anchor"].get("preserve_lookup_cards") is True
        assert client.post("/api/processes/recipe/run", json={"doc_id": id_dva, "steps": rec_dv}).status_code == 200
        assert workspace.get_doc(id_dva).summary()["has_wcs"] is False
        assert "CRPIX1" not in workspace.get_doc(id_dva).header
        assert client.post("/api/batch/apply", json={"doc_ids": [id_dvb], "steps": rec_dv}).status_code == 200
        assert workspace.get_doc(id_dvb).summary()["has_wcs"] is False
        cli_dv_a, cli_dv_h = load_image_bytes("dv_cli.fits", raw_dv)
        execute_recipe(cli_dv_a, rec_dv, header=cli_dv_h)
        assert "CRPIX1" not in cli_dv_h

        # R30-P0-02: Delete ALL 11 physical CPDIS/DP/CPERR cards -> _WCS_AUX_HDU_HASH auto-dropped -> crop 20 + SPFC matches clean TAN control!
        phys_del = [k for k in workspace.get_doc(id_dvc).header if k.startswith(("CPDIS", "CPERR", "DP1", "DP2"))]
        assert len(phys_del) == 11
        assert client.post(f"/api/documents/{id_dvc}/header", json={"set_keys": {}, "delete_keys": phys_del}).status_code == 200
        assert "_WCS_AUX_HDU_HASH" not in workspace.get_doc(id_dvc).header
        assert client.post("/api/processes/run", json={"doc_id": id_dvc, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert abs(float(workspace.get_doc(id_dvc).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
        assert client.post("/api/processes/run", json={"doc_id": id_dvc, "op": "spfc", "params": {}}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_dv_ctrl.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post("/api/processes/run", json={"doc_id": d_dv_ctrl.id, "op": "spfc", "params": {}}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(id_dvc).data, workspace.get_doc(d_dv_ctrl.id).data, atol=1e-5)
    finally:
        for tid in (id_dvs, id_dva, id_dvb, id_dvc, d_dv_ctrl.id):
            workspace.delete_doc(tid)

    # 71. R30-P1-02 & R30-P1-03: Recipe WCSNAME scrubbing for 'and'-containing paths & single-quoted emails
    d_r30_priv = workspace.create_document("r30_priv_wcsname.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r30_priv.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        for bad_val, forbids in (
            ("raw/Alice and Bob/M42.fits", ("Alice and Bob", "raw/")),
            ("raw/alice/M42 and M43.fits", ("raw/alice",)),
            ("'alice!@example.org'", ("example.org", "alice!")),
            ("'alice'@example.org'", ("example.org", "alice'")),
        ):
            assert client.post(
                f"/api/documents/{d_r30_priv.id}/header",
                json={"set_keys": {"CRPIX1": "142.5", "WCSNAME": bad_val}, "delete_keys": []},
            ).status_code == 200
            rec_p30 = json.dumps(client.get(f"/api/documents/{d_r30_priv.id}/recipe").json()["steps"], ensure_ascii=False)
            for fb in forbids:
                assert fb not in rec_p30, f"Leaked {fb!r} for WCSNAME={bad_val!r} in recipe"
    finally:
        workspace.delete_doc(d_r30_priv.id)

    # 72. R31-P0-01: Single-HDU TAN FITS with inactive D2IMEXT='N/A' (or stray single-HDU AXISCORR=1 without D2IMARR) preserves all 15 TAN WCS cards after crop 20 and matches clean TAN SPFC to 0.000000
    d_r31_ctrl = workspace.create_document("r31_tan_ctrl.fits", plate.copy(), header=dict(hdr))
    assert client.post("/api/processes/run", json={"doc_id": d_r31_ctrl.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
    assert client.post("/api/processes/run", json={"doc_id": d_r31_ctrl.id, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
    ctrl_r31_data = workspace.get_doc(d_r31_ctrl.id).data.copy()
    try:
        for extra_k, extra_v in (("D2IMEXT", "N/A"), ("AXISCORR", 1)):
            ph_na = astropy_fits.Header()
            for k, v in hdr.items():
                if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                    ph_na[k] = str(v)
                elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                    ph_na[k] = float(v)
            ph_na[extra_k] = extra_v
            b_na = io.BytesIO()
            astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_na).writeto(b_na)
            u_na = client.post("/api/documents/upload", files={"file": (f"single_{extra_k.lower()}.fits", b_na.getvalue(), "application/fits")})
            assert u_na.status_code == 200, u_na.text
            id_na = u_na.json()["document"]["id"]
            try:
                assert client.post("/api/processes/run", json={"doc_id": id_na, "op": "geometry", "params": dict(crop20)}).status_code == 200
                doc_na = workspace.get_doc(id_na)
                assert doc_na.summary()["has_wcs"] is True
                assert abs(float(doc_na.header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
                assert client.post("/api/processes/run", json={"doc_id": id_na, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
                np.testing.assert_allclose(doc_na.data, ctrl_r31_data, atol=1e-6)
            finally:
                workspace.delete_doc(id_na)

        # 73. R31-P0-02: Legacy AXISCORR=1 + D2IMARR(+20) extension binds lookup digest & rejects source-specific CRPIX1=120.5 recipe override on zero-offset AXISCORR=1 and clean TAN targets (across API, batch, CLI, & project reload)
        def _build_axiscorr_orion(offset_val: float) -> bytes:
            ph_ax = astropy_fits.Header()
            for k, v in hdr.items():
                if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                    ph_ax[k] = str(v)
                elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                    ph_ax[k] = float(v)
            ph_ax["AXISCORR"] = 1
            h0 = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_ax)
            h1_hdr = astropy_fits.Header()
            h1_hdr["CRPIX1"] = 1.0
            h1_hdr["CRVAL1"] = 1.0
            h1_hdr["CDELT1"] = 1.0
            h1 = astropy_fits.ImageHDU(np.full((320,), float(offset_val), dtype=np.float32), header=h1_hdr, name="D2IMARR", ver=1)
            b_ax = io.BytesIO()
            astropy_fits.HDUList([h0, h1]).writeto(b_ax)
            return b_ax.getvalue()

        raw_ax20 = _build_axiscorr_orion(20.0)
        raw_ax0 = _build_axiscorr_orion(0.0)
        # (a) Exact Codex repro: crop 20 -> set CRPIX1=120.5 & delete AXISCORR -> export recipe
        # (b) Full post-crop TAN re-solve: crop 20 -> set full 15 TAN cards with CRPIX1=120.5 -> export recipe
        for mode_ax in ("partial_edit", "full_tan_override"):
            u_ax_s = client.post("/api/documents/upload", files={"file": ("ax20_src.fits", raw_ax20, "application/fits")})
            u_ax_same = client.post("/api/documents/upload", files={"file": ("ax20_same.fits", raw_ax20, "application/fits")})
            u_ax_zero = client.post("/api/documents/upload", files={"file": ("ax0_zero.fits", raw_ax0, "application/fits")})
            d_ax_clean_a = workspace.create_document("ax_clean_api.fits", plate.copy(), header=dict(hdr))
            d_ax_clean_b = workspace.create_document("ax_clean_bat.fits", plate.copy(), header=dict(hdr))
            id_axs, id_ax_same, id_ax_zero = [r.json()["document"]["id"] for r in (u_ax_s, u_ax_same, u_ax_zero)]
            try:
                assert client.post("/api/processes/run", json={"doc_id": id_axs, "op": "geometry", "params": dict(crop20)}).status_code == 200
                assert workspace.get_doc(id_axs).summary()["has_wcs"] is False
                if mode_ax == "partial_edit":
                    set_kv = {"CRPIX1": "120.5"}
                else:
                    set_kv = {k: str(v) for k, v in hdr.items() if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE")}
                    set_kv["CRPIX1"] = "120.5"
                assert client.post(f"/api/documents/{id_axs}/header", json={"set_keys": set_kv, "delete_keys": ["AXISCORR"]}).status_code == 200
                rec_ax = client.get(f"/api/documents/{id_axs}/recipe").json()["steps"]
                # Replay on zero-offset AXISCORR=1 must NEVER inherit 120.5
                assert client.post("/api/processes/recipe/run", json={"doc_id": id_ax_zero, "steps": rec_ax}).status_code == 200
                assert workspace.get_doc(id_ax_zero).header.get("CRPIX1") != 120.5
                assert workspace.get_doc(id_ax_zero).summary()["has_wcs"] is False
                # Replay on clean TAN target via API, batch, and CLI must keep CRPIX1=140.5 and 0.000000 SPFC error
                assert client.post("/api/processes/recipe/run", json={"doc_id": d_ax_clean_a.id, "steps": rec_ax}).status_code == 200
                assert abs(float(workspace.get_doc(d_ax_clean_a.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
                assert client.post("/api/processes/run", json={"doc_id": d_ax_clean_a.id, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
                np.testing.assert_allclose(workspace.get_doc(d_ax_clean_a.id).data, ctrl_r31_data, atol=1e-6)
                assert client.post("/api/batch/apply", json={"doc_ids": [d_ax_clean_b.id], "steps": rec_ax}).status_code == 200
                assert abs(float(workspace.get_doc(d_ax_clean_b.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
                cli_ax_h = dict(hdr)
                execute_recipe(plate.copy(), rec_ax, header=cli_ax_h)
                assert abs(float(cli_ax_h["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
                # On full_tan_override, replaying on the identical +20 source DOES apply its accurate 120.5 solution!
                if mode_ax == "full_tan_override":
                    assert client.post("/api/processes/recipe/run", json={"doc_id": id_ax_same, "steps": rec_ax}).status_code == 200
                    assert abs(float(workspace.get_doc(id_ax_same).header["CRPIX1"]) - 120.5) < 1e-3
            finally:
                for tid in (id_axs, id_ax_same, id_ax_zero, d_ax_clean_a.id, d_ax_clean_b.id):
                    workspace.delete_doc(tid)
    finally:
        workspace.delete_doc(d_r31_ctrl.id)

    # 74. R31-P1-03 & R32-P1-03: Recipe WCSNAME scrubbing for multi-word relative paths, .3fr, 'vs' inside filename/dirs, repeated separators ('raw/Alice//M42.fits'), dotted dirs, and backslash relative paths
    d_r31_priv = workspace.create_document("r31_priv_wcsname.fits", plate.copy(), header=dict(hdr_180))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r31_priv.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        for bad_val, forbids in (
            ("raw/Alice/NGC 7000 Ha 300s 1x1 001.fits", ("raw/Alice", "Alice")),
            ("raw/Alice/M42.3fr", ("raw/Alice", "Alice")),
            ("raw/Alice/M42 vs M43.fits", ("raw/Alice", "Alice")),
            ("raw/Alice/Bob.v2/M42.fits", ("raw/Alice", "Alice", "Bob.v2")),
            (r"raw\Alice\M42.fits", ("raw\\Alice", "Alice")),
            ("raw/Alice//M42.fits", ("raw/Alice", "Alice")),
            ("raw/Alice/Ha vs OIII/M42.fits", ("raw/Alice", "Alice", "Ha vs OIII")),
            ("raw/Alice vs Bob/M42.fits", ("raw/Alice", "Alice")),
            ("raw/Alice/M42;Ha.fits", ("raw/Alice", "Alice")),
            ("raw/Alice/M42:Ha.fits", ("raw/Alice", "Alice")),
            ("raw/Alice;Bob/sub/M42.fits", ("raw/Alice", "Alice", "Bob")),
            ("raw/Alice:Bob/sub/M42.fits", ("raw/Alice", "Alice", "Bob")),
            ("raw/Alice/M42; Ha.fits", ("raw/Alice", "Alice")),
            ("raw/Alice/M42: Ha.fits", ("raw/Alice", "Alice")),
            ("raw/Alice; Bob/M42.fits", ("raw/Alice", "Alice")),
            ("raw/Alice: Bob/M42.fits", ("raw/Alice", "Alice")),
        ):
            assert client.post(
                f"/api/documents/{d_r31_priv.id}/header",
                json={"set_keys": {"CRPIX1": "142.5", "WCSNAME": bad_val}, "delete_keys": []},
            ).status_code == 200
            rec_p31 = json.dumps(client.get(f"/api/documents/{d_r31_priv.id}/recipe").json()["steps"], ensure_ascii=False)
            for fb in forbids:
                assert fb not in rec_p31, f"Leaked {fb!r} for WCSNAME={bad_val!r} in recipe"
    finally:
        workspace.delete_doc(d_r31_priv.id)

    # 75. R32-P0-01: AXISCORR=1 with D2IMARR EXTVER=0 (where Astropy reports det2im1=None) MUST preserve all 15 TAN WCS cards after crop 20 and match clean TAN SPFC to 0.000000
    ph_v0 = astropy_fits.Header()
    for k, v in hdr.items():
        if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
            ph_v0[k] = str(v)
        elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
            ph_v0[k] = float(v)
    ph_v0["AXISCORR"] = 1
    h0_v0 = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_v0)
    h1_v0 = astropy_fits.ImageHDU(np.full((320,), 20.0, dtype=np.float32), name="D2IMARR")
    h1_v0.header["EXTVER"] = 0
    b_v0 = io.BytesIO()
    astropy_fits.HDUList([h0_v0, h1_v0]).writeto(b_v0)
    u_v0 = client.post("/api/documents/upload", files={"file": ("axiscorr_extver0.fits", b_v0.getvalue(), "application/fits")})
    assert u_v0.status_code == 200, u_v0.text
    id_v0 = u_v0.json()["document"]["id"]
    try:
        assert "_WCS_AUX_HDU_HASH" not in workspace.get_doc(id_v0).header
        assert client.post("/api/processes/run", json={"doc_id": id_v0, "op": "geometry", "params": dict(crop20)}).status_code == 200
        doc_v0 = workspace.get_doc(id_v0)
        assert doc_v0.summary()["has_wcs"] is True
        assert abs(float(doc_v0.header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
        r_spfc_v0 = client.post("/api/processes/run", json={"doc_id": id_v0, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}})
        assert r_spfc_v0.status_code == 200
        np.testing.assert_allclose(doc_v0.data, ctrl_r31_data, atol=1e-6)
    finally:
        workspace.delete_doc(id_v0)

    # 76. R32-P0-02: Corrected TAN recipe (shifted source pixels, CRPIX1 corrected to 120.5 after crop 20) NEVER overwrites an independent unshifted exposure sharing the same initial TAN header across API, batch, CLI, and project reload
    shifted_plate = np.roll(plate, -20, axis=1).copy()
    d_r32_src = workspace.create_document("r32_shifted_src.fits", shifted_plate.copy(), header=dict(hdr))
    d_r32_same = workspace.create_document("r32_shifted_same.fits", shifted_plate.copy(), header=dict(hdr))
    d_r32_tgt_a = workspace.create_document("r32_unshifted_api.fits", plate.copy(), header=dict(hdr))
    d_r32_tgt_b = workspace.create_document("r32_unshifted_bat.fits", plate.copy(), header=dict(hdr))
    try:
        assert client.post("/api/processes/run", json={"doc_id": d_r32_src.id, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert client.post(f"/api/documents/{d_r32_src.id}/header", json={"set_keys": {"CRPIX1": "120.5"}, "delete_keys": []}).status_code == 200
        rec_r32 = client.get(f"/api/documents/{d_r32_src.id}/recipe").json()["steps"]
        assert "expected_origin_fp" in rec_r32[0]["wcs_anchor"]
        # Replaying on the identical shifted exposure DOES apply CRPIX1=120.5
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r32_same.id, "steps": rec_r32}).status_code == 200
        assert abs(float(workspace.get_doc(d_r32_same.id).header["CRPIX1"]) - 120.5) < 1e-3
        # Replaying on the independent unshifted exposure via API, batch, and CLI MUST keep CRPIX1=140.5 and 0.000000 SPFC error
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_r32_tgt_a.id, "steps": rec_r32}).status_code == 200
        assert abs(float(workspace.get_doc(d_r32_tgt_a.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
        assert client.post("/api/processes/run", json={"doc_id": d_r32_tgt_a.id, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r32_tgt_a.id).data, ctrl_r31_data, atol=1e-6)
        assert client.post("/api/batch/apply", json={"doc_ids": [d_r32_tgt_b.id], "steps": rec_r32}).status_code == 200
        assert abs(float(workspace.get_doc(d_r32_tgt_b.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
        cli_r32_h = dict(hdr)
        execute_recipe(plate.copy(), rec_r32, header=cli_r32_h)
        assert abs(float(cli_r32_h["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
    finally:
        for tid in (d_r32_src.id, d_r32_same.id, d_r32_tgt_a.id, d_r32_tgt_b.id):
            workspace.delete_doc(tid)

    # 77. R33-P0-01: Quoted string AXISCORR ('1', '2', '1.0', '1D0') with populated D2IMARR EXTVER=1 (where Astropy keeps det2im inactive) preserves all 15 TAN cards after crop 20 and matches clean TAN SPFC to 0.000000
    for q_val in ("1", "2", "1.0", "1D0"):
        ph_q = astropy_fits.Header()
        for k, v in hdr.items():
            if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                ph_q[k] = str(v)
            elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                ph_q[k] = float(v)
        ph_q["AXISCORR"] = q_val
        h0_q = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_q)
        h1_q = astropy_fits.ImageHDU(np.full((320,), 20.0, dtype=np.float32), name="D2IMARR", ver=1)
        b_q = io.BytesIO()
        astropy_fits.HDUList([h0_q, h1_q]).writeto(b_q)
        u_q = client.post("/api/documents/upload", files={"file": (f"quoted_ax_{q_val}.fits", b_q.getvalue(), "application/fits")})
        assert u_q.status_code == 200, u_q.text
        id_q = u_q.json()["document"]["id"]
        try:
            assert "_WCS_AUX_HDU_HASH" not in workspace.get_doc(id_q).header
            assert client.post("/api/processes/run", json={"doc_id": id_q, "op": "geometry", "params": dict(crop20)}).status_code == 200
            doc_q = workspace.get_doc(id_q)
            assert doc_q.summary()["has_wcs"] is True
            assert abs(float(doc_q.header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
            assert client.post("/api/processes/run", json={"doc_id": id_q, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
            np.testing.assert_allclose(doc_q.data, ctrl_r31_data, atol=1e-6)
        finally:
            workspace.delete_doc(id_q)

    # 78. R33-P0-02: Logical AXISCORR=T (True) + D2IMARR(+20) binds lookup digest & rejects foreign CRPIX1=120.5 override on identical-pixel AXISCORR=T + D2IMARR(0) and clean TAN targets
    def _build_bool_axiscorr(offset_val: float) -> bytes:
        ph_b = astropy_fits.Header()
        for k, v in hdr.items():
            if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                ph_b[k] = str(v)
            elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                ph_b[k] = float(v)
        ph_b["AXISCORR"] = True
        h0_b = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_b)
        h1_bh = astropy_fits.Header()
        h1_bh["CRPIX1"] = 1.0
        h1_bh["CRVAL1"] = 1.0
        h1_bh["CDELT1"] = 1.0
        h1_b = astropy_fits.ImageHDU(np.full((320,), float(offset_val), dtype=np.float32), header=h1_bh, name="D2IMARR", ver=1)
        b_b = io.BytesIO()
        astropy_fits.HDUList([h0_b, h1_b]).writeto(b_b)
        return b_b.getvalue()

    raw_bt20, raw_bt0 = _build_bool_axiscorr(20.0), _build_bool_axiscorr(0.0)
    u_bt_s = client.post("/api/documents/upload", files={"file": ("axT_20.fits", raw_bt20, "application/fits")})
    u_bt_z = client.post("/api/documents/upload", files={"file": ("axT_0.fits", raw_bt0, "application/fits")})
    d_bt_c = workspace.create_document("axT_clean.fits", plate.copy(), header=dict(hdr))
    id_bts, id_btz = u_bt_s.json()["document"]["id"], u_bt_z.json()["document"]["id"]
    try:
        assert "_WCS_AUX_HDU_HASH" in workspace.get_doc(id_bts).header
        assert client.post("/api/processes/run", json={"doc_id": id_bts, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert workspace.get_doc(id_bts).summary()["has_wcs"] is False
        set_bt = {k: str(v) for k, v in hdr.items() if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE")}
        set_bt["CRPIX1"] = "120.5"
        assert client.post(f"/api/documents/{id_bts}/header", json={"set_keys": set_bt, "delete_keys": ["AXISCORR"]}).status_code == 200
        rec_bt = client.get(f"/api/documents/{id_bts}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": id_btz, "steps": rec_bt}).status_code == 200
        assert workspace.get_doc(id_btz).summary()["has_wcs"] is False
        assert workspace.get_doc(id_btz).header.get("CRPIX1") != 120.5
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_bt_c.id, "steps": rec_bt}).status_code == 200
        assert abs(float(workspace.get_doc(d_bt_c.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
    finally:
        for tid in (id_bts, id_btz, d_bt_c.id):
            workspace.delete_doc(tid)

    # 79. R33-P0-03: Independent 3rd-axis CTYPE3='WAVE-TAB' spectral lookup MUST NOT disable 2D celestial TAN parsing or SPCC/SPFC calibration
    from backend.engine.astrometry import parse_wcs

    hdr_wtab = dict(hdr)
    hdr_wtab.update({
        "WCSAXES": 3, "CTYPE3": "WAVE-TAB", "CUNIT3": "m",
        "CRPIX3": 1.0, "CRVAL3": 0.0, "CDELT3": 1.0,
        "PS3_0": "WCS-TAB", "PS3_1": "WAVE", "PV3_1": 1,
    })
    assert parse_wcs(hdr_wtab, plate.shape[1], plate.shape[0]) is not None
    d_wtab = workspace.create_document("r33_wavetab.fits", plate.copy(), header=hdr_wtab)
    d_wtab_ctrl = workspace.create_document("r33_wavetab_ctrl.fits", plate.copy(), header=dict(hdr))
    try:
        r_wt_spcc = client.post("/api/processes/run", json={"doc_id": d_wtab.id, "op": "spcc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}})
        r_ct_spcc = client.post("/api/processes/run", json={"doc_id": d_wtab_ctrl.id, "op": "spcc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}})
        assert r_wt_spcc.status_code == 200 and r_ct_spcc.status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_wtab.id).data, workspace.get_doc(d_wtab_ctrl.id).data, atol=1e-6)
        # Also verify SPFC on fresh WAVE-TAB cube matches clean TAN control to 0.000000
        d_wtab_f = workspace.create_document("r33_wavetab_spfc.fits", plate.copy(), header=hdr_wtab)
        d_wtab_fc = workspace.create_document("r33_wavetab_spfc_ctrl.fits", plate.copy(), header=dict(hdr))
        try:
            assert client.post("/api/processes/run", json={"doc_id": d_wtab_f.id, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
            assert client.post("/api/processes/run", json={"doc_id": d_wtab_fc.id, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
            np.testing.assert_allclose(workspace.get_doc(d_wtab_f.id).data, workspace.get_doc(d_wtab_fc.id).data, atol=1e-6)
        finally:
            workspace.delete_doc(d_wtab_f.id)
            workspace.delete_doc(d_wtab_fc.id)
    finally:
        workspace.delete_doc(d_wtab.id)
        workspace.delete_doc(d_wtab_ctrl.id)

    # 80. R34-P0-01 & R34-P0-02: Alternate WCS matrix coupling (CD3_1A=1000) AND two-digit higher axes (CTYPE10/11/20='WAVE-TAB') MUST NOT disable primary 2D celestial TAN parsing or SPCC/SPFC calibration
    hdr_alt_coup = dict(hdr_wtab)
    hdr_alt_coup.update({
        "CTYPE1A": "RA---TAN", "CTYPE2A": "DEC--TAN", "CTYPE3A": "WAVE",
        "CD3_1A": 1000.0,
    })
    assert parse_wcs(hdr_alt_coup, plate.shape[1], plate.shape[0]) is not None
    for ax_n in (10, 11, 20):
        hdr_axn = dict(hdr)
        hdr_axn.update({
            "WCSAXES": ax_n,
            f"CTYPE{ax_n}": "WAVE-TAB",
            f"CRPIX{ax_n}": 1.0,
            f"CRVAL{ax_n}": 0.0,
            f"CDELT{ax_n}": 1.0,
            f"PS{ax_n}_0": "WCS-TAB",
            f"PV{ax_n}_1": 1,
        })
        assert parse_wcs(hdr_axn, plate.shape[1], plate.shape[0]) is not None, f"Failed parse_wcs for axis {ax_n}"
    d_r34_alt = workspace.create_document("r34_alt_coup.fits", plate.copy(), header=hdr_alt_coup)
    d_r34_ax10 = workspace.create_document(
        "r34_ax10.fits",
        plate.copy(),
        header={**hdr, "WCSAXES": 10, "CTYPE10": "WAVE-TAB", "PS10_0": "WCS-TAB", "PV10_1": 1},
    )
    d_r34_ctrl = workspace.create_document("r34_spfc_ctrl.fits", plate.copy(), header=dict(hdr))
    try:
        for d_test in (d_r34_alt, d_r34_ax10, d_r34_ctrl):
            assert client.post("/api/processes/run", json={"doc_id": d_test.id, "op": "spfc", "params": {"white_ref": "G2V", "sensor_profile": "generic_osc"}}).status_code == 200
        np.testing.assert_allclose(workspace.get_doc(d_r34_alt.id).data, workspace.get_doc(d_r34_ctrl.id).data, atol=1e-6)
        np.testing.assert_allclose(workspace.get_doc(d_r34_ax10.id).data, workspace.get_doc(d_r34_ctrl.id).data, atol=1e-6)
    finally:
        for d_tmp in (d_r34_alt, d_r34_ax10, d_r34_ctrl):
            workspace.delete_doc(d_tmp.id)

    # 81. R34-P0-04: Complex-valued FITS AXISCORR=(1,0) + D2IMARR(+20) binds lookup digest & rejects foreign CRPIX1=120.5 override on identical-pixel D2IMARR(0) and clean TAN targets
    def _build_complex_axiscorr(offset_val: float) -> bytes:
        ph_c = astropy_fits.Header()
        for k, v in hdr.items():
            if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
                ph_c[k] = str(v)
            elif k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE"):
                ph_c[k] = float(v)
        ph_c["AXISCORR"] = complex(1.0, 0.0)
        h0_c = astropy_fits.PrimaryHDU(np.transpose(plate, (2, 0, 1)), header=ph_c)
        h1_ch = astropy_fits.Header()
        h1_ch["CRPIX1"] = 1.0
        h1_ch["CRVAL1"] = 1.0
        h1_ch["CDELT1"] = 1.0
        h1_c = astropy_fits.ImageHDU(np.full((320,), float(offset_val), dtype=np.float32), header=h1_ch, name="D2IMARR", ver=1)
        b_c = io.BytesIO()
        astropy_fits.HDUList([h0_c, h1_c]).writeto(b_c)
        return b_c.getvalue()

    raw_cx20, raw_cx0 = _build_complex_axiscorr(20.0), _build_complex_axiscorr(0.0)
    u_cx_s = client.post("/api/documents/upload", files={"file": ("axC_20.fits", raw_cx20, "application/fits")})
    u_cx_z = client.post("/api/documents/upload", files={"file": ("axC_0.fits", raw_cx0, "application/fits")})
    d_cx_c = workspace.create_document("axC_clean.fits", plate.copy(), header=dict(hdr))
    id_cxs, id_cxz = u_cx_s.json()["document"]["id"], u_cx_z.json()["document"]["id"]
    try:
        assert "_WCS_AUX_HDU_HASH" in workspace.get_doc(id_cxs).header
        assert client.post("/api/processes/run", json={"doc_id": id_cxs, "op": "geometry", "params": dict(crop20)}).status_code == 200
        assert workspace.get_doc(id_cxs).summary()["has_wcs"] is False
        set_cx = {k: str(v) for k, v in hdr.items() if k in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "PIXSCALE")}
        set_cx["CRPIX1"] = "120.5"
        assert client.post(f"/api/documents/{id_cxs}/header", json={"set_keys": set_cx, "delete_keys": ["AXISCORR"]}).status_code == 200
        rec_cx = client.get(f"/api/documents/{id_cxs}/recipe").json()["steps"]
        assert client.post("/api/processes/recipe/run", json={"doc_id": id_cxz, "steps": rec_cx}).status_code == 200
        assert workspace.get_doc(id_cxz).summary()["has_wcs"] is False
        assert workspace.get_doc(id_cxz).header.get("CRPIX1") != 120.5
        assert client.post("/api/processes/recipe/run", json={"doc_id": d_cx_c.id, "steps": rec_cx}).status_code == 200
        assert abs(float(workspace.get_doc(d_cx_c.id).header["CRPIX1"]) - (float(hdr["CRPIX1"]) - 20.0)) < 1e-3
    finally:
        for tid in (id_cxs, id_cxz, d_cx_c.id):
            workspace.delete_doc(tid)
