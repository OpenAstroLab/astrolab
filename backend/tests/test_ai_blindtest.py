"""Tests for AstroLab AI Anonymous A/B Blind-Test, Diff View & Failure-ROI Case-Pack APIs."""

from __future__ import annotations

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import ai_blindtest as bt_api
from backend.engine import ai_onnx as ai_mod
from backend.engine.ai_blindtest import BlindTestManager, render_diff_png
from backend.engine.io_handler import export_image_bytes
from backend.main import app
from backend.state import workspace


def _make_star_field(seed: int = 1, h: int = 96, w: int = 96) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 0.04, dtype=np.float32)
    for cy, cx, amp in ((24, 30, 0.55), (50, 62, 0.72), (74, 28, 0.48)):
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        g = amp * np.exp(-0.5 * r2 / 3.0)
        img[..., 0] += g
        img[..., 1] += g * 0.92
        img[..., 2] += g * 0.85
    img += rng.normal(0.0, 0.002, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def test_blindtest_full_lifecycle_diff_voting_retrain_gate_and_case_pack(tmp_path: Path, monkeypatch) -> None:
    mgr = BlindTestManager(data_dir=tmp_path / "bt_data", export_dir=tmp_path / "bt_cases")
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)

    src_arr = _make_star_field(seed=10)
    cand_a_arr = np.clip(src_arr * 1.02, 0.0, 1.0).astype(np.float32)
    cand_b_arr = np.clip(src_arr * 0.98, 0.0, 1.0).astype(np.float32)

    src_doc = workspace.create_document("m51_linear.fits", src_arr)
    doc_a = workspace.create_document("m51_openastroai.fits", cand_a_arr)

    client = TestClient(app)

    # 1. Catalog endpoint exposes installed availability flags
    cat_res = client.get("/api/ai/blindtest/catalog")
    assert cat_res.status_code == 200
    cat_body = cat_res.json()
    assert len(cat_body["profiles"]) >= 5
    assert all("installed" in p for p in cat_body["profiles"])
    assert any(t["id"] == "halo_ring" for t in cat_body["failure_tags"])

    # 2. Import external commercial reference (e.g. BXT/SXT/NXT FITS) preserving linear scale
    fits_bytes = export_image_bytes(cand_b_arr, {}, fmt="fits")[0]
    imp_res = client.post(
        "/api/ai/blindtest/import-reference",
        files={"file": ("m51_bxt_v2.fits", fits_bytes, "application/octet-stream")},
        data={"label": "BXT v2", "source_doc_id": src_doc.id},
    )
    assert imp_res.status_code == 200
    imp_body = imp_res.json()
    assert imp_body["shape_match"] is True
    assert imp_body["warning"] is None
    doc_b_id = imp_body["document"]["id"]

    # Also check shape mismatch warning
    small_fits = export_image_bytes(_make_star_field(seed=99, h=48, w=48), {}, fmt="fits")[0]
    imp_bad = client.post(
        "/api/ai/blindtest/import-reference",
        files={"file": ("wrong_size.fits", small_fits, "application/octet-stream")},
        data={"label": "WrongSize", "source_doc_id": src_doc.id},
    )
    assert imp_bad.status_code == 200
    assert imp_bad.json()["shape_match"] is False
    assert imp_bad.json()["warning"] is not None

    # 3. Create anonymous blind A/B session (reveal must be hidden before voting)
    create_res = client.post(
        "/api/ai/blindtest/create",
        json={
            "source_doc_id": src_doc.id,
            "task": "deconv",
            "candidate_a_doc_id": doc_a.id,
            "candidate_a_label": "OpenAstroAI Deconv RGB v3.0",
            "candidate_b_doc_id": doc_b_id,
            "candidate_b_label": "BXT v2",
            "blind": True,
            "rig_meta": {"telescope": "200mm F4 Newton", "camera": "ASI2600MM", "filter": "L"},
        },
    )
    assert create_res.status_code == 200
    sess = create_res.json()["session"]
    sid = sess["session_id"]
    assert sess["blind"] is True
    assert sess["unblinded"] is False
    assert "reveal" not in sess

    # 4. Render all 6 views across stretch modes + diff modes
    for view in ("left", "right", "source", "diff_lr", "diff_l_src", "diff_r_src"):
        img_res = client.get(
            f"/api/ai/blindtest/{sid}/image/{view}",
            params={"stretch": "strong_stf", "diff_gain": 12, "diff_mode": "luminance"},
        )
        assert img_res.status_code == 200
        assert img_res.headers["content-type"] == "image/png"
        assert img_res.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 5a. Export without consent must fail
    no_consent = client.post(
        f"/api/ai/blindtest/{sid}/export-case",
        json={"user_consent": False, "rois": [{"x": 10, "y": 12, "w": 32, "h": 32}]},
    )
    assert no_consent.status_code == 400

    # 5b. Pre-vote consented export on blind session must be rejected (prevents unblinding leak)
    pre_vote_export = client.post(
        f"/api/ai/blindtest/{sid}/export-case",
        json={"user_consent": True, "rois": [{"x": 10, "y": 12, "w": 32, "h": 32}]},
    )
    assert pre_vote_export.status_code == 400

    # 6. Cast blind vote (including both_bad support & ROI boxes + Unicode U+2028) and verify unblind reveal
    vote_res = client.post(
        f"/api/ai/blindtest/{sid}/vote",
        json={
            "winner": "both_bad",
            "failure_tags": ["halo_ring", "diffraction_spike"],
            "rois": [{"x": 16, "y": 16, "w": 32, "h": 32, "label": "Bright Star Halo"}],
            "notes": "Both left residual outer ring\u2028second line",
        },
    )
    assert vote_res.status_code == 200
    vbody = vote_res.json()
    assert vbody["session"]["unblinded"] is True
    assert "reveal" in vbody["session"]
    assert vbody["summary"]["total_votes"] == 1
    assert vbody["summary"]["both_bad_count"] == 1
    assert vbody["summary"]["retrain_ready_tags"] == []

    # 6b. Duplicate/post-reveal vote must return 409 Conflict and not inflate totals
    dup_vote = client.post(
        f"/api/ai/blindtest/{sid}/vote",
        json={"winner": "left", "failure_tags": ["halo_ring"]},
    )
    assert dup_vote.status_code == 409
    assert client.get("/api/ai/blindtest/summary").json()["total_votes"] == 1

    # 7. Export authorized failure-ROI case pack and verify ZIP contents + download endpoint
    exp_res = client.post(
        f"/api/ai/blindtest/{sid}/export-case",
        json={"user_consent": True, "include_full_frames": False, "context_pad_px": 16},
    )
    assert exp_res.status_code == 200
    ebody = exp_res.json()
    assert ebody["n_rois"] == 1
    dl_res = client.get(ebody["download_url"])
    assert dl_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl_res.content), "r") as zf:
        names = set(zf.namelist())
        assert {
            "manifest.json",
            "roi_01_source.fits",
            "roi_01_candidate_a.fits",
            "roi_01_candidate_b.fits",
            "roi_01_comparison_strip.png",
        }.issubset(names)
        man = json.loads(zf.read("manifest.json"))
        assert man["user_consent"] is True
        assert man["rig_hash"].startswith("rig_v2_")
        assert man["vote"]["winner_side"] == "both_bad"
        assert man["rois"][0]["id"] == man["vote"]["rois"][0]["id"] == "roi_01"

    # 7b. Explicit empty rois=[] must NOT revive previously voted ROIs (uses center fallback instead)
    exp_cleared = client.post(
        f"/api/ai/blindtest/{sid}/export-case",
        json={"user_consent": True, "rois": [], "include_full_frames": False, "context_pad_px": 0},
    )
    assert exp_cleared.status_code == 200
    assert exp_cleared.json()["case_id"] != ebody["case_id"]  # unique case_id even within same second
    dl_cleared = client.get(exp_cleared.json()["download_url"])
    with zipfile.ZipFile(io.BytesIO(dl_cleared.content), "r") as zf:
        man2 = json.loads(zf.read("manifest.json"))
        assert man2["rois"][0]["label"] == "Center ROI"

    # 8. Verify >=3 independent hardware rigs trigger retrain_ready_tags
    for rig_idx in (2, 3):
        c2 = client.post(
            "/api/ai/blindtest/create",
            json={
                "source_doc_id": src_doc.id,
                "task": "starless",
                "candidate_a_doc_id": doc_a.id,
                "candidate_a_label": "OpenAstroAI StarSep v3.0",
                "candidate_b_doc_id": doc_b_id,
                "candidate_b_label": "SXT v2",
                "rig_meta": {"telescope": f"Scope-{rig_idx}", "camera": f"Cam-{rig_idx}", "filter": "OIII"},
            },
        )
        sid2 = c2.json()["session"]["session_id"]
        client.post(
            f"/api/ai/blindtest/{sid2}/vote",
            json={"winner": "left", "failure_tags": ["halo_ring"]},
        )

    sum_res = client.get("/api/ai/blindtest/summary")
    assert sum_res.status_code == 200
    sbody = sum_res.json()
    assert sbody["total_votes"] == 3
    assert sbody["distinct_rigs"] == 3
    assert sbody["malformed_records"] == 0
    assert "halo_ring" in sbody["retrain_ready_tags"]


def test_blindtest_guardrails_fallback_task_mismatch_rig_and_identity(tmp_path: Path, monkeypatch) -> None:
    mgr = BlindTestManager(data_dir=tmp_path / "bt_data", export_dir=tmp_path / "bt_cases")
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)
    monkeypatch.setattr(ai_mod, "MODEL_DIR", tmp_path / "empty_models")

    src_arr = _make_star_field(seed=21)
    src_doc = workspace.create_document("g_src.fits", src_arr)
    doc_a = workspace.create_document("g_a.fits", np.clip(src_arr * 1.01, 0.0, 1.0))
    doc_b = workspace.create_document("g_b.fits", np.clip(src_arr * 0.99, 0.0, 1.0))
    client = TestClient(app)

    # 1. Uninstalled profile must NOT fall back to BXT-Lite under a model label
    fb_res = client.post(
        "/api/ai/blindtest/create",
        json={
            "source_doc_id": src_doc.id,
            "task": "deconv",
            "candidate_a_profile": "openastroai_deconv_rgb",
            "candidate_b_profile": "openastroai_deconv",
        },
    )
    assert fb_res.status_code == 400
    assert "未安装" in fb_res.json()["detail"]

    # 2. Task mismatch between req.task and profile task must be rejected
    mm_res = client.post(
        "/api/ai/blindtest/create",
        json={
            "source_doc_id": src_doc.id,
            "task": "denoise",
            "candidate_a_profile": "openastroai_deconv_rgb",
            "candidate_b_doc_id": doc_b.id,
        },
    )
    assert mm_res.status_code == 400
    assert "不一致" in mm_res.json()["detail"]

    # 3. Filter-only rigs & non-blind votes must NOT trigger the 3-rig blind retrain gate
    for flt in ("L", "R", "G"):
        cr = client.post(
            "/api/ai/blindtest/create",
            json={
                "source_doc_id": src_doc.id,
                "task": "deconv",
                "candidate_a_doc_id": doc_a.id,
                "candidate_a_label": "same_label",
                "candidate_b_doc_id": doc_b.id,
                "candidate_b_label": "same_label",
                "blind": flt == "L",  # 1 blind, 2 non-blind
                "rig_meta": {"filter": flt},
            },
        )
        assert cr.status_code == 200
        sid = cr.json()["session"]["session_id"]
        vr = client.post(f"/api/ai/blindtest/{sid}/vote", json={"winner": "left", "failure_tags": ["color_shift"]})
        assert vr.status_code == 200

    summary = client.get("/api/ai/blindtest/summary").json()
    assert summary["total_votes"] == 1
    assert summary["non_blind_votes"] == 2
    assert summary["distinct_rigs"] == 0
    assert summary["retrain_ready_tags"] == []
    # Distinct workspace docs with identical display label "same_label" must NOT merge into 1 entry
    assert len(summary["leaderboard"]) == 2
    assert sorted((row["wins"], row["losses"]) for row in summary["leaderboard"]) == [(0, 1), (1, 0)]

    # 4. Concurrent votes on one session: exactly 1 succeeds (200) and the other gets 409 Conflict
    c_conc = client.post(
        "/api/ai/blindtest/create",
        json={
            "source_doc_id": src_doc.id,
            "task": "deconv",
            "candidate_a_doc_id": doc_a.id,
            "candidate_b_doc_id": doc_b.id,
            "blind": True,
        },
    )
    sid_conc = c_conc.json()["session"]["session_id"]

    def _submit(side: str) -> int:
        return client.post(f"/api/ai/blindtest/{sid_conc}/vote", json={"winner": side}).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = sorted(pool.map(_submit, ["left", "right"]))
    assert codes == [200, 409]


def test_blindtest_linear_ref_diff_palette_wcs_and_single_plane_fits(tmp_path: Path, monkeypatch) -> None:
    mgr = BlindTestManager(data_dir=tmp_path / "bt_data", export_dir=tmp_path / "bt_cases")
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)
    client = TestClient(app)

    # 1. Float FITS with slight negative undershoot (-0.01) matches /upload identically (exact 41c41e1 parity) and stays finite in [0, 1]
    ref_arr = np.full((64, 64), 0.10, dtype=np.float32)
    ref_arr[10, 10] = 0.60
    ref_arr[0, 0] = -0.01
    buf = io.BytesIO()
    fits.PrimaryHDU(ref_arr).writeto(buf)
    imp = client.post(
        "/api/ai/blindtest/import-reference",
        files={"file": ("ringing_ref.fits", buf.getvalue(), "application/octet-stream")},
        data={"label": "RingingRef"},
    )
    up_same = client.post(
        "/api/documents/upload",
        files={"file": ("ringing_up.fits", buf.getvalue(), "application/octet-stream")},
    )
    assert imp.status_code == 200 and up_same.status_code == 200
    imp_doc = workspace.get_doc(imp.json()["document"]["id"])
    up_doc = workspace.get_doc(up_same.json()["document"]["id"])
    np.testing.assert_allclose(imp_doc.data, up_doc.data, atol=1e-6)
    expected_ring_med = (0.10 - (-0.01)) / (0.60 - (-0.01))
    assert abs(float(np.median(imp_doc.data)) - expected_ring_med) < 1e-5
    workspace.delete_doc(up_doc.id)
    assert abs(float(np.max(imp_doc.data)) - 1.0) < 1e-5

    # 2. Signed luminance diff palette: when R > L in a single RGB channel, rendered pixel must be amber (R > B), NOT cyan
    img_l = np.full((32, 32, 3), 0.125, dtype=np.float32)
    img_r = np.array([0.1875, 0.125, 0.125], dtype=np.float32) * np.ones((32, 32, 3), dtype=np.float32)
    png_lr = render_diff_png(img_l, img_r, gain=8.0, max_dim=64, diff_mode="luminance")
    px = np.asarray(Image.open(io.BytesIO(png_lr)).convert("RGB"))[16, 16]
    assert int(px[0]) > int(px[2]) + 20, f"Expected amber (R > B) when right > left, got RGB={px}"
    png_rl = render_diff_png(img_r, img_l, gain=8.0, max_dim=64, diff_mode="luminance")
    px2 = np.asarray(Image.open(io.BytesIO(png_rl)).convert("RGB"))[16, 16]
    assert int(px2[2]) > int(px2[0]) + 20, f"Expected cyan (B > R) when left > right, got RGB={px2}"

    # 3. Single-plane (1,H,W) FITS cube + TAN WCS export preserves accurate shifted CRPIX without VerifyError
    cube = np.full((1, 96, 96), 0.05, dtype=np.float32)
    cube[0, 40, 50] = 0.80
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = 202.4695
    hdr["CRVAL2"] = 47.1952
    hdr["CRPIX1"] = 48.5
    hdr["CRPIX2"] = 48.5
    hdr["CDELT1"] = -0.001
    hdr["CDELT2"] = 0.001
    cbuf = io.BytesIO()
    fits.PrimaryHDU(cube, header=hdr).writeto(cbuf)
    imp_cube = client.post(
        "/api/ai/blindtest/import-reference",
        files={"file": ("cube_wcs.fits", cbuf.getvalue(), "application/octet-stream")},
        data={"label": "CubeWCS"},
    )
    assert imp_cube.status_code == 200
    cube_id = imp_cube.json()["document"]["id"]
    cube_doc = workspace.get_doc(cube_id)
    # Create RGB candidates against mono source to verify RGB export preservation
    rgb_a = np.stack([cube_doc.data * 1.1, cube_doc.data * 0.9, cube_doc.data * 0.8], axis=-1).astype(np.float32)
    rgb_b = np.stack([cube_doc.data * 0.8, cube_doc.data * 0.9, cube_doc.data * 1.1], axis=-1).astype(np.float32)
    doc_rgb_a = workspace.create_document("rgb_a.fits", np.clip(rgb_a, 0.0, 1.0))
    doc_rgb_b = workspace.create_document("rgb_b.fits", np.clip(rgb_b, 0.0, 1.0))

    cr = client.post(
        "/api/ai/blindtest/create",
        json={
            "source_doc_id": cube_id,
            "task": "deconv",
            "candidate_a_doc_id": doc_rgb_a.id,
            "candidate_b_doc_id": doc_rgb_b.id,
            "blind": False,
        },
    )
    assert cr.status_code == 200
    sid = cr.json()["session"]["session_id"]
    exp = client.post(
        f"/api/ai/blindtest/{sid}/export-case",
        json={
            "user_consent": True,
            "rois": [{"x": 20, "y": 30, "w": 32, "h": 32, "label": "full"}],
            "include_full_frames": True,
            "context_pad_px": 0,
        },
    )
    assert exp.status_code == 200, exp.text
    dl = client.get(exp.json()["download_url"])
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
        # No collision between ROI label "full" and full_* archives
        assert "roi_01_source.fits" in zf.namelist()
        assert "full_source.fits" in zf.namelist()
        with fits.open(io.BytesIO(zf.read("roi_01_source.fits"))) as hdul:
            w_orig = WCS(hdr, naxis=2)
            w_crop = WCS(hdul[0].header, naxis=2)
            assert abs(float(hdul[0].header["CRPIX1"]) - 28.5) < 1e-6
            assert abs(float(hdul[0].header["CRPIX2"]) - 18.5) < 1e-6
            ra0, dec0 = w_orig.all_pix2world(35.0, 45.0, 0)
            ra1, dec1 = w_crop.all_pix2world(15.0, 15.0, 0)
            assert abs(float(ra0) - float(ra1)) < 1e-6
            assert abs(float(dec0) - float(dec1)) < 1e-6
        # Mono source + RGB candidate export preserves 3 channels (3, 32, 32)
        with fits.open(io.BytesIO(zf.read("roi_01_candidate_a.fits"))) as hdul_a:
            assert hdul_a[0].data.shape == (3, 32, 32)
        # Comparison strip must also preserve RGB color (not collapsed to gray luminance) (R2-17)
        strip_im = np.asarray(Image.open(io.BytesIO(zf.read("roi_01_comparison_strip.png"))).convert("RGB"))
        # Panel A is the 2nd quarter horizontally; verify R != B on the bright star/sky tint
        pw = strip_im.shape[1] // 4
        panel_a = strip_im[24:, pw : 2 * pw]
        assert int(np.max(np.abs(panel_a[..., 0].astype(int) - panel_a[..., 2].astype(int)))) >= 10


def test_blindtest_failed_vote_persistence_keeps_session_blinded(tmp_path: Path, monkeypatch) -> None:
    mgr = BlindTestManager(data_dir=tmp_path / "bt_data", export_dir=tmp_path / "bt_cases")
    src_arr = _make_star_field(seed=7)
    sess = mgr.create_session(
        task="deconv",
        source_name="ro.fits",
        source_header={},
        source_data=src_arr,
        candidate_a_label="A",
        candidate_a_data=src_arr,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "a"},
        candidate_b_label="B",
        candidate_b_data=src_arr,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "b"},
        blind=True,
    )

    def _boom(*args, **kwargs):
        raise PermissionError("read-only bundle")

    monkeypatch.setattr(Path, "open", _boom)
    try:
        mgr.record_vote(sess.session_id, winner="left")
        assert False, "Expected PermissionError"
    except PermissionError:
        pass
    assert sess.vote_record is None
    assert sess.public_summary()["unblinded"] is False
    assert "reveal" not in sess.public_summary()


def test_blindtest_round2_hardening_regressions(tmp_path: Path, monkeypatch) -> None:
    from backend.engine.ai_blindtest import _update_crop_header_wcs, compute_candidate_identity
    from backend.engine.io_handler import load_image_bytes

    mgr = BlindTestManager(data_dir=tmp_path / "bt_data", export_dir=tmp_path / "bt_cases", max_sessions=2, max_total_bytes=32 * 1024 * 1024)
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)
    client = TestClient(app)

    src_arr = _make_star_field(seed=31)
    doc_s = workspace.create_document("r2_src.fits", src_arr, header={"EXPTIME": 90.0, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 20.0, "CRPIX1": 48.5, "CRPIX2": 48.5, "CDELT1": -0.001, "CDELT2": 0.001})
    doc_b = workspace.create_document("r2_cand_b.fits", np.clip(src_arr * 0.95, 0.0, 1.0), header={"EXPTIME": 5.0, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 20.0, "CRPIX1": 38.5, "CRPIX2": 48.5, "CDELT1": -0.001, "CDELT2": 0.001})

    # 1. Self-comparison rejection (R2-03)
    self_res = client.post(
        "/api/ai/blindtest/create",
        json={"source_doc_id": doc_s.id, "task": "deconv", "candidate_a_doc_id": doc_s.id, "candidate_b_doc_id": doc_s.id},
    )
    assert self_res.status_code == 400

    # 2. Interrupted trailing JSONL record must NOT swallow the next acknowledged vote (R2-04)
    mgr.data_dir.mkdir(parents=True, exist_ok=True)
    mgr.votes_path.write_text('{"vote_id":"corrupt_partial"', encoding="utf-8")
    cr1 = client.post(
        "/api/ai/blindtest/create",
        json={
            "source_doc_id": doc_s.id,
            "task": "deconv",
            "candidate_a_doc_id": doc_s.id,
            "candidate_b_doc_id": doc_b.id,
            "rig_meta": {"telescope": "ScopeA", "camera": "CamA"},
        },
    )
    assert cr1.status_code == 200
    sid1 = cr1.json()["session"]["session_id"]
    v1 = client.post(f"/api/ai/blindtest/{sid1}/vote", json={"winner": "left", "failure_tags": ["halo_ring"]})
    assert v1.status_code == 200
    assert v1.json()["summary"]["total_votes"] == 1
    assert v1.json()["summary"]["quarantined_records"] == 1

    # 3. Partial hardware rigs (camera-only, telescope-only) and legacy filter-only hashes cannot satisfy 3-rig gate (R2-13)
    for rm in ({"camera": "CamA"}, {"telescope": "ScopeA"}, {"telescope": "ScopeA", "camera": "CamA"}):
        c_rig = client.post(
            "/api/ai/blindtest/create",
            json={"source_doc_id": doc_s.id, "task": "deconv", "candidate_a_doc_id": doc_s.id, "candidate_b_doc_id": doc_b.id, "rig_meta": rm},
        )
        assert c_rig.status_code == 200
        vr = client.post(f"/api/ai/blindtest/{c_rig.json()['session']['session_id']}/vote", json={"winner": "right", "failure_tags": ["corner_coma"]})
        assert vr.status_code == 200
    s_rig = client.get("/api/ai/blindtest/summary").json()
    assert s_rig["distinct_rigs"] == 1
    assert "corner_coma" not in s_rig["retrain_ready_tags"]

    # 4. Exact float32 cond precision (0.6501 vs 0.6502) produces distinct candidate IDs (R2-14)
    id1, _ = compute_candidate_identity("D", {"source_type": "openastroai_profile", "profile": "openastroai_denoise", "model_name": "m.onnx", "model_sha256": "a" * 64, "cond_vec": [1.0, 0.6501]})
    id2, _ = compute_candidate_identity("D", {"source_type": "openastroai_profile", "profile": "openastroai_denoise", "model_name": "m.onnx", "model_sha256": "a" * 64, "cond_vec": [1.0, 0.6502]})
    assert id1 != id2

    # 5. Identical FITS uploaded via /upload and /import-reference have exact same linear brightness (R2-15) & all-NaN rejected (R2-16)
    lin_arr = np.full((32, 32), 0.10, dtype=np.float32)
    lin_arr[0, 0] = -0.01
    lin_arr[5, 5] = 1.5001
    lbuf = io.BytesIO()
    fits.PrimaryHDU(lin_arr).writeto(lbuf)
    up_res = client.post("/api/documents/upload", files={"file": ("lin_up.fits", lbuf.getvalue(), "application/octet-stream")})
    ref_res = client.post("/api/ai/blindtest/import-reference", files={"file": ("lin_ref.fits", lbuf.getvalue(), "application/octet-stream")})
    assert up_res.status_code == 200 and ref_res.status_code == 200
    up_d = workspace.get_doc(up_res.json()["document"]["id"]).data
    ref_d = workspace.get_doc(ref_res.json()["document"]["id"]).data
    np.testing.assert_allclose(up_d, ref_d, atol=1e-6)
    expected_lin_med = (0.10 - (-0.01)) / (1.5001 - (-0.01))
    assert abs(float(np.median(up_d)) - expected_lin_med) < 1e-5

    nan_buf = io.BytesIO()
    fits.PrimaryHDU(np.full((16, 16), np.nan, dtype=np.float32)).writeto(nan_buf)
    nan_res = client.post("/api/ai/blindtest/import-reference", files={"file": ("all_nan.fits", nan_buf.getvalue(), "application/octet-stream")})
    assert nan_res.status_code == 400

    # 6. Candidate FITS export preserves candidate's own EXPTIME/CRPIX and flags WCS mismatch (R2-18)
    cr_hdr = client.post(
        "/api/ai/blindtest/create",
        json={"source_doc_id": doc_s.id, "task": "deconv", "candidate_a_doc_id": doc_s.id, "candidate_b_doc_id": doc_b.id, "blind": False},
    )
    sid_hdr = cr_hdr.json()["session"]["session_id"]
    exp_hdr = client.post(
        f"/api/ai/blindtest/{sid_hdr}/export-case",
        json={"user_consent": True, "rois": [{"x": 10, "y": 10, "w": 32, "h": 32}], "context_pad_px": 0},
    )
    assert exp_hdr.status_code == 200
    dl_hdr = client.get(exp_hdr.json()["download_url"])
    with zipfile.ZipFile(io.BytesIO(dl_hdr.content), "r") as zf:
        man_h = json.loads(zf.read("manifest.json"))
        assert man_h["candidate_b"]["wcs_grid_mismatch"] is True
        with fits.open(io.BytesIO(zf.read("roi_01_candidate_b.fits"))) as hdul_b:
            assert abs(float(hdul_b[0].header["EXPTIME"]) - 5.0) < 1e-6
            assert abs(float(hdul_b[0].header["CRPIX1"]) - 28.5) < 1e-6

    # 7. Strict byte budget spills oversized session (>32 MiB) to disk-backed memmap so resident heap stays <= budget (R2-19)
    big_mgr = BlindTestManager(data_dir=tmp_path / "big_bt", export_dir=tmp_path / "big_exp", max_sessions=2, max_total_bytes=32 * 1024 * 1024)
    big_a = np.full((1024, 1024, 3), 0.1, dtype=np.float32)  # 12 MiB x 3 = 36 MiB > 32 MiB
    big_b = np.full((1024, 1024, 3), 0.2, dtype=np.float32)
    big_s = big_mgr.create_session(
        task="deconv",
        source_name="big.fits",
        source_header={},
        source_data=big_a,
        candidate_a_label="A",
        candidate_a_data=big_a,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "big_a"},
        candidate_b_label="B",
        candidate_b_data=big_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "big_b"},
    )
    assert big_s.disk_backed is True
    assert big_s.nbytes == 0 and big_s.nbytes <= big_mgr.max_total_bytes
    swap_path = big_s.swap_dir
    assert swap_path is not None and swap_path.exists()
    assert big_mgr.delete_session(big_s.session_id) is True
    assert not swap_path.exists()

    # 8. Planar tiny FITS (3, 16, 4) -> (16, 4, 3) & WCS cleanup for PIXSCALE/FOV_ARCM and CPDIS1=LOOKUP (R2-28, R2-29)
    tiny_buf = io.BytesIO()
    fits.PrimaryHDU(np.full((3, 16, 4), 0.2, dtype=np.float32)).writeto(tiny_buf)
    tiny_arr, _ = load_image_bytes("tiny_planar.fits", tiny_buf.getvalue())
    assert tiny_arr.shape == (16, 4, 3)

    scale_hdr = _update_crop_header_wcs({"PIXSCALE": 1.5, "FOV_ARCM": "2.40x2.40"}, before_shape=(96, 96), after_shape=(32, 32), x0=10, y0=10)
    assert scale_hdr["FOV_ARCM"] == "0.80x0.80"
    lookup_hdr = _update_crop_header_wcs(
        {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 48.5, "CRPIX2": 48.5, "CRVAL1": 10.0, "CRVAL2": 20.0, "CPDIS1": "LOOKUP"},
        before_shape=(96, 96),
        after_shape=(32, 32),
        x0=10,
        y0=10,
    )
    assert "CPDIS1" not in lookup_hdr and "CRPIX1" not in lookup_hdr

    # 9. Round 3 regressions: exact IEEE-754 float32 cond identity & signed zero (P1-01)
    id_adj1, _ = compute_candidate_identity("D", {"source_type": "openastroai_profile", "profile": "openastroai_denoise", "model_name": "m.onnx", "model_sha256": "a" * 64, "cond_vec": [1.0, 0.10000001639127731]})
    id_adj2, _ = compute_candidate_identity("D", {"source_type": "openastroai_profile", "profile": "openastroai_denoise", "model_name": "m.onnx", "model_sha256": "a" * 64, "cond_vec": [1.0, 0.10000002384185791]})
    assert id_adj1 != id_adj2
    id_pos0, _ = compute_candidate_identity("D", {"source_type": "openastroai_profile", "profile": "openastroai_denoise", "model_name": "m.onnx", "model_sha256": "a" * 64, "cond_vec": [1.0, 0.0]})
    id_neg0, _ = compute_candidate_identity("D", {"source_type": "openastroai_profile", "profile": "openastroai_denoise", "model_name": "m.onnx", "model_sha256": "a" * 64, "cond_vec": [1.0, -0.0]})
    assert id_pos0 == id_neg0

    # 10. Torn UTF-8 bytes & bad rig_schema string quarantined safely; legacy unversioned records excluded from 3-rig gate (P1-02, P1-08)
    mgr_rec = BlindTestManager(data_dir=tmp_path / "rec_bt", export_dir=tmp_path / "rec_exp")
    mgr_rec.data_dir.mkdir(parents=True, exist_ok=True)
    legacy_lines = [
        json.dumps({"session_id": f"leg_{k}", "blind": True, "rig_meta": {"telescope": f"T{k}", "camera": f"C{k}"}, "winner_key": "candidate_a", "failure_tags": ["halo_ring"]}).encode("utf-8")
        for k in range(3)
    ]
    bad_schema_line = b'{"session_id":"bad_s","blind":true,"rig_schema":"v1","winner_key":"candidate_a"}'
    torn_utf8_line = b'{"vote_id":"x","notes":"\xe6\x98'
    mgr_rec.votes_path.write_bytes(b"\n".join(legacy_lines + [bad_schema_line, torn_utf8_line]))
    s_pre = mgr_rec.summarize_votes()
    assert s_pre["malformed_records"] == 2
    assert s_pre["distinct_rigs"] == 0 and s_pre["retrain_ready_tags"] == []
    sess_rec = mgr_rec.create_session(
        task="deconv", source_name="s.fits", source_header={}, source_data=src_arr,
        candidate_a_label="A", candidate_a_data=src_arr, candidate_a_meta={"source_type": "workspace_doc", "doc_id": "a"},
        candidate_b_label="B", candidate_b_data=np.clip(src_arr * 0.9, 0.0, 1.0), candidate_b_meta={"source_type": "workspace_doc", "doc_id": "b"},
        rig_meta={"telescope": "NewT", "camera": "NewC"},
    )
    mgr_rec.record_vote(sess_rec.session_id, winner="left")
    s_post = mgr_rec.summarize_votes()
    assert s_post["quarantined_records"] == 2 and s_post["malformed_records"] == 0 and s_post["distinct_rigs"] == 1

    # 11. Cross-platform lock fallback when fcntl is None preserves both concurrent manager writes (P1-03)
    import backend.engine.ai_blindtest as bt_eng

    with monkeypatch.context() as mp:
        mp.setattr(bt_eng, "fcntl", None)
        shared_dir = tmp_path / "nofcntl_bt"
        m1 = BlindTestManager(data_dir=shared_dir, export_dir=tmp_path / "nf_e1")
        m2 = BlindTestManager(data_dir=shared_dir, export_dir=tmp_path / "nf_e2")
        s1 = m1.create_session(task="deconv", source_name="s1.fits", source_header={}, source_data=src_arr, candidate_a_label="A", candidate_a_data=src_arr, candidate_a_meta={"source_type": "workspace_doc", "doc_id": "a1"}, candidate_b_label="B", candidate_b_data=np.clip(src_arr * 0.9, 0.0, 1.0), candidate_b_meta={"source_type": "workspace_doc", "doc_id": "b1"})
        s2 = m2.create_session(task="deconv", source_name="s2.fits", source_header={}, source_data=src_arr, candidate_a_label="A", candidate_a_data=src_arr, candidate_a_meta={"source_type": "workspace_doc", "doc_id": "a2"}, candidate_b_label="B", candidate_b_data=np.clip(src_arr * 0.9, 0.0, 1.0), candidate_b_meta={"source_type": "workspace_doc", "doc_id": "b2"})
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(m1.record_vote, s1.session_id, winner="left")
            f2 = pool.submit(m2.record_vote, s2.session_id, winner="right")
            f1.result()
            f2.result()
        assert m1.summarize_votes()["total_votes"] == 2

    # 12. Smooth float scale continuity at 100 vs 101 pixels of 1.5001 (P1-09), WCS rotation/scale mismatch (P1-10), empty source_doc_id (P2-01), planar TIFF (P2-02)
    import tifffile

    for n_hi in (100, 101):
        arr_p = np.full((100, 100), 0.10, dtype=np.float32)
        arr_p.ravel()[:n_hi] = 1.5001
        pbuf = io.BytesIO()
        fits.PrimaryHDU(arr_p).writeto(pbuf)
        dec_p, _ = load_image_bytes("smooth_scale.fits", pbuf.getvalue())
        assert abs(float(np.median(dec_p)) - 0.10 / 65535.0) < 1e-7

    base_wcs = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 20.0, "CRPIX1": 50.0, "CRPIX2": 50.0, "CDELT1": -0.001, "CDELT2": 0.001}
    rot90_wcs = {**base_wcs, "PC1_1": 0.0, "PC1_2": -1.0, "PC2_1": 1.0, "PC2_2": 0.0}
    scale2x_wcs = {**base_wcs, "CDELT1": -0.002, "CDELT2": 0.002}
    assert bt_eng._wcs_grids_compatible(base_wcs, base_wcs, image_shape=(100, 100)) is True
    assert bt_eng._wcs_grids_compatible(base_wcs, rot90_wcs, image_shape=(100, 100)) is False
    assert bt_eng._wcs_grids_compatible(base_wcs, scale2x_wcs, image_shape=(100, 100)) is False

    empty_src = client.post("/api/ai/blindtest/create", json={"source_doc_id": "", "task": "deconv", "candidate_a_doc_id": doc_s.id, "candidate_b_doc_id": doc_b.id})
    assert empty_src.status_code == 422

    tbuf = io.BytesIO()
    tifffile.imwrite(tbuf, np.full((3, 16, 4), 0.25, dtype=np.float32), photometric="rgb", planarconfig="separate")
    t_arr, _ = load_image_bytes("planar_rgb.tiff", tbuf.getvalue())
    assert t_arr.shape == (16, 4, 3)


def test_blindtest_round4_fits_endian_ledger_fsync_lock_and_wcs_hardening(tmp_path: Path, monkeypatch) -> None:
    import errno
    import os
    import time

    from astropy.io import fits
    import backend.engine.ai_blindtest as bt_eng
    import backend.engine.ai_onnx as ai_mod
    from backend.engine.ai_blindtest import VoteConflictError
    from backend.engine.io_handler import load_image_bytes

    # 1. P1-01: Big-endian signed FITS int16 (>i2) & int32 (>i4) values 1..16 preserve 16 distinct normalized levels
    vals_1_16 = np.arange(1, 17, dtype=np.int16).reshape(4, 4)
    for dt in (np.int16, np.int32):
        fbuf = io.BytesIO()
        fits.PrimaryHDU(vals_1_16.astype(dt)).writeto(fbuf)
        dec_int, _ = load_image_bytes(f"signed_{dt.__name__}.fits", fbuf.getvalue())
        assert len(np.unique(dec_int)) == 16
        assert float(np.max(dec_int)) < 1.0 or float(np.min(dec_int)) < 0.99

    # 2. P1-09: Corrupt JSON objects ({}, {"failure_tags": [{}]}, non-bool blind) must be quarantined without crashing summary/vote
    src = _make_star_field(seed=41, h=64, w=64)
    cand_b = np.clip(src * 0.92, 0.0, 1.0).astype(np.float32)
    mgr_corrupt = BlindTestManager(data_dir=tmp_path / "r4_corrupt", export_dir=tmp_path / "r4_corrupt_exp")
    mgr_corrupt.data_dir.mkdir(parents=True, exist_ok=True)
    mgr_corrupt.votes_path.write_text(
        '\n'.join([
            '{}',
            '{"session_id":"bad_tags","winner_key":"candidate_a","failure_tags":[{}]}',
            '{"session_id":"bad_blind","winner_key":"candidate_a","blind":"true"}',
            '{"session_id":"bad_wk","winner_key":"invalid_enum"}',
        ]) + '\n',
        encoding="utf-8",
    )
    pre_sum = mgr_corrupt.summarize_votes()
    assert pre_sum["malformed_records"] == 4
    assert pre_sum["total_votes"] == 0 and pre_sum["non_blind_votes"] == 0
    s_c = mgr_corrupt.create_session(
        task="deconv",
        source_name="c.fits",
        source_header={},
        source_data=src,
        candidate_a_label="A",
        candidate_a_data=src,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "ca"},
        candidate_b_label="B",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "cb"},
    )
    vote_c, sess_c, sum_c = mgr_corrupt.record_vote_atomic(s_c.session_id, winner="left")
    assert vote_c["session_id"] == s_c.session_id
    assert sess_c["voted"] is True
    assert sum_c["total_votes"] == 1 and sum_c["quarantined_records"] == 4 and sum_c["malformed_records"] == 0

    # 3. P1-10: Post-replace dir fsync EIO keeps session unblinded with explicit durability_warning, and retry returns VoteConflictError
    mgr_eio = BlindTestManager(data_dir=tmp_path / "r4_eio", export_dir=tmp_path / "r4_eio_exp")
    s_eio = mgr_eio.create_session(
        task="deconv",
        source_name="eio.fits",
        source_header={},
        source_data=src,
        candidate_a_label="A",
        candidate_a_data=src,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "ea"},
        candidate_b_label="B",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "eb"},
    )
    real_fsync = os.fsync
    fsync_calls = {"n": 0}

    def _fail_dir_fsync(fd: int) -> None:
        fsync_calls["n"] += 1
        # First fsync is the temp votes file; second is the parent directory after os.replace
        if fsync_calls["n"] >= 2:
            raise OSError(errno.EIO, "Simulated dir fsync EIO")
        real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", _fail_dir_fsync)
        v_eio, pub_eio, sum_eio = mgr_eio.record_vote_atomic(s_eio.session_id, winner="right")
    assert v_eio.get("durability_warning")
    assert pub_eio["voted"] is True
    assert sum_eio["total_votes"] == 1
    try:
        mgr_eio.record_vote_atomic(s_eio.session_id, winner="right")
        assert False, "Expected VoteConflictError on retry after post-replace dir fsync warning"
    except VoteConflictError:
        pass

    # 4. P1-11: With fcntl=None, a live-PID lockfile older than 60s MUST NOT be stolen; a dead-PID lockfile IS reclaimed
    lock_base = tmp_path / "r4_lock" / ".votes.lock"
    lock_base.parent.mkdir(parents=True, exist_ok=True)
    excl_file = lock_base.with_name(f"{lock_base.name}.excl")
    excl_file.write_text(f"{os.getpid()}:{time.time() - 120.0}\n", encoding="ascii")
    old_t = time.time() - 120.0
    os.utime(excl_file, (old_t, old_t))
    with monkeypatch.context() as mp:
        mp.setattr(bt_eng, "fcntl", None)
        try:
            with bt_eng._interprocess_file_lock(lock_base, timeout_s=0.12):
                assert False, "Lock owned by live PID must NOT be stolen!"
        except TimeoutError:
            pass
        assert excl_file.exists()

        # Dead PID lockfile IS reclaimed safely
        mp.setattr(bt_eng, "_pid_is_alive", lambda pid: False)
        with bt_eng._interprocess_file_lock(lock_base, timeout_s=1.0):
            assert excl_file.exists()
        assert not excl_file.exists()

    # 5. P1-12: XISF string CRPIX mismatch, celestial frame mismatch, and SIP edge midpoint distortion all rejected
    xisf_a = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": "10.0", "CRVAL2": "20.0", "CRPIX1": "50.0", "CRPIX2": "50.0", "CDELT1": "-0.001", "CDELT2": "0.001"}
    xisf_b = {**xisf_a, "CRPIX1": "70.0"}
    assert bt_eng._wcs_grids_compatible(xisf_a, xisf_a, image_shape=(100, 100)) is True
    assert bt_eng._wcs_grids_compatible(xisf_a, xisf_b, image_shape=(100, 100)) is False

    gal_wcs = {**xisf_a, "CTYPE1": "GLON-TAN", "CTYPE2": "GLAT-TAN"}
    assert bt_eng._wcs_grids_compatible(xisf_a, gal_wcs, image_shape=(100, 100)) is False

    # SIP distortion: zero at corners & center via u*(u^2 - R^2) or quadratic v^2 - R^2 along edge midpoints
    # With CRPIX=50.5 on 100x100: center u=0,v=0; corners u=±49.5,v=±49.5; top/bottom midpoints u=0,v=±49.5.
    # Let A_0_2 = 1.0 / (49.5**2) and A_2_2 = -1.0 / (49.5**4) -> at corners: u^2=49.5^2 => A_0_2*v^2 + A_2_2*u^2*v^2 = 0!
    # At center: 0! At top/bottom edge midpoints (u=0, v=±49.5): shift = +1.0 px (> 0.25 px threshold)!
    r = 49.5
    sip_base = {
        "CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP",
        "CRVAL1": 10.0, "CRVAL2": 20.0, "CRPIX1": 50.5, "CRPIX2": 50.5,
        "CD1_1": -0.001, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.001,
        "A_ORDER": 4, "B_ORDER": 2,
        "A_0_2": 0.0, "A_2_2": 0.0,
    }
    sip_edge = {**sip_base, "A_0_2": 1.0 / (r ** 2), "A_2_2": -1.0 / (r ** 4)}
    assert bt_eng._wcs_grids_compatible(sip_base, sip_edge, image_shape=(100, 100)) is False

    # 6. P1-06: Blind-test candidate resolver rejects hijacked profile pointing to wrong model SHA
    client = TestClient(app)
    d_src = workspace.create_document("r4_bt_src.fits", src.copy())
    d_ref = workspace.create_document("r4_bt_ref.fits", cand_b.copy())
    try:
        with monkeypatch.context() as mp:
            fake_prof = dict(ai_mod.AI_MODEL_PROFILES["openastroai_starsep"])
            fake_prof["default_filename"] = "AstroDenoiseNAFNet_fp32.onnx"
            fake_prof["task"] = "denoise"
            mp.setitem(ai_mod.AI_MODEL_PROFILES, "openastroai_starsep", fake_prof)
            r_hijack = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src.id,
                    "task": "denoise",
                    "candidate_a_profile": "openastroai_starsep",
                    "candidate_b_doc_id": d_ref.id,
                    "prefer_coreml": False,
                },
            )
            assert r_hijack.status_code == 400
            assert "不匹配" in r_hijack.text or "不兼容" in r_hijack.text
    finally:
        workspace.delete_doc(d_src.id)
        workspace.delete_doc(d_ref.id)

    # 7. P1-08: _snapshot_workspace_doc holds doc.lock so concurrent crop commits never tear pixels vs header/revision
    import threading

    d_lock = workspace.create_document(
        "r4_lock_snap.fits",
        src.copy(),
        header={"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 20.0, "CRPIX1": 32.0, "CRPIX2": 32.0, "CDELT1": -0.001, "CDELT2": 0.001},
    )
    try:
        entered = threading.Event()
        release = threading.Event()
        snap_holder: dict[str, object] = {}

        def _mutate_under_lock():
            with d_lock.lock:
                d_lock.data = np.zeros((59, 59, 3), dtype=np.float32)
                entered.set()
                release.wait(timeout=2.0)
                d_lock.header["CRPIX1"] = 27.0
                d_lock.revision += 1

        def _take_snap():
            entered.wait(timeout=2.0)
            snap_holder["snap"] = bt_api._snapshot_workspace_doc(d_lock.id)

        t_mut = threading.Thread(target=_mutate_under_lock)
        t_snap = threading.Thread(target=_take_snap)
        t_mut.start()
        t_snap.start()
        entered.wait(timeout=2.0)
        time.sleep(0.05)
        # Snapshot MUST still be blocked on doc.lock while crop is half-committed
        assert "snap" not in snap_holder
        release.set()
        t_mut.join(timeout=2.0)
        t_snap.join(timeout=2.0)
        snap = snap_holder["snap"]
        assert snap["data"].shape == (59, 59, 3) and snap["header"]["CRPIX1"] == 27.0 and snap["revision"] == 2
    finally:
        workspace.delete_doc(d_lock.id)


def test_blindtest_round5_retrain_gate_summary_warning_lock_privacy_and_fortran_wcs(tmp_path: Path, monkeypatch) -> None:
    import os
    import threading
    import time

    import backend.engine.ai_blindtest as bt_eng

    src = _make_star_field(seed=52, h=64, w=64)
    cand_b = np.clip(src * 0.91, 0.0, 1.0).astype(np.float32)

    # 1. P1-06: Missing `blind`, malformed rig_hash, and duplicated session_id cannot satisfy 3-rig retrain gate
    mgr_gate = BlindTestManager(data_dir=tmp_path / "r5_gate", export_dir=tmp_path / "r5_gate_exp")
    mgr_gate.data_dir.mkdir(parents=True, exist_ok=True)
    bad_rows = [
        # Missing blind key -> rejected as malformed
        json.dumps({"session_id": "no_blind_1", "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_0123456789", "failure_tags": ["halo_ring"]}),
        json.dumps({"session_id": "no_blind_2", "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_abcdef0123", "failure_tags": ["halo_ring"]}),
        json.dumps({"session_id": "no_blind_3", "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_9876543210", "failure_tags": ["halo_ring"]}),
        # Malformed rig_hash -> ignored for distinct rigs
        json.dumps({"session_id": "bad_rig_1", "blind": True, "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_NOT_HEX!", "failure_tags": ["halo_ring"]}),
        json.dumps({"session_id": "bad_rig_2", "blind": True, "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_short", "failure_tags": ["halo_ring"]}),
        # Duplicated session_id -> counted only once
        json.dumps({"session_id": "dup_sess", "blind": True, "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_1111111111", "failure_tags": ["halo_ring"]}),
        json.dumps({"session_id": "dup_sess", "blind": True, "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_2222222222", "failure_tags": ["halo_ring"]}),
        json.dumps({"session_id": "dup_sess", "blind": True, "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "rig_v2_3333333333", "failure_tags": ["halo_ring"]}),
    ]
    mgr_gate.votes_path.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
    sg = mgr_gate.summarize_votes()
    assert sg["distinct_rigs"] == 1
    assert sg["retrain_ready_tags"] == []
    assert sg["malformed_records"] == 5  # 3 missing blind + 2 duplicate session_ids

    # 2. P1-07: Ledger read failure after successful vote replacement returns committed vote + reveal + summary_warning (no 500)
    mgr_sum = BlindTestManager(data_dir=tmp_path / "r5_sum", export_dir=tmp_path / "r5_sum_exp")
    s_sum = mgr_sum.create_session(
        task="deconv",
        source_name="sum.fits",
        source_header={},
        source_data=src,
        candidate_a_label="A",
        candidate_a_data=src,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "sa"},
        candidate_b_label="B",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "sb"},
    )
    with monkeypatch.context() as mp:
        mp.setattr(mgr_sum, "summarize_votes", lambda: (_ for _ in ()).throw(OSError("simulated read failure")))
        v_s, pub_s, sum_s = mgr_sum.record_vote_atomic(s_sum.session_id, winner="left")
    assert v_s["session_id"] == s_sum.session_id
    assert pub_s["voted"] is True
    assert sum_s.get("summary_unavailable") is True
    assert sum_s.get("summary_warning")

    # 3. P1-08: Failed owner write leaves no empty lockfile; concurrent dead-PID reclaimers never enter critical section together
    lock_base = tmp_path / "r5_lock" / ".votes.lock"
    lock_base.parent.mkdir(parents=True, exist_ok=True)
    excl_file = lock_base.with_name(f"{lock_base.name}.excl")
    with monkeypatch.context() as mp:
        mp.setattr(bt_eng, "fcntl", None)
        mp.setattr(bt_eng, "msvcrt", None)
        real_write = os.write
        mp.setattr(os, "write", lambda fd, b: (_ for _ in ()).throw(OSError("disk full on write")))
        try:
            with bt_eng._interprocess_file_lock(lock_base, timeout_s=0.5):
                assert False
        except OSError:
            pass
        assert not excl_file.exists()  # Never leaves an empty unrecoverable lockfile!
        mp.setattr(os, "write", real_write)

        # Concurrent stale-lock reclaimers: only one inside critical section at a time
        excl_file.write_text("999999:0.0\n", encoding="ascii")
        mp.setattr(bt_eng, "_pid_is_alive", lambda pid: pid == os.getpid())
        in_cs = 0
        max_concurrent = 0
        cs_lock = threading.Lock()
        barrier = threading.Barrier(2)

        def _contender():
            nonlocal in_cs, max_concurrent
            barrier.wait(timeout=3.0)
            with bt_eng._interprocess_file_lock(lock_base, timeout_s=5.0):
                with cs_lock:
                    in_cs += 1
                    max_concurrent = max(max_concurrent, in_cs)
                time.sleep(0.06)
                with cs_lock:
                    in_cs -= 1

        t_a = threading.Thread(target=_contender)
        t_b = threading.Thread(target=_contender)
        t_a.start()
        t_b.start()
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        assert max_concurrent == 1

    # 4. P1-09 & P2-05: Shareable manifest strips local absolute paths; Fortran '3.25D+01' XISF header exports cleanly
    mgr_exp = BlindTestManager(data_dir=tmp_path / "r5_exp_d", export_dir=tmp_path / "r5_exp_z")
    fortran_hdr = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": "1.00D+01",
        "CRVAL2": "2.00D+01",
        "CRPIX1": "3.25D+01",
        "CRPIX2": "3.25D+01",
        "CDELT1": "-1.00D-03",
        "CDELT2": "1.00D-03",
    }
    assert bt_eng._wcs_grids_compatible(fortran_hdr, fortran_hdr, image_shape=(64, 64)) is True
    s_exp = mgr_exp.create_session(
        task="denoise",
        source_name="fortran.xisf",
        source_header=fortran_hdr,
        source_data=src,
        candidate_a_label="External Custom",
        candidate_a_data=src,
        candidate_a_meta={
            "source_type": "openastroai_profile",
            "profile": "custom",
            "model_name": str(tmp_path / "secret_dir" / "my_ext.onnx"),
            "resolved_model_path": str(tmp_path / "secret_dir" / "my_ext.onnx"),
            "model_sha256": "c" * 64,
        },
        candidate_b_label="Ref B",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "rb"},
        blind=False,
    )
    exp_res = mgr_exp.export_case_pack(s_exp.session_id, user_consent=True, include_full_frames=False)
    zpath = mgr_exp.export_dir / f"{exp_res['case_id']}.zip"
    assert zpath.exists()
    with zipfile.ZipFile(zpath, "r") as zf:
        man_txt = zf.read("manifest.json").decode("utf-8")
        assert str(tmp_path) not in man_txt
        assert "resolved_model_path" not in man_txt
        assert "my_ext.onnx" in man_txt


def test_blindtest_round6_float32_fits_privacy_rig_validation_lock_and_scale_fortran(tmp_path: Path, monkeypatch) -> None:
    import os
    import threading
    import time

    from astropy.io import fits
    import backend.engine.ai_blindtest as bt_eng
    from backend.engine.io_handler import load_image_bytes

    # 1. R6-P1-01 & R16-P1-03: Float32 FITS containing unnormalized values 1..16 preserves 16 distinct normalized levels matching baseline 1/65535..16/65535
    vals_f32 = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    fbuf = io.BytesIO()
    fits.PrimaryHDU(vals_f32).writeto(fbuf)
    dec_f32, _ = load_image_bytes("unnorm_1_16.fits", fbuf.getvalue())
    assert len(np.unique(dec_f32)) == 16
    np.testing.assert_allclose(dec_f32, vals_f32 / 65535.0, atol=1e-7)

    # 2. R6-P1-06 & P2-05: ROI FITS strips PII (FILENAME, OBSERVER, SITELAT, etc.); scale-only Fortran PIXSCALE='2.00D+00' preserved
    src = _make_star_field(seed=61, h=64, w=64)
    cand_b = np.clip(src * 0.90, 0.0, 1.0).astype(np.float32)
    pii_hdr = {
        "OBJECT": "M31",
        "FILENAME": "/private/secret/obs/M31_raw.fits",
        "OBSERVER": "Secret Observer",
        "SITELAT": 34.1234,
        "SITELONG": -118.5678,
        "PIXSCALE": "2.00D+00",
        "FOV_ARCM": "2.13x2.13",
    }
    mgr_pii = BlindTestManager(data_dir=tmp_path / "r6_pii_d", export_dir=tmp_path / "r6_pii_z")
    s_pii = mgr_pii.create_session(
        task="denoise",
        source_name="m31.fits",
        source_header=pii_hdr,
        source_data=src,
        candidate_a_label="A",
        candidate_a_data=src,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "pa"},
        candidate_b_label="B",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "pb"},
        blind=False,
    )
    exp_pii = mgr_pii.export_case_pack(s_pii.session_id, user_consent=True, include_full_frames=True)
    zpath = mgr_pii.export_dir / f"{exp_pii['case_id']}.zip"
    with zipfile.ZipFile(zpath, "r") as zf:
        man_pii = json.loads(zf.read("manifest.json").decode("utf-8"))
        roi_src_member = man_pii["rois"][0]["members"]["source"]
        for member in (roi_src_member, "full_source.fits"):
            with fits.open(io.BytesIO(zf.read(member))) as hdul:
                hdr = hdul[0].header
                assert "FILENAME" not in hdr and "OBSERVER" not in hdr and "SITELAT" not in hdr and "SITELONG" not in hdr
                assert abs(float(hdr["PIXSCALE"]) - 2.0) < 1e-6

    # 3. R6-P1-08: Non-string equipment metadata in rig_meta is rejected (cannot satisfy 3-rig retraining gate)
    mgr_rig = BlindTestManager(data_dir=tmp_path / "r6_rig", export_dir=tmp_path / "r6_rig_exp")
    mgr_rig.data_dir.mkdir(parents=True, exist_ok=True)
    bad_rig_rows = [
        json.dumps({"session_id": f"ns_{k}", "blind": True, "winner_key": "candidate_a", "rig_schema": 2, "rig_hash": "bad_hash", "rig_meta": {"telescope": [k], "camera": {"id": k}}, "failure_tags": ["halo_ring"]})
        for k in range(3)
    ]
    mgr_rig.votes_path.write_text("\n".join(bad_rig_rows) + "\n", encoding="utf-8")
    sr = mgr_rig.summarize_votes()
    assert sr["distinct_rigs"] == 0 and sr["retrain_ready_tags"] == [] and sr["malformed_records"] == 3
    assert bt_eng.compute_rig_hash({"telescope": [1], "camera": {"a": 2}}) == "rig_unspecified"

    # 4. R6-P1-07 & R7-P1-09: Pre-seeded stale .excl AND stale .reclaim.<ino>.<tok> allow safe serialized reclamation with max_concurrent == 1
    lock_base = tmp_path / "r6_lock" / ".votes.lock"
    lock_base.parent.mkdir(parents=True, exist_ok=True)
    excl_file = lock_base.with_name(f"{lock_base.name}.excl")
    excl_file.write_text("999999:0.0\n", encoding="ascii")
    excl_ino = int(os.stat(excl_file).st_ino)
    _, excl_tok = bt_eng._read_lock_owner_info(excl_file)
    stale_reclaim = lock_base.with_name(f"{lock_base.name}.reclaim.{excl_ino}.{excl_tok}")
    stale_reclaim.write_text("888888:0.0\n", encoding="ascii")
    with monkeypatch.context() as mp:
        mp.setattr(bt_eng, "fcntl", None)
        mp.setattr(bt_eng, "msvcrt", None)
        mp.setattr(bt_eng, "_pid_is_alive", lambda pid: pid == os.getpid())
        in_cs = 0
        max_conc = 0
        cs_lock = threading.Lock()
        barrier = threading.Barrier(2)

        def _worker():
            nonlocal in_cs, max_conc
            barrier.wait(timeout=3.0)
            with bt_eng._interprocess_file_lock(lock_base, timeout_s=5.0):
                with cs_lock:
                    in_cs += 1
                    max_conc = max(max_conc, in_cs)
                time.sleep(0.05)
                with cs_lock:
                    in_cs -= 1

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert max_conc == 1


def test_blindtest_round7_sitelon_unc_and_numeric_rig_meta_rejection(tmp_path: Path, monkeypatch) -> None:
    from astropy.io import fits

    # 1. R7-P1-08: SITELON, UNC CALPATH, and Windows model paths scrubbed from ROI/full FITS & manifest
    src = _make_star_field(seed=71, h=64, w=64)
    cand_b = np.clip(src * 0.89, 0.0, 1.0).astype(np.float32)
    hdr_unc = {
        "OBJECT": "M42",
        "SITELON": -118.25,
        "CALPATH": r"\\nas-server\astro\calibrations\master_dark.fits",
        "PIXSCALE": "2.00D+00",
    }
    mgr = BlindTestManager(data_dir=tmp_path / "r7_d", export_dir=tmp_path / "r7_z")
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)
    sess = mgr.create_session(
        task="denoise",
        source_name="m42.fits",
        source_header=hdr_unc,
        source_data=src,
        candidate_a_label="WinModel",
        candidate_a_data=src,
        candidate_a_meta={"source_type": "openastroai_profile", "profile": "custom", "model_name": r"C:\Users\bob\win_model.onnx", "model_sha256": "d" * 64},
        candidate_b_label="RefB",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "r7b"},
        blind=False,
    )
    exp = mgr.export_case_pack(sess.session_id, user_consent=True, include_full_frames=True)
    with zipfile.ZipFile(mgr.export_dir / f"{exp['case_id']}.zip", "r") as zf:
        man_raw = zf.read("manifest.json").decode("utf-8")
        assert "Users" not in man_raw and "win_model.onnx" in man_raw
        man = json.loads(man_raw)
        for member in (man["rois"][0]["members"]["source"], "full_source.fits"):
            with fits.open(io.BytesIO(zf.read(member))) as hdul:
                h = hdul[0].header
                assert "SITELON" not in h and "CALPATH" not in h

    # 2. R7-P1-10: Voting with numeric camera=123 rejected at API (422) & engine (ValueError) keeping session blinded
    sess_b = mgr.create_session(
        task="denoise",
        source_name="b.fits",
        source_header={},
        source_data=src,
        candidate_a_label="A",
        candidate_a_data=src,
        candidate_a_meta={"source_type": "workspace_doc", "doc_id": "ba"},
        candidate_b_label="B",
        candidate_b_data=cand_b,
        candidate_b_meta={"source_type": "workspace_doc", "doc_id": "bb"},
        blind=True,
    )
    client = TestClient(app)
    r_bad_vote = client.post(
        f"/api/ai/blindtest/{sess_b.session_id}/vote",
        json={"winner": "left", "rig_meta": {"telescope": "RC8", "camera": 123}},
    )
    assert r_bad_vote.status_code == 422
    assert sess_b.vote_record is None  # Still blinded!
    assert mgr.summarize_votes()["total_votes"] == 0

    try:
        mgr.record_vote_atomic(sess_b.session_id, winner="left", rig_meta={"telescope": "RC8", "camera": 123})  # type: ignore[dict-item]
        assert False, "Expected ValueError for non-string rig_meta"
    except ValueError:
        pass
    assert sess_b.vote_record is None


def test_blindtest_round8_candidate_path_and_embedded_fits_path_scrubbing(tmp_path: Path, monkeypatch) -> None:
    from astropy.io import fits

    mgr = BlindTestManager(data_dir=tmp_path / "r8_d", export_dir=tmp_path / "r8_z")
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)
    client = TestClient(app)

    src = _make_star_field(seed=81, h=64, w=64)
    cand_a = np.clip(src * 1.03, 0.0, 1.0).astype(np.float32)
    cand_b = np.clip(src * 0.92, 0.0, 1.0).astype(np.float32)
    hdr_emb = {
        "OBJECT": "NGC7000",
        "CALNOTE": "calibrated from /Volumes/Alice/raw/flat.fits",
        "HISTORY": ["dark from /mnt/nas/alice/dark.fits", "sigma clipped stack"],
        "DATE-OBS": "2026-12-27T01:02:03",
        "FOCALRAT": "f/4.0",
    }

    d_src = workspace.create_document("/Users/alice/obs/source_plate.fits", src.copy(), header=hdr_emb)
    d_a = workspace.create_document("/Users/alice/obs/refA.fits", cand_a.copy(), header=hdr_emb)
    d_b = workspace.create_document("OpenAstroAI StarSep Mono v3.0 (窄带/单通道 512 多尺度去星)", cand_b.copy())
    try:
        cr = client.post(
            "/api/ai/blindtest/create",
            json={
                "source_doc_id": d_src.id,
                "task": "starless",
                "candidate_a_doc_id": d_a.id,
                "candidate_b_doc_id": d_b.id,
                "blind": False,
            },
        )
        assert cr.status_code == 200, cr.text
        sid = cr.json()["session"]["session_id"]
        assert client.post(
            f"/api/ai/blindtest/{sid}/vote",
            json={"winner": "left", "notes": "compared with /Users/alice/obs/refA.fits"},
        ).status_code == 200
        exp = client.post(
            f"/api/ai/blindtest/{sid}/export-case",
            json={"user_consent": True, "include_full_frames": True},
        )
        assert exp.status_code == 200, exp.text
        zpath = mgr.export_dir / f"{exp.json()['case_id']}.zip"
        with zipfile.ZipFile(zpath, "r") as zf:
            man_raw = zf.read("manifest.json").decode("utf-8")
            assert "/Users/alice" not in man_raw
            assert "/Volumes/Alice" not in man_raw
            assert "refA.fits" in man_raw
            assert "窄带/单通道" in man_raw
            man = json.loads(man_raw)
            for member in (man["rois"][0]["members"]["source"], "full_source.fits"):
                with fits.open(io.BytesIO(zf.read(member))) as hdul:
                    h = hdul[0].header
                    assert "CALNOTE" not in h
                    assert "/Volumes/Alice" not in h.tostring()
                    assert "/mnt/nas/alice" not in h.tostring()
                    assert h.get("OBJECT") == "NGC7000"
                    assert h.get("FOCALRAT") == "f/4.0"
    finally:
        workspace.delete_doc(d_src.id)
        workspace.delete_doc(d_a.id)
        workspace.delete_doc(d_b.id)


def test_blindtest_round9_roi_label_and_profile_label_strip_paths(tmp_path: Path, monkeypatch) -> None:
    mgr = BlindTestManager(data_dir=tmp_path / "r9_d", export_dir=tmp_path / "r9_z")
    monkeypatch.setattr(bt_api, "blindtest_manager", mgr)
    client = TestClient(app)

    src = _make_star_field(seed=91, h=64, w=64)
    cand_b = np.clip(src * 0.91, 0.0, 1.0).astype(np.float32)
    d_src = workspace.create_document("r9_src.fits", src.copy())
    d_a = workspace.create_document("r9_a.fits", np.clip(src * 1.03, 0.0, 1.0))
    d_b = workspace.create_document("r9_b.fits", cand_b.copy())
    try:
        # 1. ROI label with absolute path scrubbed from manifest.json & vote record
        cr = client.post(
            "/api/ai/blindtest/create",
            json={
                "source_doc_id": d_src.id,
                "task": "denoise",
                "candidate_a_doc_id": d_a.id,
                "candidate_a_label": "/Users/alice/ref.fits",
                "candidate_b_doc_id": d_b.id,
                "candidate_b_label": "Clean B",
                "blind": False,
            },
        )
        assert cr.status_code == 200
        sid = cr.json()["session"]["session_id"]
        # Session label itself must already be sanitized so PNG strip never renders /Users/alice
        assert "/Users/alice" not in mgr._sessions[sid].candidate_a_label
        assert mgr._sessions[sid].candidate_a_label == "ref.fits"

        exp = client.post(
            f"/api/ai/blindtest/{sid}/export-case",
            json={
                "user_consent": True,
                "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "/Users/alice/obs/m42.fits"}],
                "include_full_frames": False,
            },
        )
        assert exp.status_code == 200, exp.text
        with zipfile.ZipFile(mgr.export_dir / f"{exp.json()['case_id']}.zip", "r") as zf:
            man_raw = zf.read("manifest.json").decode("utf-8")
            assert "/Users/alice" not in man_raw
            man = json.loads(man_raw)
            assert man["rois"][0]["label"] == "m42.fits"
            assert man["candidate_a"]["label"] == "ref.fits"

        # 2. R10-P1: file:// URIs in candidate labels, ROI labels, and FITS headers are scrubbed everywhere
        cr_uri = client.post(
            "/api/ai/blindtest/create",
            json={
                "source_doc_id": d_src.id,
                "task": "denoise",
                "candidate_a_doc_id": d_a.id,
                "candidate_a_label": "file:///Users/alice/x.fits",
                "candidate_b_doc_id": d_b.id,
                "candidate_b_label": "file://localhost/Users/alice/y.fits",
                "blind": False,
            },
        )
        assert cr_uri.status_code == 200
        sid_u = cr_uri.json()["session"]["session_id"]
        assert mgr._sessions[sid_u].candidate_a_label == "x.fits"
        assert mgr._sessions[sid_u].candidate_b_label == "y.fits"
        exp_u = client.post(
            f"/api/ai/blindtest/{sid_u}/export-case",
            json={
                "user_consent": True,
                "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "file:///Users/alice/x.fits"}],
                "include_full_frames": False,
            },
        )
        assert exp_u.status_code == 200, exp_u.text
        with zipfile.ZipFile(mgr.export_dir / f"{exp_u.json()['case_id']}.zip", "r") as zf:
            man_u = zf.read("manifest.json").decode("utf-8")
            assert "file://" not in man_u and "/Users/alice" not in man_u
            parsed_u = json.loads(man_u)
            assert parsed_u["candidate_a"]["label"] == "x.fits"
            assert parsed_u["rois"][0]["label"] == "x.fits"

        # 3. R11-P1-04: Angle-bracketed <file:///data/alice/obs/x.fits> & space-containing directory paths scrubbed from manifest & all FITS
        from astropy.io import fits

        d_src_uri = workspace.create_document(
            "r11_src.fits",
            src.copy(),
            header={
                "OBJECT": "M42",
                "CUSTOM": "<file:///data/alice/obs/x.fits>",
                "ARROW": "flat->/data/alice/obs/x.fits",
                "DOTTED": "flat->/Obs 1.0/alice/obs/y.fits",
            },
        )
        try:
            cr_b = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_uri.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "<file:///Volumes/Obs(SSD)/alice/obs/x.fits>",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "flat->/Obs 1.0/alice/obs/y.fits",
                    "blind": False,
                },
            )
            assert cr_b.status_code == 200
            sid_b = cr_b.json()["session"]["session_id"]
            assert "alice/obs" not in mgr._sessions[sid_b].candidate_a_label and "Obs(SSD)" not in mgr._sessions[sid_b].candidate_a_label
            assert "Obs 1.0" not in mgr._sessions[sid_b].candidate_b_label and "alice/obs" not in mgr._sessions[sid_b].candidate_b_label
            exp_b = client.post(
                f"/api/ai/blindtest/{sid_b}/export-case",
                json={
                    "user_consent": True,
                    "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "flat->/Obs 1.0/alice/obs/y.fits"}],
                    "include_full_frames": True,
                },
            )
            assert exp_b.status_code == 200, exp_b.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_b.json()['case_id']}.zip", "r") as zf:
                man_b = zf.read("manifest.json").decode("utf-8")
                assert "file://" not in man_b and "alice/obs" not in man_b and "Obs(SSD)" not in man_b and "Obs 1.0" not in man_b
                parsed_b = json.loads(man_b)
                for member in (parsed_b["rois"][0]["members"]["source"], "full_source.fits"):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        assert "CUSTOM" not in hdul[0].header
                        assert "ARROW" not in hdul[0].header
                        assert "DOTTED" not in hdul[0].header
                        assert "/data/alice" not in hdul[0].header.tostring()
                        assert "Obs 1.0" not in hdul[0].header.tostring()
        finally:
            workspace.delete_doc(d_src_uri.id)

        # 4. R13-P1-04 & R14-P1-04: Float32 FITS/XISF with physical BUNIT (ADU, 'ADU', Jy/beam, MJy/sr) or peak 1..16 preserve all 17 levels
        from backend.engine.io_handler import load_image_bytes

        adu_arr = np.zeros((64, 64), dtype=np.float32)
        adu_arr[16:32, 16:32] = np.tile(np.arange(1, 17, dtype=np.float32), (16, 1))
        adu_hdr = fits.Header()
        adu_hdr["BUNIT"] = "ADU"
        abuf = io.BytesIO()
        fits.PrimaryHDU(adu_arr, header=adu_hdr).writeto(abuf)
        dec_adu, _ = load_image_bytes("adu_1_16.fits", abuf.getvalue())
        assert len(np.unique(dec_adu)) == 17  # 0 plus 16 distinct normalized positive levels!
        np.testing.assert_allclose(dec_adu, adu_arr / 65535.0, atol=1e-7)

        for unit_str in ("Jy/beam", "MJy/sr", ""):
            phys_arr = np.full((64, 64), 0.125, dtype=np.float32)
            phys_arr[0, :16] = np.arange(1, 17, dtype=np.float32)
            phdr = fits.Header()
            if unit_str:
                phdr["BUNIT"] = unit_str
            pbuf = io.BytesIO()
            fits.PrimaryHDU(phys_arr, header=phdr).writeto(pbuf)
            dec_phys, _ = load_image_bytes("phys.fits", pbuf.getvalue())
            assert len(np.unique(dec_phys)) == 17, f"Collapsed levels for BUNIT={unit_str!r}"

        # XISF with quoted BUNIT="'ADU'" and low-peak 0.125..1.9 preserves all distinct levels
        import struct

        x_arr = np.full((64, 64), 0.125, dtype="<f4")
        x_arr[0, :16] = np.linspace(0.5, 1.9, 16, dtype="<f4")
        x_raw = x_arr.tobytes()
        x_xml = (
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
            f'<Image geometry="64:64:1" sampleFormat="Float32" colorSpace="Gray" location="attachment:4096:{len(x_raw)}">'
            f'<FITSKeyword name="BUNIT" value="\'ADU\'" comment=""/>'
            f'</Image></xisf>'
        ).encode("utf-8")
        x_hdr = b"XISF0100" + struct.pack("<I", len(x_xml)) + b"\x00\x00\x00\x00" + x_xml
        x_bytes = x_hdr + b"\x00" * (4096 - len(x_hdr)) + x_raw
        dec_xisf, _ = load_image_bytes("quoted_adu.xisf", x_bytes)
        assert len(np.unique(dec_xisf)) == 17

        # 5. R14-P1-03: Apostrophes and consecutive multi-spaces in directory names are scrubbed across manifest and FITS headers
        d_src_r14 = workspace.create_document(
            "r14_src.fits",
            src.copy(),
            header={
                "APOS": "flat->/O'Brien/alice/obs/y.fits",
                "MSPC": "flat->/Obs  1.0/alice/obs/y.fits",
                "APOST": "flat->/James'/alice/obs/y.fits",
            },
        )
        try:
            cr_r14 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r14.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "flat->/O'Brien/alice/obs/y.fits",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "flat->/Obs  1.0/alice/obs/y.fits",
                    "blind": False,
                },
            )
            assert cr_r14.status_code == 200
            sid_r14 = cr_r14.json()["session"]["session_id"]
            assert "O'Brien" not in mgr._sessions[sid_r14].candidate_a_label
            assert "Obs  1.0" not in mgr._sessions[sid_r14].candidate_b_label
            exp_r14 = client.post(
                f"/api/ai/blindtest/{sid_r14}/export-case",
                json={
                    "user_consent": True,
                    "rois": [
                        {"x": 8, "y": 8, "w": 32, "h": 32, "label": "flat->/O'Brien/alice/obs/y.fits"},
                        {"x": 16, "y": 16, "w": 32, "h": 32, "label": "flat->/Obs  1.0/alice/obs/y.fits"},
                    ],
                    "include_full_frames": True,
                },
            )
            assert exp_r14.status_code == 200, exp_r14.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r14.json()['case_id']}.zip", "r") as zf:
                man_r14 = zf.read("manifest.json").decode("utf-8")
                assert "O'Brien" not in man_r14 and "Obs  1.0" not in man_r14 and "alice/obs" not in man_r14
                parsed_r14 = json.loads(man_r14)
                for member in (parsed_r14["rois"][0]["members"]["source"], "full_source.fits"):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hstr = hdul[0].header.tostring()
                        assert "O'Brien" not in hstr and "Obs  1.0" not in hstr and "James'" not in hstr and "alice/obs" not in hstr
        finally:
            workspace.delete_doc(d_src_r14.id)

        # 6. R15-P1-01 & R15-P1-02: Space+apostrophe paths ("Run '26"), single-quoted URI with O'Brien, and GPS/OBS site coords scrubbed everywhere
        from backend.engine.ai_blindtest import _scrub_embedded_paths

        assert _scrub_embedded_paths("flat->/Run '26/alice/obs/y.fits") == "flat->y.fits"
        assert _scrub_embedded_paths("ref='file:///O'Brien/alice/obs/x.fits' ok") == "ref='x.fits' ok"
        assert _scrub_embedded_paths("'file:///a/x.fits' and 'file:///b/y.fits'") == "'x.fits' and 'y.fits'"
        d_src_r15 = workspace.create_document(
            "r15_src.fits",
            src.copy(),
            header={
                "CUSTOM": "flat->/Run '26/alice/obs/y.fits",
                "QURI": "'file:///O'Brien/alice/obs/x.fits'",
                "GPSLAT": 12.34567,
                "GPSLON": 76.54321,
                "OBS-LAT": 12.34567,
                "OBS-LONG": 76.54321,
                "OBSERVAT": "Secret Backyard Dome",
                "OBJECT": "M42",
            },
        )
        try:
            cr_r15 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r15.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "flat->/Run '26/alice/obs/y.fits",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "'file:///O'Brien/alice/obs/x.fits'",
                    "blind": False,
                },
            )
            assert cr_r15.status_code == 200
            sid_r15 = cr_r15.json()["session"]["session_id"]
            exp_r15 = client.post(
                f"/api/ai/blindtest/{sid_r15}/export-case",
                json={
                    "user_consent": True,
                    "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "flat->/Run '26/alice/obs/y.fits"}],
                    "include_full_frames": True,
                },
            )
            assert exp_r15.status_code == 200, exp_r15.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r15.json()['case_id']}.zip", "r") as zf:
                man_r15 = zf.read("manifest.json").decode("utf-8")
                assert "Run '26" not in man_r15 and "O'Brien" not in man_r15 and "alice/obs" not in man_r15
                parsed_r15 = json.loads(man_r15)
                for member in (
                    parsed_r15["rois"][0]["members"]["source"],
                    parsed_r15["rois"][0]["members"]["candidate_a"],
                    parsed_r15["rois"][0]["members"]["candidate_b"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        hstr = hdr_m.tostring()
                        assert "Run '26" not in hstr and "O'Brien" not in hstr and "alice/obs" not in hstr
                        for bad_k in ("GPSLAT", "GPSLON", "OBS-LAT", "OBS-LONG", "OBSERVAT", "CUSTOM", "QURI"):
                            assert bad_k not in hdr_m, f"{bad_k} leaked into {member}"
                        if "source" in member:
                            assert hdr_m.get("OBJECT") == "M42"
        finally:
            workspace.delete_doc(d_src_r15.id)

        # 7. R15-P1-03: Float32 ADU 100 vs 101 bright pixels at 32 (bg 10, one 0) has zero scale discontinuity (both match baseline 10/65535)
        meds_r15 = []
        for n_hi in (100, 101):
            a_disc = np.full((100, 100), 10.0, dtype=np.float32)
            a_disc.ravel()[0] = 0.0
            a_disc.ravel()[1 : 1 + n_hi] = 32.0
            h_disc = fits.Header()
            h_disc["BUNIT"] = "ADU"
            dbuf = io.BytesIO()
            fits.PrimaryHDU(a_disc, header=h_disc).writeto(dbuf)
            dec_d, _ = load_image_bytes(f"disc_{n_hi}.fits", dbuf.getvalue())
            meds_r15.append(float(np.median(dec_d)))
        assert abs(meds_r15[0] - 10.0 / 65535.0) < 1e-6
        assert abs(meds_r15[1] - 10.0 / 65535.0) < 1e-6

        # 8. R15-P1-04: FITS cubes shaped (3, 1, 16, 20) and interleaved (16, 20, 3) both decode to (16, 20, 3) with exact RGB values
        rgb_ref = np.stack([
            np.full((16, 20), 0.2, dtype=np.float32),
            np.full((16, 20), 0.5, dtype=np.float32),
            np.full((16, 20), 0.8, dtype=np.float32),
        ], axis=-1)
        for layout_name, arr_in in (
            ("cube_3_1_16_20.fits", np.transpose(rgb_ref, (2, 0, 1))[:, None, :, :]),
            ("interleaved_16_20_3.fits", rgb_ref),
        ):
            lbuf = io.BytesIO()
            fits.PrimaryHDU(arr_in).writeto(lbuf)
            dec_l, _ = load_image_bytes(layout_name, lbuf.getvalue())
            assert dec_l.shape == (16, 20, 3)
            np.testing.assert_allclose(dec_l, rgb_ref, atol=1e-6)
            r_up = client.post("/api/documents/upload", files={"file": (layout_name, lbuf.getvalue(), "application/octet-stream")})
            assert r_up.status_code == 200, r_up.text
            workspace.delete_doc(r_up.json()["document"]["id"])
            r_ref = client.post("/api/ai/blindtest/import-reference", files={"file": (layout_name, lbuf.getvalue(), "application/octet-stream")})
            assert r_ref.status_code == 200, r_ref.text
            workspace.delete_doc(r_ref.json()["document"]["id"])

        # 9. R16-P1-01 & R16-P1-02: Double-slash paths, period-terminated single-quoted URIs, and OBS-SITE/OBSSITE/OBSNAME/OBS-NAME aliases
        assert _scrub_embedded_paths("flat->/data//alice/obs/y.fits") == "flat->y.fits"
        assert _scrub_embedded_paths("'file:///a/x.fits'. Next is 'file:///b/y.fits'.") == "'x.fits'. Next is 'y.fits'."
        d_src_r16 = workspace.create_document(
            "r16_src.fits",
            src.copy(),
            header={
                "DBLSL": "flat->/data//alice/obs/y.fits",
                "OBS-SITE": "Alice Backyard Dome",
                "OBSSITE": "Alice Backyard Dome",
                "OBSNAME": "Alice Observatory",
                "OBS-NAME": "Alice Observatory",
                "OBJECT": "M31",
            },
        )
        try:
            cr_r16 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r16.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "flat->/data//alice/obs/y.fits",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "'file:///a/x.fits'. Next is 'file:///b/y.fits'.",
                    "blind": False,
                },
            )
            assert cr_r16.status_code == 200
            sid_r16 = cr_r16.json()["session"]["session_id"]
            assert mgr._sessions[sid_r16].candidate_a_label == "flat->y.fits"
            assert mgr._sessions[sid_r16].candidate_b_label == "'x.fits'. Next is 'y.fits'."
            exp_r16 = client.post(
                f"/api/ai/blindtest/{sid_r16}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r16.status_code == 200, exp_r16.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r16.json()['case_id']}.zip", "r") as zf:
                man_r16 = zf.read("manifest.json").decode("utf-8")
                assert "/data//alice" not in man_r16 and "alice/obs" not in man_r16
                parsed_r16 = json.loads(man_r16)
                for member in (
                    parsed_r16["rois"][0]["members"]["source"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        hstr = hdr_m.tostring()
                        assert "alice" not in hstr.lower()
                        for bad_k in ("DBLSL", "OBS-SITE", "OBSSITE", "OBSNAME", "OBS-NAME"):
                            assert bad_k not in hdr_m, f"{bad_k} leaked into {member}"
        finally:
            workspace.delete_doc(d_src_r16.id)

        # 10. R16-P1-03: Zero discontinuity at peak 16.0 vs 16.000002 with BUNIT=ADU (both yield exact baseline 10/65535)
        for pk in (16.0, 16.000002):
            a_pk = np.full((100, 100), 10.0, dtype=np.float32)
            a_pk.ravel()[0] = 0.0
            a_pk.ravel()[1] = np.float32(pk)
            h_pk = fits.Header()
            h_pk["BUNIT"] = "ADU"
            pkbuf = io.BytesIO()
            fits.PrimaryHDU(a_pk, header=h_pk).writeto(pkbuf)
            dec_pk, _ = load_image_bytes("pk_adu.fits", pkbuf.getvalue())
            assert abs(float(np.median(dec_pk)) - 10.0 / 65535.0) < 1e-6

        # 11. R16-P1-04: All 4D singleton RGB FITS layouts decode identically to (16, 20, 3)
        for lname, arr4 in (
            ("s_16_20_1_3.fits", rgb_ref[:, :, None, :]),
            ("s_16_20_3_1.fits", rgb_ref[:, :, :, None]),
            ("s_3_16_20_1.fits", np.transpose(rgb_ref, (2, 0, 1))[:, :, :, None]),
            ("s_3_16_1_20.fits", np.transpose(rgb_ref, (2, 0, 1))[:, :, None, :]),
        ):
            b4 = io.BytesIO()
            fits.PrimaryHDU(arr4).writeto(b4)
            dec4, _ = load_image_bytes(lname, b4.getvalue())
            assert dec4.shape == (16, 20, 3)
            np.testing.assert_allclose(dec4, rgb_ref, atol=1e-6)
            r_u4 = client.post("/api/documents/upload", files={"file": (lname, b4.getvalue(), "application/octet-stream")})
            assert r_u4.status_code == 200, r_u4.text
            workspace.delete_doc(r_u4.json()["document"]["id"])
            r_r4 = client.post("/api/ai/blindtest/import-reference", files={"file": (lname, b4.getvalue(), "application/octet-stream")})
            assert r_r4.status_code == 200, r_r4.text
            workspace.delete_doc(r_r4.json()["document"]["id"])

        # 12. R17-P1-01 & R17-P1-02: Dotted-extension first directory segment ("Alice.fits archive") & reversed GPS/LOC site keys stripped everywhere
        assert _scrub_embedded_paths("flat->/Alice.fits archive/obs/y.fits") == "flat->y.fits"
        assert _scrub_embedded_paths("compare /home/alice/a.fits vs bob/b.fits") == "compare a.fits vs bob/b.fits"
        d_src_r17 = workspace.create_document(
            "r17_src.fits",
            src.copy(),
            header={
                "FLATREF": "flat->/Alice.fits archive/obs/y.fits",
                "LAT-GPS": 12.34567,
                "LON-GPS": 76.54321,
                "LOC-NAME": "Private Backyard Dome",
                "OBJECT": "M45",
            },
        )
        try:
            cr_r17 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r17.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "flat->/Alice.fits archive/obs/y.fits",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "Clean B",
                    "blind": False,
                },
            )
            assert cr_r17.status_code == 200
            sid_r17 = cr_r17.json()["session"]["session_id"]
            assert mgr._sessions[sid_r17].candidate_a_label == "flat->y.fits"
            exp_r17 = client.post(
                f"/api/ai/blindtest/{sid_r17}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r17.status_code == 200, exp_r17.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r17.json()['case_id']}.zip", "r") as zf:
                man_r17 = zf.read("manifest.json").decode("utf-8")
                assert "Alice.fits" not in man_r17 and "archive/obs" not in man_r17
                parsed_r17 = json.loads(man_r17)
                for member in (
                    parsed_r17["rois"][0]["members"]["source"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        assert "Alice.fits" not in hdr_m.tostring()
                        for bad_k in ("FLATREF", "LAT-GPS", "LON-GPS", "LOC-NAME"):
                            assert bad_k not in hdr_m, f"{bad_k} leaked into {member}"
        finally:
            workspace.delete_doc(d_src_r17.id)

        # 13. R17-P1-03: Zero 65535x discontinuity at peak 2.0 vs 2.0000002 with BUNIT=NORMALIZED (exact 41c41e1 parity)
        for pk2 in (2.0, 2.0000002):
            a_n = np.full((100, 100), 0.125, dtype=np.float32)
            a_n.ravel()[0] = 0.0
            a_n.ravel()[1] = np.float32(pk2)
            h_n = fits.Header()
            h_n["BUNIT"] = "NORMALIZED"
            nbuf = io.BytesIO()
            fits.PrimaryHDU(a_n, header=h_n).writeto(nbuf)
            dec_n, _ = load_image_bytes("norm_pk.fits", nbuf.getvalue())
            assert abs(float(np.median(dec_n)) - 0.125 / 65535.0) < 1e-8

        # 14. R17-P1-04: Monochrome FITS shaped (16, 1, 20) and (1, 16, 1, 20) decode cleanly to (16, 20)
        mono_ref = np.linspace(0.1, 0.9, 16 * 20, dtype=np.float32).reshape(16, 20)
        for mname, marr in (("m_16_1_20.fits", mono_ref[:, None, :]), ("m_1_16_1_20.fits", mono_ref[None, :, None, :])):
            mbuf = io.BytesIO()
            fits.PrimaryHDU(marr).writeto(mbuf)
            dec_m, _ = load_image_bytes(mname, mbuf.getvalue())
            assert dec_m.shape == (16, 20)
            np.testing.assert_allclose(dec_m, mono_ref, atol=1e-6)
            for ep in ("/api/documents/upload", "/api/ai/blindtest/import-reference"):
                rm = client.post(ep, files={"file": (mname, mbuf.getvalue(), "application/octet-stream")})
                assert rm.status_code == 200, rm.text
                workspace.delete_doc(rm.json()["document"]["id"])

        # 15. R17-P1-06: Signed int16, int32, and float32 ADU frames (and constant int32 ADU) share exact 1000/65535 scale
        for dt in (np.int16, np.int32, np.float32):
            adu_dt = np.full((64, 64), 1000, dtype=dt)
            adu_dt.ravel()[:3] = np.array([0, 350, 8000], dtype=dt)
            db = io.BytesIO()
            fits.PrimaryHDU(adu_dt).writeto(db)
            dec_dt, _ = load_image_bytes(f"adu_{dt.__name__}.fits", db.getvalue())
            assert abs(float(np.median(dec_dt)) - 1000.0 / 65535.0) < 1e-6
        const_i4 = np.full((32, 32), 1000, dtype=np.int32)
        cb = io.BytesIO()
        fits.PrimaryHDU(const_i4).writeto(cb)
        dec_c4, _ = load_image_bytes("const_i4.fits", cb.getvalue())
        assert abs(float(np.median(dec_c4)) - 1000.0 / 65535.0) < 1e-6

        # 16. R18-P1-02 & R18-P1-03: CLI short-flag glued paths ("stack -o/Users/Alice/obs/y.fits") & allowlist FITS header stripping (LATOBS/LONGOBS/OBSRVR/E-MAIL/CMDLINE)
        assert _scrub_embedded_paths("stack -o/Users/Alice/obs/y.fits") == "stack -oy.fits"
        assert _scrub_embedded_paths("stack -o/data/alice/obs/y.fits") == "stack -oy.fits"
        d_src_r18 = workspace.create_document(
            "r18_src.fits",
            src.copy(),
            header={
                "CMDLINE": "stack -o/Users/Alice/obs/y.fits",
                "LATOBS": 12.34567,
                "LONGOBS": 76.54321,
                "OBSRVR": "Alice Smith",
                "E-MAIL": "alice@example.org",
                "OBJECT": "NGC6992",
                "TELESCOP": "RC8",
            },
        )
        try:
            cr_r18 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r18.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "stack -o/Users/Alice/obs/y.fits",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "alice@example.org",
                    "blind": False,
                },
            )
            assert cr_r18.status_code == 200
            sid_r18 = cr_r18.json()["session"]["session_id"]
            assert "/Users/Alice" not in mgr._sessions[sid_r18].candidate_a_label
            assert "alice@example.org" not in mgr._sessions[sid_r18].candidate_b_label
            exp_r18 = client.post(
                f"/api/ai/blindtest/{sid_r18}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r18.status_code == 200, exp_r18.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r18.json()['case_id']}.zip", "r") as zf:
                man_r18 = zf.read("manifest.json").decode("utf-8")
                assert "/Users/Alice" not in man_r18 and "alice@example.org" not in man_r18
                parsed_r18 = json.loads(man_r18)
                for member in (
                    parsed_r18["rois"][0]["members"]["source"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        hstr = hdr_m.tostring()
                        assert "alice" not in hstr.lower()
                        for bad_k in ("CMDLINE", "LATOBS", "LONGOBS", "OBSRVR", "E-MAIL"):
                            assert bad_k not in hdr_m, f"{bad_k} leaked into {member}"
                        if "source" in member:
                            assert hdr_m.get("OBJECT") == "NGC6992" and hdr_m.get("TELESCOP") == "RC8"
        finally:
            workspace.delete_doc(d_src_r18.id)

        # 17. R18-P1-04: Zero 34.7x discontinuity at negative float min -0.25 vs -0.25000003 (exact 41c41e1 parity)
        for neg_v in (-0.25, -0.25000003):
            a_neg = np.full((64, 64), 0.01, dtype=np.float32)
            a_neg[0, 0] = np.float32(neg_v)
            a_neg[0, 1] = np.float32(0.5)
            h_neg = fits.Header()
            h_neg["BUNIT"] = "NORMALIZED"
            nb = io.BytesIO()
            fits.PrimaryHDU(a_neg, header=h_neg).writeto(nb)
            dec_neg, _ = load_image_bytes("neg_smooth.fits", nb.getvalue())
            exp_med = (0.01 - float(np.float32(neg_v))) / (0.5 - float(np.float32(neg_v)))
            assert abs(float(np.median(dec_neg)) - exp_med) < 1e-6

        # 18. R19-P1-02 & R19-P1-03: Email in path-leading notes ("/Users/Alice/obs/y.fits by alice@example.org"), CJK-adjacent email ("联系人alice@example.org"), and zero wildcard prefix FITS leakage (WCS_SITE/ROI_USER/CASE_LAT/CASE_LON/BLIND_PI)
        assert _scrub_embedded_paths("/Users/Alice/obs/y.fits by alice@example.org") == "y.fits by [redacted]"
        assert _scrub_embedded_paths("联系人alice@example.org") == "联系人[redacted]"
        d_src_r19 = workspace.create_document(
            "r19_src.fits",
            src.copy(),
            header={
                "WCS_SITE": "Private Site",
                "ROI_USER": "Alice",
                "CASE_LAT": 12.34567,
                "CASE_LON": 76.54321,
                "BLIND_PI": "Dr. Alice",
                "OBJECT": "M101",
            },
        )
        try:
            cr_r19 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r19.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "联系人alice@example.org",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "Clean B",
                    "blind": False,
                },
            )
            assert cr_r19.status_code == 200
            sid_r19 = cr_r19.json()["session"]["session_id"]
            assert "alice@example.org" not in mgr._sessions[sid_r19].candidate_a_label
            assert client.post(
                f"/api/ai/blindtest/{sid_r19}/vote",
                json={"winner": "left", "notes": "/Users/Alice/obs/y.fits by alice@example.org"},
            ).status_code == 200
            exp_r19 = client.post(
                f"/api/ai/blindtest/{sid_r19}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r19.status_code == 200, exp_r19.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r19.json()['case_id']}.zip", "r") as zf:
                man_r19 = zf.read("manifest.json").decode("utf-8")
                assert "alice@example.org" not in man_r19 and "/Users/Alice" not in man_r19
                parsed_r19 = json.loads(man_r19)
                assert parsed_r19["vote"]["notes"] == "y.fits by [redacted]"
                assert parsed_r19["candidate_a"]["label"] == "联系人[redacted]"
                for member in (
                    parsed_r19["rois"][0]["members"]["source"],
                    parsed_r19["rois"][0]["members"]["candidate_a"],
                    parsed_r19["rois"][0]["members"]["candidate_b"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        for bad_k in ("WCS_SITE", "ROI_USER", "CASE_LAT", "CASE_LON", "BLIND_PI"):
                            assert bad_k not in hdr_m, f"{bad_k} leaked into {member}"
                        if "source" in member:
                            assert hdr_m.get("OBJECT") == "M101"
        finally:
            workspace.delete_doc(d_src_r19.id)

        # 19. R19-P1-04: Signed int16 binary 0/1 mask decodes to exact [0.0, 1.0] matching baseline 41c41e1
        bin_i16 = np.zeros((32, 32), dtype=np.int16)
        bin_i16[8:24, 8:24] = 1
        bbuf = io.BytesIO()
        fits.PrimaryHDU(bin_i16).writeto(bbuf)
        dec_bin, _ = load_image_bytes("bin_mask_i16.fits", bbuf.getvalue())
        assert float(np.min(dec_bin)) == 0.0 and float(np.max(dec_bin)) == 1.0

        # 20. R20-P1-03 & R20-P1-04: Period-terminated email ("Contact alice@example.org.") & dotted WCS lookup PII cards (DP1.USER/DP1.SITE/DP1.LAT/DQ1.LON) scrubbed
        assert _scrub_embedded_paths("Contact alice@example.org.") == "Contact [redacted]."
        d_src_r20 = workspace.create_document(
            "r20_src.fits",
            src.copy(),
            header={
                "OBJECT": "Contact alice@example.org.",
                "DP1.USER": "Alice",
                "DP1.SITE": "Backyard",
                "DP1.LAT": 12.34,
                "DQ1.LON": 56.78,
                "TELESCOP": "RC8",
            },
        )
        try:
            cr_r20 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r20.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "Contact alice@example.org.",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "Clean B",
                    "blind": False,
                },
            )
            assert cr_r20.status_code == 200
            sid_r20 = cr_r20.json()["session"]["session_id"]
            assert client.post(
                f"/api/ai/blindtest/{sid_r20}/vote",
                json={"winner": "left", "notes": "Contact alice@example.org."},
            ).status_code == 200
            exp_r20 = client.post(
                f"/api/ai/blindtest/{sid_r20}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r20.status_code == 200, exp_r20.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r20.json()['case_id']}.zip", "r") as zf:
                man_r20 = zf.read("manifest.json").decode("utf-8")
                assert "alice@example.org" not in man_r20
                parsed_r20 = json.loads(man_r20)
                assert parsed_r20["vote"]["notes"] == "Contact [redacted]."
                assert parsed_r20["candidate_a"]["label"] == "Contact [redacted]."
                for member in (parsed_r20["rois"][0]["members"]["source"], "full_source.fits"):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        assert "alice@example.org" not in hdr_m.tostring()
                        for bad_k in ("DP1.USER", "DP1.SITE", "DP1.LAT", "DQ1.LON", "OBJECT"):
                            assert bad_k not in hdr_m, f"{bad_k} leaked into {member}"
                        assert hdr_m.get("TELESCOP") == "RC8"
        finally:
            workspace.delete_doc(d_src_r20.id)

        # 21. R20-P1-05: Signed int16 FITS [-1, 0, 100, 1000] without BZERO min-max normalizes identically to baseline 41c41e1
        neg_i16 = np.array([[-1, 0], [100, 1000]], dtype=np.int16)
        nibuf = io.BytesIO()
        fits.PrimaryHDU(neg_i16).writeto(nibuf)
        dec_ni16, _ = load_image_bytes("neg_i16.fits", nibuf.getvalue())
        expected_ni16 = np.array([[0.0, 1.0 / 1001.0], [101.0 / 1001.0, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(dec_ni16, expected_ni16, atol=1e-6)

        # 22. R21-P1-04 (+ local vote persistence): Punycode TLD emails ("Contact alice@example.xn--p1ai.") & emails inside HTTPS query params are scrubbed across labels, local votes.jsonl, manifest.json, and all 6 exported FITS headers
        assert _scrub_embedded_paths("Contact alice@example.xn--p1ai.") == "Contact [redacted]."
        assert "alice@example" not in _scrub_embedded_paths("https://example.com/view?email=alice@example.org&x=1")
        assert "alice%40example" not in _scrub_embedded_paths("https://example.com/view?email=alice%40example.xn--p1ai")
        d_src_r21 = workspace.create_document(
            "r21_src.fits",
            src.copy(),
            header={
                "OBJECT": "https://example.com/?email=alice@example.org",
                "TELESCOP": "Contact alice@example.xn--p1ai.",
                "INSTRUME": "IMX571",
            },
        )
        try:
            cr_r21 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r21.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "Contact alice@example.xn--p1ai.",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "Clean B",
                    "blind": False,
                },
            )
            assert cr_r21.status_code == 200
            sid_r21 = cr_r21.json()["session"]["session_id"]
            assert client.post(
                f"/api/ai/blindtest/{sid_r21}/vote",
                json={"winner": "left", "notes": "Contact alice@example.xn--p1ai. and https://example.com/?u=bob@example.org"},
            ).status_code == 200
            # Verify local votes.jsonl persistence ALSO scrubbed emails (zero plaintext emails on disk)
            votes_raw = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
            assert "alice@example.xn--p1ai" not in votes_raw
            assert "alice@example.org" not in votes_raw
            assert "bob@example.org" not in votes_raw
            exp_r21 = client.post(
                f"/api/ai/blindtest/{sid_r21}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r21.status_code == 200, exp_r21.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r21.json()['case_id']}.zip", "r") as zf:
                man_r21 = zf.read("manifest.json").decode("utf-8")
                assert "alice@example.xn--p1ai" not in man_r21 and "bob@example.org" not in man_r21
                parsed_r21 = json.loads(man_r21)
                assert parsed_r21["candidate_a"]["label"] == "Contact [redacted]."
                assert parsed_r21["vote"]["notes"] == "Contact [redacted]. and https://example.com/?u=[redacted]"
                for member in (
                    parsed_r21["rois"][0]["members"]["source"],
                    parsed_r21["rois"][0]["members"]["candidate_a"],
                    parsed_r21["rois"][0]["members"]["candidate_b"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        txt_m = hdr_m.tostring()
                        assert "alice@example" not in txt_m
                        assert "OBJECT" not in hdr_m and "TELESCOP" not in hdr_m
                        if "source" in member:
                            assert hdr_m.get("INSTRUME") == "IMX571"
        finally:
            workspace.delete_doc(d_src_r21.id)

        # 23. R21-P1-05: Constant signed int32 FITS at 65535 and 65536 both decode white (1.0), matching baseline 41c41e1 (via load_image_bytes & upload/blindtest import)
        for const_val, exp_val in ((65535, 1.0), (65536, 1.0), (0, 0.0), (-10, 0.0)):
            c_arr = np.full((16, 16), const_val, dtype=np.int32)
            cbuf = io.BytesIO()
            fits.PrimaryHDU(c_arr).writeto(cbuf)
            dec_c, _ = load_image_bytes(f"const_{const_val}.fits", cbuf.getvalue())
            assert float(np.min(dec_c)) == exp_val and float(np.max(dec_c)) == exp_val

        # 24. R22-P1-06 & R22-P1-07: Unicode-domain email (alice@例子.中国), percent-encoded email (bob%40example%2Eorg), HTTPS query local path (?path=/Users/Alice/M42.fits), and source_name/rig_meta emails scrubbed from votes.jsonl, manifest.json, and all 6 exported FITS headers
        assert _scrub_embedded_paths("Contact alice@例子.中国.") == "Contact [redacted]."
        assert _scrub_embedded_paths("Mail bob%40example%2Eorg.") == "Mail [redacted]."
        scrubbed_q = _scrub_embedded_paths("See https://example.com/?path=/Users/Alice/M42.fits&u=bob%40example%2Eorg")
        assert "/Users/Alice" not in scrubbed_q and "bob%40example" not in scrubbed_q and "bob@example" not in scrubbed_q
        assert "M42.fits" in scrubbed_q and "https://example.com/" in scrubbed_q
        d_src_r22 = workspace.create_document(
            "M42 by alice@example.org.fits",
            src.copy(),
            header={
                "OBJECT": "https://example.com/?path=/Users/Alice/M42.fits",
                "TELESCOP": "Contact alice@例子.中国",
                "CAMERA": "bob%40example%2Eorg",
                "INSTRUME": "IMX571",
            },
        )
        try:
            cr_r22 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r22.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "alice@例子.中国 and bob%40example%2Eorg",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "Clean B",
                    "rig_meta": {"telescope": "RC8 by alice@example.org", "camera": "IMX571"},
                    "blind": False,
                },
            )
            assert cr_r22.status_code == 200
            sid_r22 = cr_r22.json()["session"]["session_id"]
            assert client.post(
                f"/api/ai/blindtest/{sid_r22}/vote",
                json={
                    "winner": "left",
                    "rig_meta": {"telescope": "RC8 by alice@example.org", "camera": "IMX571"},
                    "notes": "alice@例子.中国 bob%40example%2Eorg https://example.com/?path=/Users/Alice/M42.fits",
                },
            ).status_code == 200
            votes_r22 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
            for bad_tok in ("alice@example.org", "alice@例子.中国", "bob%40example%2Eorg", "bob@example.org", "/Users/Alice"):
                assert bad_tok not in votes_r22, f"{bad_tok} leaked into votes.jsonl"
            exp_r22 = client.post(
                f"/api/ai/blindtest/{sid_r22}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r22.status_code == 200, exp_r22.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r22.json()['case_id']}.zip", "r") as zf:
                man_r22 = zf.read("manifest.json").decode("utf-8")
                for bad_tok in ("alice@example.org", "alice@例子.中国", "bob%40example%2Eorg", "bob@example.org", "/Users/Alice"):
                    assert bad_tok not in man_r22, f"{bad_tok} leaked into manifest.json"
                parsed_r22 = json.loads(man_r22)
                for member in (
                    parsed_r22["rois"][0]["members"]["source"],
                    parsed_r22["rois"][0]["members"]["candidate_a"],
                    parsed_r22["rois"][0]["members"]["candidate_b"],
                    "full_source.fits",
                    "full_candidate_a.fits",
                    "full_candidate_b.fits",
                ):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        hdr_m = hdul[0].header
                        txt_m = hdr_m.tostring()
                        assert "/Users/Alice" not in txt_m and "alice@" not in txt_m and "bob%40" not in txt_m
                        assert "OBJECT" not in hdr_m and "TELESCOP" not in hdr_m and "CAMERA" not in hdr_m
                        if "source" in member:
                            assert hdr_m.get("INSTRUME") == "IMX571"
        finally:
            workspace.delete_doc(d_src_r22.id)

        # 25. R22-P1-08: Unsigned 32-bit FITS (BITPIX=32, BZERO=2**31 -> uint32) min-max normalizes identically to baseline 41c41e1 with zero 65535/65536 background jump
        for peak_v in (65535, 65536):
            u32_arr = np.full((16, 16), 32768, dtype=np.uint32)
            u32_arr[0, 0] = peak_v
            u32_buf = io.BytesIO()
            fits.PrimaryHDU(u32_arr).writeto(u32_buf)
            dec_u32, _ = load_image_bytes(f"u32_{peak_v}.fits", u32_buf.getvalue())
            assert abs(float(dec_u32[8, 8]) - 0.0) < 1e-6 and abs(float(dec_u32[0, 0]) - 1.0) < 1e-6

        # 26. R23-P1-02: CJK-adjacent ASCII email ("请联系alice@example.org获取数据"), Unicode local-part ("张三@example.org"), and percent-encoded Unicode mailbox in FITS header are all redacted
        assert _scrub_embedded_paths("请联系alice@example.org获取数据") == "请联系[redacted]获取数据"
        assert _scrub_embedded_paths("张三@example.org") == "[redacted]"
        assert _scrub_embedded_paths("Mail %E5%BC%A0%E4%B8%89%40example.org") == "Mail [redacted]"
        d_src_r23 = workspace.create_document(
            "r23_src.fits",
            src.copy(),
            header={
                "OBJECT": "%E5%BC%A0%E4%B8%89%40example.org",
                "TELESCOP": "请联系alice@example.org获取数据",
                "INSTRUME": "IMX571",
            },
        )
        try:
            cr_r23 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_src_r23.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_a.id,
                    "candidate_a_label": "请联系alice@example.org获取数据",
                    "candidate_b_doc_id": d_b.id,
                    "candidate_b_label": "张三@example.org",
                    "rig_meta": {"telescope": "RC8 张三@example.org", "camera": "IMX571"},
                    "blind": False,
                },
            )
            assert cr_r23.status_code == 200
            sid_r23 = cr_r23.json()["session"]["session_id"]
            assert client.post(
                f"/api/ai/blindtest/{sid_r23}/vote",
                json={"winner": "left", "notes": "请联系alice@example.org获取数据 与 张三@example.org"},
            ).status_code == 200
            votes_r23 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
            assert "alice@example.org" not in votes_r23 and "张三@example.org" not in votes_r23
            exp_r23 = client.post(
                f"/api/ai/blindtest/{sid_r23}/export-case",
                json={"user_consent": True, "rois": [{"x": 8, "y": 8, "w": 32, "h": 32, "label": "ROI"}], "include_full_frames": True},
            )
            assert exp_r23.status_code == 200, exp_r23.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_r23.json()['case_id']}.zip", "r") as zf:
                man_r23 = zf.read("manifest.json").decode("utf-8")
                assert "alice@example.org" not in man_r23 and "张三@example.org" not in man_r23
                parsed_r23 = json.loads(man_r23)
                assert parsed_r23["candidate_a"]["label"] == "请联系[redacted]获取数据"
                assert parsed_r23["candidate_b"]["label"] == "[redacted]"
                for member in (parsed_r23["rois"][0]["members"]["source"], "full_source.fits"):
                    with fits.open(io.BytesIO(zf.read(member))) as hdul:
                        assert "OBJECT" not in hdul[0].header and "TELESCOP" not in hdul[0].header
        finally:
            workspace.delete_doc(d_src_r23.id)

        # 27. R23-P1-03 & R23-P1-04: uint64 FITS (BZERO=2**63) & signed int16/int32 TIFF match baseline 41c41e1 identically
        import tifffile

        u64_const = np.full((16, 16), 65535, dtype=np.uint64)
        u64_buf = io.BytesIO()
        fits.PrimaryHDU(u64_const).writeto(u64_buf)
        dec_u64_c, _ = load_image_bytes("u64_const.fits", u64_buf.getvalue())
        assert abs(float(dec_u64_c[0, 0]) - 1.0) < 1e-6

        u64_ramp = np.full((16, 16), 32768, dtype=np.uint64)
        u64_ramp[0, 0] = 65535
        u64_rbuf = io.BytesIO()
        fits.PrimaryHDU(u64_ramp).writeto(u64_rbuf)
        dec_u64_r, _ = load_image_bytes("u64_ramp.fits", u64_rbuf.getvalue())
        assert abs(float(dec_u64_r[8, 8]) - 32768.0 / 65535.0) < 1e-5 and abs(float(dec_u64_r[0, 0]) - 1.0) < 1e-6

        i16_tif = np.full((16, 16), 1000, dtype=np.int16)
        i16_tif[0, 0] = 2000
        tb1 = io.BytesIO()
        tifffile.imwrite(tb1, i16_tif)
        dec_i16_t, _ = load_image_bytes("signed_i16.tif", tb1.getvalue())
        assert abs(float(dec_i16_t[8, 8]) - (1000.0 + 32768.0) / 65535.0) < 1e-5

        i32_tif = np.full((16, 16), 1000, dtype=np.int32)
        i32_tif[0, 0] = 2000
        tb2 = io.BytesIO()
        tifffile.imwrite(tb2, i32_tif)
        dec_i32_t, _ = load_image_bytes("signed_i32.tif", tb2.getvalue())
        assert abs(float(dec_i32_t[8, 8]) - 0.0) < 1e-6 and abs(float(dec_i32_t[0, 0]) - 1.0) < 1e-6

        # 28. R23-P1-05: Blind-test ROI export with free-text PIXSCALE="60 arcsec/pix" preserves transformed celestial TAN WCS (CRPIX1 shifts cleanly instead of vanishing)
        big_src = _make_star_field(seed=93, h=160, w=200)
        tan_hdr_txt = {
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRVAL1": 83.822,
            "CRVAL2": -5.391,
            "CRPIX1": 160.5,
            "CRPIX2": 100.5,
            "CD1_1": -0.0005,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 0.0005,
            "PIXSCALE": "60 arcsec/pix",
        }
        d_ps_s = workspace.create_document("r23_ps_s.fits", big_src.copy(), header=dict(tan_hdr_txt))
        d_ps_a = workspace.create_document("r23_ps_a.fits", np.clip(big_src * 0.95, 0.0, 1.0), header=dict(tan_hdr_txt))
        d_ps_b = workspace.create_document("r23_ps_b.fits", np.clip(big_src * 0.90, 0.0, 1.0), header=dict(tan_hdr_txt))
        try:
            cr_ps = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_ps_s.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_ps_a.id,
                    "candidate_b_doc_id": d_ps_b.id,
                    "blind": False,
                },
            )
            assert cr_ps.status_code == 200
            sid_ps = cr_ps.json()["session"]["session_id"]
            exp_ps = client.post(
                f"/api/ai/blindtest/{sid_ps}/export-case",
                json={"user_consent": True, "context_pad_px": 0, "rois": [{"x": 120, "y": 80, "w": 64, "h": 64, "label": "Corner"}]},
            )
            assert exp_ps.status_code == 200, exp_ps.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_ps.json()['case_id']}.zip", "r") as zf:
                man_ps = json.loads(zf.read("manifest.json").decode("utf-8"))
                for role in ("source", "candidate_a", "candidate_b"):
                    with fits.open(io.BytesIO(zf.read(man_ps["rois"][0]["members"][role]))) as hdul:
                        rh = hdul[0].header
                        assert rh.get("CTYPE1") == "RA---TAN"
                        assert abs(float(rh["CRPIX1"]) - 40.5) < 1e-3
        finally:
            workspace.delete_doc(d_ps_s.id)
            workspace.delete_doc(d_ps_a.id)
            workspace.delete_doc(d_ps_b.id)

        # 29. R24-P1-01: Float64 FITS & TIFF with [0, 0.75, 1, 1.50000001] match 41c41e1 peak 1.0 (NOT 0.0000228885)
        f64_arr = np.array(
            [
                [0.0, 0.75, 1.0, 1.50000001],
                [0.25, 0.5, 1.0, 1.25],
                [0.0, 0.5, 0.75, 1.0],
                [0.1, 0.2, 0.3, 0.4],
            ],
            dtype=np.float64,
        )
        fb_f64 = io.BytesIO()
        fits.PrimaryHDU(f64_arr).writeto(fb_f64)
        dec_f64_f, _ = load_image_bytes("edge_f64.fits", fb_f64.getvalue())
        assert abs(float(np.max(dec_f64_f)) - 1.0) < 1e-6
        assert abs(float(dec_f64_f[0, 1]) - 0.5) < 1e-5
        tb_f64 = io.BytesIO()
        tifffile.imwrite(tb_f64, f64_arr)
        dec_f64_t, _ = load_image_bytes("edge_f64.tif", tb_f64.getvalue())
        assert abs(float(np.max(dec_f64_t)) - 1.0) < 1e-6

        # 30. R24-P1-02, R24-P1-03, R24-P1-04: Quoted-local emails, hyphen-suffixed emails, CJK-prefixed paths, and PII inside rig_meta keys are scrubbed everywhere (while benign CJK slash labels stay intact)
        r24_hdr = {
            "OBJECT": '"Alice Smith"@example.org 拍摄路径/data/alice/obs/M42.fits',
            "WCSNAME": "alice@example.org-2026-01-01",
            "FILTER": "Ha/OIII",
        }
        d_p24_s = workspace.create_document("r24_pii_s.fits", src.copy(), header=dict(r24_hdr))
        d_p24_a = workspace.create_document("r24_pii_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(r24_hdr))
        d_p24_b = workspace.create_document("r24_pii_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(r24_hdr))
        try:
            cr_p24 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_p24_s.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_p24_a.id,
                    "candidate_b_doc_id": d_p24_b.id,
                    "candidate_a_label": '拍摄路径/data/alice/obs/M42.fits',
                    "candidate_b_label": '窄带/单通道 "Alice Smith"@example.org',
                    "blind": False,
                    "rig_meta": {
                        "contact_test@example.org": "ok",
                        "dir_/Users/Alice/M42.fits": "alice@example.org-2026-01-01",
                    },
                },
            )
            assert cr_p24.status_code == 200, cr_p24.text
            sid_p24 = cr_p24.json()["session"]["session_id"]
            vt_p24 = client.post(
                f"/api/ai/blindtest/{sid_p24}/vote",
                json={
                    "winner": "left",
                    "notes": '"Alice Smith"@example.org alice@example.org-2026-01-01 拍摄路径/data/alice/obs/M42.fits 窄带/单通道',
                    "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": "拍摄路径/data/alice/obs/M42.fits"}],
                    "rig_meta": {"extra_test@example.org": "v2"},
                },
            )
            assert vt_p24.status_code == 200, vt_p24.text
            votes_txt = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
            for forbidden in ("Alice Smith", "example.org", "/data/alice", "/Users/Alice", "test@example"):
                assert forbidden not in votes_txt, f"Leaked {forbidden!r} in votes.jsonl"
            assert "窄带/单通道" in votes_txt
            assert '"[redacted]": "v2"' in votes_txt or '"dir_M42.fits"' in votes_txt

            exp_p24 = client.post(
                f"/api/ai/blindtest/{sid_p24}/export-case",
                json={"user_consent": True, "include_full_frames": True},
            )
            assert exp_p24.status_code == 200, exp_p24.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_p24.json()['case_id']}.zip", "r") as zf:
                man_txt = zf.read("manifest.json").decode("utf-8")
                for forbidden in ("Alice Smith", "example.org", "/data/alice", "/Users/Alice", "test@example"):
                    assert forbidden not in man_txt, f"Leaked {forbidden!r} in manifest.json"
                assert "窄带/单通道" in man_txt
                for fits_name in ("full_source.fits", json.loads(man_txt)["rois"][0]["members"]["source"]):
                    with fits.open(io.BytesIO(zf.read(fits_name))) as hdul:
                        hdr_blob = str(hdul[0].header)
                        for forbidden in ("Alice Smith", "example.org", "/data/alice", "/Users/Alice"):
                            assert forbidden not in hdr_blob, f"Leaked {forbidden!r} in {fits_name}"
                        assert hdul[0].header.get("FILTER") == "Ha/OIII"
        finally:
            workspace.delete_doc(d_p24_s.id)
            workspace.delete_doc(d_p24_a.id)
            workspace.delete_doc(d_p24_b.id)

        # 31. R24-P1-05: Alternate-only celestial grids match cleanly (wcs_grid_mismatch=False), while primary LINEAR + 20px shifted alternate A celestial grids detect mismatch (wcs_grid_mismatch=True)
        alt_base = {
            "CTYPE1A": "RA---TAN",
            "CTYPE2A": "DEC--TAN",
            "CUNIT1A": "deg",
            "CUNIT2A": "deg",
            "CRVAL1A": 83.822,
            "CRVAL2A": -5.391,
            "CRPIX1A": 180.5,
            "CRPIX2A": 100.5,
            "CD1_1A": -0.0005,
            "CD1_2A": 0.0,
            "CD2_1A": 0.0,
            "CD2_2A": 0.0005,
        }
        lin_alt_s = {**alt_base, "CTYPE1": "LINEAR", "CTYPE2": "LINEAR", "CRPIX1": 1.0, "CRPIX2": 1.0, "CRVAL1": 0.0, "CRVAL2": 0.0, "CDELT1": 1.0, "CDELT2": 1.0}
        lin_alt_shift = {**lin_alt_s, "CRPIX1A": 200.5}
        d_alt_s = workspace.create_document("r24_alt_s.fits", src.copy(), header=dict(alt_base))
        d_alt_a = workspace.create_document("r24_alt_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(alt_base))
        d_alt_b = workspace.create_document("r24_alt_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(alt_base))
        d_lin_s = workspace.create_document("r24_lin_s.fits", src.copy(), header=dict(lin_alt_s))
        d_lin_a = workspace.create_document("r24_lin_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(lin_alt_shift))
        d_lin_b = workspace.create_document("r24_lin_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(lin_alt_s))
        try:
            cr_alt = client.post(
                "/api/ai/blindtest/create",
                json={"source_doc_id": d_alt_s.id, "task": "denoise", "candidate_a_doc_id": d_alt_a.id, "candidate_b_doc_id": d_alt_b.id, "blind": False},
            )
            assert cr_alt.status_code == 200
            exp_alt = client.post(f"/api/ai/blindtest/{cr_alt.json()['session']['session_id']}/export-case", json={"user_consent": True})
            assert exp_alt.status_code == 200
            with zipfile.ZipFile(mgr.export_dir / f"{exp_alt.json()['case_id']}.zip", "r") as zf:
                man_alt = json.loads(zf.read("manifest.json").decode("utf-8"))
                assert man_alt["candidate_a"]["wcs_grid_mismatch"] is False
                assert man_alt["candidate_b"]["wcs_grid_mismatch"] is False

            cr_lin = client.post(
                "/api/ai/blindtest/create",
                json={"source_doc_id": d_lin_s.id, "task": "denoise", "candidate_a_doc_id": d_lin_a.id, "candidate_b_doc_id": d_lin_b.id, "blind": False},
            )
            assert cr_lin.status_code == 200
            exp_lin = client.post(f"/api/ai/blindtest/{cr_lin.json()['session']['session_id']}/export-case", json={"user_consent": True})
            assert exp_lin.status_code == 200
            with zipfile.ZipFile(mgr.export_dir / f"{exp_lin.json()['case_id']}.zip", "r") as zf:
                man_lin = json.loads(zf.read("manifest.json").decode("utf-8"))
                assert man_lin["candidate_a"]["wcs_grid_mismatch"] is True
                assert man_lin["candidate_b"]["wcs_grid_mismatch"] is False
        finally:
            for d_tmp in (d_alt_s, d_alt_a, d_alt_b, d_lin_s, d_lin_a, d_lin_b):
                workspace.delete_doc(d_tmp.id)

        # 32. R25-P0-01 (blind-test SIP interior bulge): 1024x1024 4th-order SIP whose difference vanishes at 3x3 grid points but shifts interior ROI by ~6.5 px MUST report wcs_grid_mismatch=True
        sip_1k_base = {
            "CTYPE1": "RA---TAN-SIP",
            "CTYPE2": "DEC--TAN-SIP",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRVAL1": 83.822,
            "CRVAL2": -5.391,
            "CRPIX1": 512.5,
            "CRPIX2": 512.5,
            "CD1_1": -0.0005,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 0.0005,
            "A_ORDER": 4,
            "B_ORDER": 4,
            "A_2_0": 0.0,
            "A_4_0": 0.0,
            "B_0_2": 1e-7,
        }
        # Polynomial f(u) = c*(u^2 - 511.5^2)*u^2 vanishes at u = -511.5, 0, +511.5 (all 9 points of a 3x3 grid!) while peaking at u = +-511.5/sqrt(2) (~6.5 px!)
        u_edge = 511.5
        c4 = 6.5 / ((u_edge ** 2 / 2.0) ** 2)
        sip_1k_bulge = {**sip_1k_base, "A_2_0": -c4 * (u_edge ** 2), "A_4_0": c4}
        from backend.engine.ai_blindtest import _wcs_grids_compatible

        assert _wcs_grids_compatible(sip_1k_base, sip_1k_bulge, image_shape=(1024, 1024)) is False
        assert _wcs_grids_compatible(sip_1k_base, sip_1k_base, image_shape=(1024, 1024)) is True

        # 33. R25-P1-01 & R25-P1-02: Dotted-date emails, quoted emails with embedded '@', and pure-CJK relative paths scrubbed across votes, manifest, rig_meta keys, and all exported FITS
        r25_hdr = {
            "OBJECT": 'Contact "alice@lab"@example.org 拍摄路径/资料/张三/天文/M42.fits',
            "WCSNAME": "alice@example.org.2026-12-27",
            "FILTER": "Ha/OIII",
        }
        d_p25_s = workspace.create_document("r25_pii_s.fits", src.copy(), header=dict(r25_hdr))
        d_p25_a = workspace.create_document("r25_pii_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(r25_hdr))
        d_p25_b = workspace.create_document("r25_pii_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(r25_hdr))
        try:
            cr_p25 = client.post(
                "/api/ai/blindtest/create",
                json={
                    "source_doc_id": d_p25_s.id,
                    "task": "denoise",
                    "candidate_a_doc_id": d_p25_a.id,
                    "candidate_b_doc_id": d_p25_b.id,
                    "candidate_a_label": "拍摄路径/资料/张三/天文/M42.fits",
                    "candidate_b_label": 'Contact "alice@lab"@example.org',
                    "blind": False,
                    "rig_meta": {
                        "拍摄路径/资料/张三/天文/M42.fits": "alice@example.org.2026-12-27",
                    },
                },
            )
            assert cr_p25.status_code == 200, cr_p25.text
            sid_p25 = cr_p25.json()["session"]["session_id"]
            vt_p25 = client.post(
                f"/api/ai/blindtest/{sid_p25}/vote",
                json={
                    "winner": "left",
                    "notes": 'alice@example.org.2026-12-27 Contact "alice@lab"@example.org 拍摄路径/资料/张三/天文/M42.fits L/R/G/B 窄带/单通道',
                    "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": "拍摄路径/资料/张三/天文/M42.fits"}],
                },
            )
            assert vt_p25.status_code == 200, vt_p25.text
            v25_txt = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
            for forbidden in ("example.org", "alice@lab", "拍摄路径", "资料/张三", "张三"):
                assert forbidden not in v25_txt, f"Leaked {forbidden!r} in votes.jsonl"
            assert "L/R/G/B" in v25_txt and "窄带/单通道" in v25_txt

            exp_p25 = client.post(
                f"/api/ai/blindtest/{sid_p25}/export-case",
                json={"user_consent": True, "include_full_frames": True},
            )
            assert exp_p25.status_code == 200, exp_p25.text
            with zipfile.ZipFile(mgr.export_dir / f"{exp_p25.json()['case_id']}.zip", "r") as zf:
                man25_txt = zf.read("manifest.json").decode("utf-8")
                for forbidden in ("example.org", "alice@lab", "拍摄路径", "资料/张三", "张三"):
                    assert forbidden not in man25_txt, f"Leaked {forbidden!r} in manifest.json"
                man25 = json.loads(man25_txt)
                for f_name in (
                    "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                    man25["rois"][0]["members"]["source"],
                    man25["rois"][0]["members"]["candidate_a"],
                    man25["rois"][0]["members"]["candidate_b"],
                ):
                    with fits.open(io.BytesIO(zf.read(f_name))) as hdul:
                        hb = str(hdul[0].header)
                        for forbidden in ("example.org", "alice@lab", "拍摄路径", "张三"):
                            assert forbidden not in hb, f"Leaked {forbidden!r} in {f_name}"
                        assert hdul[0].header.get("FILTER") == "Ha/OIII"
        finally:
            workspace.delete_doc(d_p25_s.id)
            workspace.delete_doc(d_p25_a.id)
            workspace.delete_doc(d_p25_b.id)

        # 34. R25-P1-03: Multi-sample uint16 RGB TIFF uploads (4, 5, and 6 samples with unassociated alpha + unspecified ExtraSamples) return HTTP 200 and recover exact RGB pixels
        for spp in (4, 5, 6):
            rng_t = np.random.default_rng(250 + spp)
            raw_ms = rng_t.integers(0, 65536, size=(128, 256, spp), dtype=np.uint16)
            extras = [2] + [0] * (spp - 4)
            tbuf_ms = io.BytesIO()
            tifffile.imwrite(tbuf_ms, raw_ms, photometric="rgb", extrasamples=extras)
            up_ms = client.post(
                "/api/documents/upload",
                files={"file": (f"multisample_{spp}.tif", tbuf_ms.getvalue(), "image/tiff")},
            )
            assert up_ms.status_code == 200, f"spp={spp} failed: {up_ms.text}"
            up_id = up_ms.json()["document"]["id"]
            try:
                expected_rgb = raw_ms[..., :3].astype(np.float32) / 65535.0
                np.testing.assert_allclose(workspace.get_doc(up_id).data, expected_rgb, atol=1e-7)
            finally:
                workspace.delete_doc(up_id)

        # 35. R26-P0-04: 9th-order SIP polynomial 75*t^3*(t^2-1)*(t^2-0.6)*(t^2-0.28) on 1001x1001 image exporting ROI (0,400,201,201) MUST report wcs_grid_mismatch=True
        # Expand 75*t^3*(t^2-1)*(t^2-0.6)*(t^2-0.28) = 75*(t^9 - 1.88*t^7 + 1.048*t^5 - 0.168*t^3), where t = u/500
        sip_r26_base = {
            "CTYPE1": "RA---TAN-SIP",
            "CTYPE2": "DEC--TAN-SIP",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRVAL1": 83.822,
            "CRVAL2": -5.391,
            "CRPIX1": 501.0,
            "CRPIX2": 501.0,
            "CD1_1": -0.0005,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 0.0005,
            "A_ORDER": 9,
            "B_ORDER": 2,
            "B_0_2": 0.0,
        }
        sip_r26_9th = {
            **sip_r26_base,
            "A_3_0": -75.0 * 0.168 / (500.0 ** 3),
            "A_5_0": 75.0 * 1.048 / (500.0 ** 5),
            "A_7_0": -75.0 * 1.88 / (500.0 ** 7),
            "A_9_0": 75.0 / (500.0 ** 9),
        }
        assert _wcs_grids_compatible(
            sip_r26_base,
            sip_r26_9th,
            image_shape=(1001, 1001),
            rois=[{"x": 0, "y": 400, "w": 201, "h": 201}],
        ) is False

        # 36. R26-P1-01: Multi-channel (4, 5, 6) planar float32 XISF upload & re-export preserves all channels losslessly matching 41c41e1
        from backend.engine.io_handler import export_image_bytes

        for n_ch in (4, 5, 6):
            rng_x = np.random.default_rng(260 + n_ch)
            x_arr = rng_x.uniform(0.05, 0.95, size=(128, 256, n_ch)).astype(np.float32)
            x_raw, _, _ = export_image_bytes(x_arr, {}, fmt="xisf")
            up_x = client.post(
                "/api/documents/upload",
                files={"file": (f"multi_{n_ch}.xisf", x_raw, "application/octet-stream")},
            )
            assert up_x.status_code == 200, f"XISF ch={n_ch} failed: {up_x.text}"
            x_id = up_x.json()["document"]["id"]
            try:
                assert workspace.get_doc(x_id).data.shape == (128, 256, n_ch)
                np.testing.assert_allclose(workspace.get_doc(x_id).data, x_arr, atol=1e-6)
                re_x = client.get(f"/api/documents/{x_id}/export?fmt=xisf")
                assert re_x.status_code == 200
                re_arr, _ = load_image_bytes(f"re_{n_ch}.xisf", re_x.content)
                assert re_arr.shape == (128, 256, n_ch)
                np.testing.assert_allclose(re_arr, x_arr, atol=1e-6)
            finally:
                workspace.delete_doc(x_id)

        # 37. R26-P1-02: Multi-sample uint16 RGB TIFF (5 & 6 samples) WITH embedded quarter-res thumbnail (subfiletype=1) returns HTTP 200 and exact RGB
        for spp in (5, 6):
            rng_th = np.random.default_rng(270 + spp)
            main_ms = rng_th.integers(0, 65536, size=(128, 256, spp), dtype=np.uint16)
            thumb_rgb = rng_th.integers(0, 65536, size=(32, 64, 3), dtype=np.uint16)
            extras = [2] + [0] * (spp - 4)
            tbuf_th = io.BytesIO()
            with tifffile.TiffWriter(tbuf_th) as tw:
                tw.write(main_ms, photometric="rgb", extrasamples=extras)
                tw.write(thumb_rgb, photometric="rgb", subfiletype=1)
            up_th = client.post(
                "/api/documents/upload",
                files={"file": (f"thumb_ms_{spp}.tif", tbuf_th.getvalue(), "image/tiff")},
            )
            assert up_th.status_code == 200, f"thumb spp={spp} failed: {up_th.text}"
            th_id = up_th.json()["document"]["id"]
            try:
                np.testing.assert_allclose(
                    workspace.get_doc(th_id).data,
                    main_ms[..., :3].astype(np.float32) / 65535.0,
                    atol=1e-7,
                )
            finally:
                workspace.delete_doc(th_id)

        # 38. R26-P1-03 & R26-P1-04: Dotted-alnum emails, IPv4 literal emails, spaced relative paths (ASCII & CJK), and .astrolab paths scrubbed across votes, manifest, and all 6 FITS exports
        r26_cases = [
            ("Contact alice@example.org.M42", ("example.org", "alice@")),
            ("alice@[192.0.2.1]", ("192.0.2.1", "alice@")),
            ("obs/Alice Smith/M42.fits", ("Alice Smith", "obs/")),
            ("raw/alice/M42.astrolab", ("raw/alice",)),
            ("raw/田中 太郎/M42.fits", ("田中 太郎", "raw/")),
        ]
        for idx_c, (payload_str, forbiddens) in enumerate(r26_cases):
            is_ascii = payload_str.isascii()
            hdr_c = {"WCSNAME": payload_str, "FILTER": "Ha/OIII"} if is_ascii else {"FILTER": "Ha/OIII"}
            d_cs = workspace.create_document(f"r26_c{idx_c}_s.fits", src.copy(), header=dict(hdr_c))
            d_ca = workspace.create_document(f"r26_c{idx_c}_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(hdr_c))
            d_cb = workspace.create_document(f"r26_c{idx_c}_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(hdr_c))
            try:
                cr_c = client.post(
                    "/api/ai/blindtest/create",
                    json={
                        "source_doc_id": d_cs.id,
                        "task": "denoise",
                        "candidate_a_doc_id": d_ca.id,
                        "candidate_b_doc_id": d_cb.id,
                        "candidate_a_label": payload_str,
                        "blind": False,
                    },
                )
                assert cr_c.status_code == 200
                sid_c = cr_c.json()["session"]["session_id"]
                assert client.post(
                    f"/api/ai/blindtest/{sid_c}/vote",
                    json={"winner": "left", "notes": payload_str, "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": payload_str}]},
                ).status_code == 200
                v_all = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
                for fb in forbiddens:
                    assert fb not in v_all, f"Leaked {fb!r} for {payload_str!r} in votes.jsonl"
                exp_c = client.post(f"/api/ai/blindtest/{sid_c}/export-case", json={"user_consent": True, "include_full_frames": True})
                assert exp_c.status_code == 200
                with zipfile.ZipFile(mgr.export_dir / f"{exp_c.json()['case_id']}.zip", "r") as zf:
                    m_c = zf.read("manifest.json").decode("utf-8")
                    for fb in forbiddens:
                        assert fb not in m_c, f"Leaked {fb!r} for {payload_str!r} in manifest.json"
                    parsed_c = json.loads(m_c)
                    for fn in (
                        "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                        parsed_c["rois"][0]["members"]["source"],
                        parsed_c["rois"][0]["members"]["candidate_a"],
                        parsed_c["rois"][0]["members"]["candidate_b"],
                    ):
                        with fits.open(io.BytesIO(zf.read(fn))) as hdul:
                            hs = str(hdul[0].header)
                            for fb in forbiddens:
                                assert fb not in hs, f"Leaked {fb!r} for {payload_str!r} in {fn}"
            finally:
                workspace.delete_doc(d_cs.id)
                workspace.delete_doc(d_ca.id)
                workspace.delete_doc(d_cb.id)

        # 39. R27-P0-01 (blind-test real 3-HDU DET2IM payload mismatch): Identical primary headers & pixels but DET2IM (+20,0) vs (0,0) HDUs MUST report wcs_grid_mismatch=True
        def _make_3hdu_det2im(img_arr: np.ndarray, dx_val: float) -> bytes:
            ph = fits.Header()
            ph["CTYPE1"] = "RA---TAN"
            ph["CTYPE2"] = "DEC--TAN"
            ph["CUNIT1"] = "deg"
            ph["CUNIT2"] = "deg"
            ph["CRVAL1"] = 83.822
            ph["CRVAL2"] = -5.391
            ph["CRPIX1"] = 180.5
            ph["CRPIX2"] = 100.5
            ph["CD1_1"] = -0.0005
            ph["CD1_2"] = 0.0
            ph["CD2_1"] = 0.0
            ph["CD2_2"] = 0.0005
            ph["D2IMDIS1"] = "Lookup"
            ph["D2IMDIS2"] = "Lookup"
            ph["D2IM1.EXTVER"] = 1
            ph["D2IM2.EXTVER"] = 2
            hdu0 = fits.PrimaryHDU(np.transpose(img_arr, (2, 0, 1)), header=ph)
            hdu1 = fits.ImageHDU(np.full((2, 2), dx_val, dtype=np.float32), name="D2IMARR", ver=1)
            hdu2 = fits.ImageHDU(np.zeros((2, 2), dtype=np.float32), name="D2IMARR", ver=2)
            out_b = io.BytesIO()
            fits.HDUList([hdu0, hdu1, hdu2]).writeto(out_b)
            return out_b.getvalue()

        d2_raw_20 = _make_3hdu_det2im(src, 20.0)
        d2_raw_0 = _make_3hdu_det2im(src, 0.0)
        arr_20, hdr_20 = load_image_bytes("d2_20.fits", d2_raw_20)
        arr_0, hdr_0 = load_image_bytes("d2_0.fits", d2_raw_0)
        assert _wcs_grids_compatible(hdr_20, hdr_20, image_shape=src.shape[:2]) is True
        assert _wcs_grids_compatible(hdr_20, hdr_0, image_shape=src.shape[:2]) is False

        # 40. R27-P0-03 (blind-test fine-scale 10 px displacement): CRVAL 180.0 vs 180.00000001 with CD=-1e-9 deg/px MUST report wcs_grid_mismatch=True
        fine_a = {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
            "CRPIX1": 180.5, "CRPIX2": 120.5, "CRVAL1": 180.0, "CRVAL2": 0.0,
            "CD1_1": -1e-9, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 1e-9,
        }
        fine_b = {**fine_a, "CRVAL1": 180.00000001}
        assert _wcs_grids_compatible(
            fine_a, fine_b, image_shape=(240, 320), rois=[{"x": 70, "y": 60, "w": 160, "h": 120}]
        ) is False
        assert _wcs_grids_compatible(
            fine_a, fine_a, image_shape=(240, 320), rois=[{"x": 70, "y": 60, "w": 160, "h": 120}]
        ) is True

        # 41. R27-P1-01: Single-frame TYXS / TZYXS multisample RGB TIFFs (n=5, 6, with & without thumbnail) return HTTP 200 and exact RGB
        for spp in (5, 6):
            for axes_str, shape_nd in (("TYXS", (1, 128, 256, spp)), ("TZYXS", (1, 1, 128, 256, spp))):
                for with_thumb in (False, True):
                    rng_tz = np.random.default_rng(280 + spp + len(axes_str) + int(with_thumb))
                    raw_tz = rng_tz.integers(0, 65536, size=shape_nd, dtype=np.uint16)
                    extras = [2] + [0] * (spp - 4)
                    tbuf_tz = io.BytesIO()
                    with tifffile.TiffWriter(tbuf_tz) as tw:
                        tw.write(raw_tz, photometric="rgb", extrasamples=extras, metadata={"axes": axes_str})
                        if with_thumb:
                            tw.write(rng_tz.integers(0, 65536, size=(32, 64, 3), dtype=np.uint16), photometric="rgb", subfiletype=1)
                    up_tz = client.post(
                        "/api/documents/upload",
                        files={"file": (f"{axes_str}_{spp}_{int(with_thumb)}.tif", tbuf_tz.getvalue(), "image/tiff")},
                    )
                    assert up_tz.status_code == 200, f"{axes_str} spp={spp} thumb={with_thumb} failed: {up_tz.text}"
                    tz_id = up_tz.json()["document"]["id"]
                    try:
                        expected_tz = np.squeeze(raw_tz)[..., :3].astype(np.float32) / 65535.0
                        np.testing.assert_allclose(workspace.get_doc(tz_id).data, expected_tz, atol=1e-7)
                    finally:
                        workspace.delete_doc(tz_id)

        # 42. R27-P1-02: Two-sample minisblack TIFFs (extrasamples=[0] or [2], with & without thumbnail) return HTTP 200 and preserve both channels through FITS export
        for ex_val in (0, 2):
            for with_thumb in (False, True):
                rng_2c = np.random.default_rng(290 + ex_val + int(with_thumb))
                raw_2c = rng_2c.integers(0, 65536, size=(128, 256, 2), dtype=np.uint16)
                tbuf_2c = io.BytesIO()
                with tifffile.TiffWriter(tbuf_2c) as tw:
                    tw.write(raw_2c, photometric="minisblack", extrasamples=[ex_val])
                    if with_thumb:
                        tw.write(rng_2c.integers(0, 65536, size=(32, 64), dtype=np.uint16), photometric="minisblack", subfiletype=1)
                up_2c = client.post(
                    "/api/documents/upload",
                    files={"file": (f"gray2_{ex_val}_{int(with_thumb)}.tif", tbuf_2c.getvalue(), "image/tiff")},
                )
                assert up_2c.status_code == 200, f"gray2 ex={ex_val} thumb={with_thumb} failed: {up_2c.text}"
                id_2c = up_2c.json()["document"]["id"]
                try:
                    expected_2c = raw_2c.astype(np.float32) / 65535.0
                    np.testing.assert_allclose(workspace.get_doc(id_2c).data, expected_2c, atol=1e-7)
                    exp_2c = client.get(f"/api/documents/{id_2c}/export?fmt=fits")
                    assert exp_2c.status_code == 200
                    re_2c, _ = load_image_bytes("re_2c.fits", exp_2c.content)
                    assert re_2c.shape == (128, 256, 2)
                    np.testing.assert_allclose(re_2c, expected_2c, atol=1e-7)
                finally:
                    workspace.delete_doc(id_2c)

        # 43. R27-P1-03 & R27-P1-04: Lowercase IPv6 literal emails & relative paths with apostrophes/parentheses scrubbed across votes, manifest, and all 6 FITS exports
        for idx_r27, (p27, f27) in enumerate([
            ("alice@[ipv6:2001:db8::1]", ("2001:db8", "alice@")),
            ("obs/Alice O'Neil/M42.fits", ("Alice O'Neil", "obs/")),
            ("raw/alice/M42 (L).fits", ("raw/alice",)),
        ]):
            hdr_27 = {"WCSNAME": p27, "FILTER": "Ha/OIII"}
            d_27s = workspace.create_document(f"r27_p{idx_r27}_s.fits", src.copy(), header=dict(hdr_27))
            d_27a = workspace.create_document(f"r27_p{idx_r27}_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(hdr_27))
            d_27b = workspace.create_document(f"r27_p{idx_r27}_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(hdr_27))
            try:
                cr_27 = client.post(
                    "/api/ai/blindtest/create",
                    json={
                        "source_doc_id": d_27s.id, "task": "denoise",
                        "candidate_a_doc_id": d_27a.id, "candidate_b_doc_id": d_27b.id,
                        "candidate_a_label": p27, "blind": False,
                    },
                )
                assert cr_27.status_code == 200
                sid_27 = cr_27.json()["session"]["session_id"]
                assert client.post(
                    f"/api/ai/blindtest/{sid_27}/vote",
                    json={"winner": "tie", "notes": p27, "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": p27}]},
                ).status_code == 200
                v27 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
                for fb in f27:
                    assert fb not in v27, f"Leaked {fb!r} for {p27!r} in votes.jsonl"
                exp_27 = client.post(f"/api/ai/blindtest/{sid_27}/export-case", json={"user_consent": True, "include_full_frames": True})
                assert exp_27.status_code == 200
                with zipfile.ZipFile(mgr.export_dir / f"{exp_27.json()['case_id']}.zip", "r") as zf:
                    m27 = zf.read("manifest.json").decode("utf-8")
                    for fb in f27:
                        assert fb not in m27, f"Leaked {fb!r} for {p27!r} in manifest.json"
                    parsed_27 = json.loads(m27)
                    for fn in (
                        "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                        parsed_27["rois"][0]["members"]["source"],
                        parsed_27["rois"][0]["members"]["candidate_a"],
                        parsed_27["rois"][0]["members"]["candidate_b"],
                    ):
                        with fits.open(io.BytesIO(zf.read(fn))) as hdul:
                            hs27 = str(hdul[0].header)
                            for fb in f27:
                                assert fb not in hs27, f"Leaked {fb!r} for {p27!r} in {fn}"
            finally:
                workspace.delete_doc(d_27s.id)
                workspace.delete_doc(d_27a.id)
                workspace.delete_doc(d_27b.id)

        # 44. R28-P1-01 & R28-P1-02: Contiguous uint16 minisblack TIFF (128,256,5/6 with/without thumbnail) AND interleaved float32 FITS (128,256,5/6, CTYPE1=CHANNEL) return HTTP 200 and exact first 3 channels
        for spp in (5, 6):
            for with_thumb in (False, True):
                rng_mb = np.random.default_rng(300 + spp + int(with_thumb))
                raw_mb = rng_mb.integers(0, 65536, size=(128, 256, spp), dtype=np.uint16)
                tbuf_mb = io.BytesIO()
                with tifffile.TiffWriter(tbuf_mb) as tw:
                    tw.write(raw_mb, photometric="minisblack", extrasamples=[0] * (spp - 1))
                    if with_thumb:
                        tw.write(rng_mb.integers(0, 65536, size=(32, 64), dtype=np.uint16), photometric="minisblack", subfiletype=1)
                up_mb = client.post(
                    "/api/documents/upload",
                    files={"file": (f"mb_{spp}_{int(with_thumb)}.tif", tbuf_mb.getvalue(), "image/tiff")},
                )
                assert up_mb.status_code == 200, f"minisblack spp={spp} thumb={with_thumb} failed: {up_mb.text}"
                mb_id = up_mb.json()["document"]["id"]
                try:
                    np.testing.assert_allclose(workspace.get_doc(mb_id).data, raw_mb[..., :3].astype(np.float32) / 65535.0, atol=1e-7)
                finally:
                    workspace.delete_doc(mb_id)

            rng_fi = np.random.default_rng(310 + spp)
            arr_fi = rng_fi.uniform(0.05, 0.95, size=(128, 256, spp)).astype(np.float32)
            fh_fi = fits.Header()
            fh_fi["CTYPE1"] = "CHANNEL"
            fbuf_fi = io.BytesIO()
            fits.PrimaryHDU(arr_fi, header=fh_fi).writeto(fbuf_fi)
            up_fi = client.post(
                "/api/documents/upload",
                files={"file": (f"interleaved_{spp}.fits", fbuf_fi.getvalue(), "application/fits")},
            )
            assert up_fi.status_code == 200, f"interleaved FITS spp={spp} failed: {up_fi.text}"
            fi_id = up_fi.json()["document"]["id"]
            try:
                np.testing.assert_allclose(workspace.get_doc(fi_id).data, arr_fi[..., :3], atol=1e-7)
            finally:
                workspace.delete_doc(fi_id)

        # 45. R28-P1-03 & R28-P1-04: Adjacent-tag/bracket/comma relative paths, RFC 5322 atext emails (!, ?), and percent-encoded decomposed Unicode domains scrubbed across votes, manifest, and all 6 FITS exports
        for idx_r28, (p28, f28) in enumerate([
            ("raw/alice/M42(L).fits", ("raw/alice",)),
            ("raw/alice/M42 (L)_001.fits", ("raw/alice",)),
            ("raw/alice/M42 [L].fits", ("raw/alice",)),
            ("observations/Smith, Jane/M42.fits", ("Smith, Jane", "observations/")),
            ("alice!@example.org", ("example.org", "alice!")),
            ("alice?@example.org", ("example.org", "alice?")),
            ("alice%40cafe%CC%81.fr", ("café", "cafe%CC", "alice%40", "alice@", ".fr")),
        ]):
            hdr_28 = {"WCSNAME": p28, "FILTER": "Ha/OIII"}
            d_28s = workspace.create_document(f"r28_p{idx_r28}_s.fits", src.copy(), header=dict(hdr_28))
            d_28a = workspace.create_document(f"r28_p{idx_r28}_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(hdr_28))
            d_28b = workspace.create_document(f"r28_p{idx_r28}_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(hdr_28))
            try:
                cr_28 = client.post(
                    "/api/ai/blindtest/create",
                    json={
                        "source_doc_id": d_28s.id, "task": "denoise",
                        "candidate_a_doc_id": d_28a.id, "candidate_b_doc_id": d_28b.id,
                        "candidate_a_label": p28, "blind": False,
                    },
                )
                assert cr_28.status_code == 200
                sid_28 = cr_28.json()["session"]["session_id"]
                assert client.post(
                    f"/api/ai/blindtest/{sid_28}/vote",
                    json={"winner": "tie", "notes": p28, "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": p28}]},
                ).status_code == 200
                v28 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
                for fb in f28:
                    assert fb not in v28, f"Leaked {fb!r} for {p28!r} in votes.jsonl"
                exp_28 = client.post(f"/api/ai/blindtest/{sid_28}/export-case", json={"user_consent": True, "include_full_frames": True})
                assert exp_28.status_code == 200
                with zipfile.ZipFile(mgr.export_dir / f"{exp_28.json()['case_id']}.zip", "r") as zf:
                    m28 = zf.read("manifest.json").decode("utf-8")
                    for fb in f28:
                        assert fb not in m28, f"Leaked {fb!r} for {p28!r} in manifest.json"
                    parsed_28 = json.loads(m28)
                    for fn in (
                        "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                        parsed_28["rois"][0]["members"]["source"],
                        parsed_28["rois"][0]["members"]["candidate_a"],
                        parsed_28["rois"][0]["members"]["candidate_b"],
                    ):
                        with fits.open(io.BytesIO(zf.read(fn))) as hdul:
                            hs28 = str(hdul[0].header)
                            for fb in f28:
                                assert fb not in hs28, f"Leaked {fb!r} for {p28!r} in {fn}"
            finally:
                workspace.delete_doc(d_28s.id)
                workspace.delete_doc(d_28a.id)
                workspace.delete_doc(d_28b.id)

        # 46. R29-P1-01: Interleaved float32 FITS (4, 256, 3) with CTYPE1=CHANNEL preserves all 4 rows and 768 nonzero samples (never transposed to (256, 3, 3))
        arr_r29 = np.zeros((4, 256, 3), dtype=np.float32)
        arr_r29[3, :, :] = np.array([1.0, 0.5, 0.25], dtype=np.float32)
        fh_r29 = fits.Header()
        fh_r29["CTYPE1"] = "CHANNEL"
        fb_r29 = io.BytesIO()
        fits.PrimaryHDU(arr_r29, header=fh_r29).writeto(fb_r29)
        up_r29 = client.post(
            "/api/documents/upload",
            files={"file": ("interleaved_4x256x3.fits", fb_r29.getvalue(), "application/fits")},
        )
        assert up_r29.status_code == 200, up_r29.text
        id_r29 = up_r29.json()["document"]["id"]
        try:
            got_r29 = workspace.get_doc(id_r29).data
            assert got_r29.shape == (4, 256, 3)
            assert int(np.count_nonzero(got_r29)) == 768
            assert abs(float(np.sum(got_r29)) - 448.0) < 1e-4
        finally:
            workspace.delete_doc(id_r29)

        # 47. R29-P1-02 & R29-P1-03: Adjacent-comma paths, filename commas, ISO-8601 dir timestamps, trailing-apostrophe emails (raw & percent-encoded), AND strictly O(N) performance on 2,043-char CJK text
        import time as _time

        t_cjk0 = _time.perf_counter()
        assert _scrub_embedded_paths("天文观测记录测试" * 256) == ("天文观测记录测试" * 256)
        assert (_time.perf_counter() - t_cjk0) < 0.01

        for idx_r29, (p29, f29) in enumerate([
            ("observations/Smith,Jane/M42.fits", ("Smith,Jane", "observations/")),
            ("raw/alice/M42, L.fits", ("raw/alice",)),
            ("raw/alice/2026-02-01T00:23:00Z/M42.fits", ("raw/alice", "2026-02-01T00:23:00Z")),
            ("alice'@example.org", ("example.org", "alice'")),
            ("alice%27%40example.org", ("example.org", "alice%27", "alice'")),
        ]):
            hdr_29 = {"WCSNAME": p29, "FILTER": "Ha/OIII"}
            d_29s = workspace.create_document(f"r29_p{idx_r29}_s.fits", src.copy(), header=dict(hdr_29))
            d_29a = workspace.create_document(f"r29_p{idx_r29}_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(hdr_29))
            d_29b = workspace.create_document(f"r29_p{idx_r29}_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(hdr_29))
            try:
                cr_29 = client.post(
                    "/api/ai/blindtest/create",
                    json={
                        "source_doc_id": d_29s.id, "task": "denoise",
                        "candidate_a_doc_id": d_29a.id, "candidate_b_doc_id": d_29b.id,
                        "candidate_a_label": p29, "blind": False,
                    },
                )
                assert cr_29.status_code == 200
                sid_29 = cr_29.json()["session"]["session_id"]
                assert client.post(
                    f"/api/ai/blindtest/{sid_29}/vote",
                    json={"winner": "tie", "notes": p29, "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": p29}]},
                ).status_code == 200
                v29 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
                for fb in f29:
                    assert fb not in v29, f"Leaked {fb!r} for {p29!r} in votes.jsonl"
                exp_29 = client.post(f"/api/ai/blindtest/{sid_29}/export-case", json={"user_consent": True, "include_full_frames": True})
                assert exp_29.status_code == 200
                with zipfile.ZipFile(mgr.export_dir / f"{exp_29.json()['case_id']}.zip", "r") as zf:
                    m29 = zf.read("manifest.json").decode("utf-8")
                    for fb in f29:
                        assert fb not in m29, f"Leaked {fb!r} for {p29!r} in manifest.json"
                    parsed_29 = json.loads(m29)
                    for fn in (
                        "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                        parsed_29["rois"][0]["members"]["source"],
                        parsed_29["rois"][0]["members"]["candidate_a"],
                        parsed_29["rois"][0]["members"]["candidate_b"],
                    ):
                        with fits.open(io.BytesIO(zf.read(fn))) as hdul:
                            hs29 = str(hdul[0].header)
                            for fb in f29:
                                assert fb not in hs29, f"Leaked {fb!r} for {p29!r} in {fn}"
            finally:
                workspace.delete_doc(d_29s.id)
                workspace.delete_doc(d_29a.id)
                workspace.delete_doc(d_29b.id)

        # 48. R30-P1-01: Interleaved 4-component float32 FITS (4, 256, 4) with CTYPE1=STOKES or RGBA preserves (4, 256, 3), 768 nonzero samples, and 448.0 integrated signal
        for ct1 in ("STOKES", "RGBA"):
            arr_s4 = np.zeros((4, 256, 4), dtype=np.float32)
            arr_s4[3, :, :3] = np.array([1.0, 0.5, 0.25], dtype=np.float32)
            arr_s4[:, :, 3] = 1.0  # opaque alpha plane must NOT contaminate RGB
            fh_s4 = fits.Header()
            fh_s4["CTYPE1"] = ct1
            fh_s4["CTYPE2"] = "RA---TAN"
            fh_s4["CTYPE3"] = "DEC--TAN"
            fh_s4["CRPIX1"] = 1.0
            fh_s4["CRVAL1"] = 1.0
            fh_s4["CDELT1"] = 1.0
            fb_s4 = io.BytesIO()
            fits.PrimaryHDU(arr_s4, header=fh_s4).writeto(fb_s4)
            up_s4 = client.post(
                "/api/documents/upload",
                files={"file": (f"interleaved4_{ct1.lower()}.fits", fb_s4.getvalue(), "application/fits")},
            )
            assert up_s4.status_code == 200, up_s4.text
            id_s4 = up_s4.json()["document"]["id"]
            try:
                got_s4 = workspace.get_doc(id_s4).data
                assert got_s4.shape == (4, 256, 3)
                assert int(np.count_nonzero(got_s4)) == 768
                assert abs(float(np.sum(got_s4)) - 448.0) < 1e-4
            finally:
                workspace.delete_doc(id_s4)

        # 49. R30-P1-02 & R30-P1-03: Relative paths with 'and' inside dir/filename and single-quoted emails ('alice!@example.org', "'alice'@example.org'") scrubbed across votes, manifest, and all 6 FITS exports
        for idx_r30, (p30, f30) in enumerate([
            ("raw/Alice and Bob/M42.fits", ("Alice and Bob", "raw/")),
            ("raw/alice/M42 and M43.fits", ("raw/alice",)),
            ("'alice!@example.org'", ("example.org", "alice!")),
            ("'alice'@example.org'", ("example.org", "alice'")),
        ]):
            hdr_30 = {"WCSNAME": p30, "FILTER": "Ha/OIII"}
            d_30s = workspace.create_document(f"r30_p{idx_r30}_s.fits", src.copy(), header=dict(hdr_30))
            d_30a = workspace.create_document(f"r30_p{idx_r30}_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(hdr_30))
            d_30b = workspace.create_document(f"r30_p{idx_r30}_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(hdr_30))
            try:
                cr_30 = client.post(
                    "/api/ai/blindtest/create",
                    json={
                        "source_doc_id": d_30s.id, "task": "denoise",
                        "candidate_a_doc_id": d_30a.id, "candidate_b_doc_id": d_30b.id,
                        "candidate_a_label": p30, "blind": True,
                    },
                )
                assert cr_30.status_code == 200
                sid_30 = cr_30.json()["session"]["session_id"]
                assert client.post(
                    f"/api/ai/blindtest/{sid_30}/vote",
                    json={"winner": "tie", "notes": p30, "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": p30}]},
                ).status_code == 200
                v30 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
                for fb in f30:
                    assert fb not in v30, f"Leaked {fb!r} for {p30!r} in votes.jsonl"
                exp_30 = client.post(f"/api/ai/blindtest/{sid_30}/export-case", json={"user_consent": True, "include_full_frames": True})
                assert exp_30.status_code == 200
                with zipfile.ZipFile(mgr.export_dir / f"{exp_30.json()['case_id']}.zip", "r") as zf:
                    m30 = zf.read("manifest.json").decode("utf-8")
                    for fb in f30:
                        assert fb not in m30, f"Leaked {fb!r} for {p30!r} in manifest.json"
                    parsed_30 = json.loads(m30)
                    for fn in (
                        "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                        parsed_30["rois"][0]["members"]["source"],
                        parsed_30["rois"][0]["members"]["candidate_a"],
                        parsed_30["rois"][0]["members"]["candidate_b"],
                    ):
                        with fits.open(io.BytesIO(zf.read(fn))) as hdul:
                            hs30 = str(hdul[0].header)
                            for fb in f30:
                                assert fb not in hs30, f"Leaked {fb!r} for {p30!r} in {fn}"
            finally:
                workspace.delete_doc(d_30s.id)
                workspace.delete_doc(d_30a.id)
                workspace.delete_doc(d_30b.id)

        # 50. R31-P1-01: Four-plane FITS (4, 256, 2) with CTYPE1=RA---TAN, CTYPE2=DEC--TAN, CTYPE3=STOKES imports as (256, 2, 3), exports (3, 256, 2), and runs SCNR HTTP 200
        arr_p4 = np.zeros((4, 256, 2), dtype=np.float32)
        arr_p4[:3, :, 1] = np.array([[1.0], [0.5], [0.25]], dtype=np.float32)
        arr_p4[3] = 1.0
        fh_p4 = fits.Header()
        fh_p4["CTYPE1"] = "RA---TAN"
        fh_p4["CTYPE2"] = "DEC--TAN"
        fh_p4["CTYPE3"] = "STOKES"
        fb_p4 = io.BytesIO()
        fits.PrimaryHDU(arr_p4, header=fh_p4).writeto(fb_p4)
        up_p4 = client.post(
            "/api/documents/upload",
            files={"file": ("planar_4x256x2.fits", fb_p4.getvalue(), "application/fits")},
        )
        assert up_p4.status_code == 200, up_p4.text
        id_p4 = up_p4.json()["document"]["id"]
        try:
            got_p4 = workspace.get_doc(id_p4).data
            assert got_p4.shape == (256, 2, 3)
            assert int(np.count_nonzero(got_p4)) == 768
            assert abs(float(np.sum(got_p4)) - 448.0) < 1e-4
            exp_p4 = client.get(f"/api/documents/{id_p4}/export?fmt=fits")
            assert exp_p4.status_code == 200
            with fits.open(io.BytesIO(exp_p4.content)) as hdul_p4:
                assert hdul_p4[0].data.shape == (3, 256, 2)
            scnr_p4 = client.post("/api/processes/run", json={"doc_id": id_p4, "op": "scnr", "params": {"amount": 0.5}})
            assert scnr_p4.status_code == 200, scnr_p4.text
        finally:
            workspace.delete_doc(id_p4)

        # 51. R31-P1-02: Interleaved FITS (3, 256, 4) with CTYPE1 absent, CTYPE2=RA---TAN, CTYPE3=DEC--TAN imports as (3, 256, 3) and exports (3, 3, 256); 2-ch interleaved (3, 256, 2) also stays interleaved
        arr_i3 = np.zeros((3, 256, 4), dtype=np.float32)
        arr_i3[2, :, :3] = np.array([1.0, 0.5, 0.25], dtype=np.float32)
        arr_i3[:, :, 3] = 1.0
        fh_i3 = fits.Header()
        fh_i3["CTYPE2"] = "RA---TAN"
        fh_i3["CTYPE3"] = "DEC--TAN"
        fb_i3 = io.BytesIO()
        fits.PrimaryHDU(arr_i3, header=fh_i3).writeto(fb_i3)
        up_i3 = client.post(
            "/api/documents/upload",
            files={"file": ("interleaved_3x256x4.fits", fb_i3.getvalue(), "application/fits")},
        )
        assert up_i3.status_code == 200, up_i3.text
        id_i3 = up_i3.json()["document"]["id"]
        try:
            got_i3 = workspace.get_doc(id_i3).data
            assert got_i3.shape == (3, 256, 3)
            assert int(np.count_nonzero(got_i3)) == 768
            assert abs(float(np.sum(got_i3)) - 448.0) < 1e-4
            exp_i3 = client.get(f"/api/documents/{id_i3}/export?fmt=fits")
            assert exp_i3.status_code == 200
            with fits.open(io.BytesIO(exp_i3.content)) as hdul_i3:
                assert hdul_i3[0].data.shape == (3, 3, 256)
            # R32-P1-01: Reopening exported interleaved FITS must preserve all 2,304 samples (sum 448.0), NOT truncate to (3, 3, 3)!
            up_i3_rt = client.post(
                "/api/documents/upload",
                files={"file": ("reopened_3x256x3.fits", exp_i3.content, "application/fits")},
            )
            assert up_i3_rt.status_code == 200, up_i3_rt.text
            id_i3_rt = up_i3_rt.json()["document"]["id"]
            try:
                got_rt = workspace.get_doc(id_i3_rt).data
                assert got_rt.shape == (3, 256, 3)
                assert got_rt.size == 2304
                assert int(np.count_nonzero(got_rt)) == 768
                assert abs(float(np.sum(got_rt)) - 448.0) < 1e-4
                exp_i3_rt2 = client.get(f"/api/documents/{id_i3_rt}/export?fmt=fits")
                assert exp_i3_rt2.status_code == 200
                with fits.open(io.BytesIO(exp_i3_rt2.content)) as hdul_rt2:
                    assert hdul_rt2[0].data.shape == (3, 3, 256)
            finally:
                workspace.delete_doc(id_i3_rt)
        finally:
            workspace.delete_doc(id_i3)

        # R32-P1-01: Independent (96, 256, 3) interleaved RGB FITS round-trip retains all 73,728 samples
        arr_96 = np.linspace(0.05, 0.95, 96 * 256 * 3, dtype=np.float32).reshape(96, 256, 3)
        fh_96 = fits.Header()
        fh_96["CTYPE1"] = "CHANNEL"
        fh_96["CTYPE2"] = "RA---TAN"
        fh_96["CTYPE3"] = "DEC--TAN"
        fb_96 = io.BytesIO()
        fits.PrimaryHDU(arr_96, header=fh_96).writeto(fb_96)
        up_96 = client.post("/api/documents/upload", files={"file": ("interleaved_96x256x3.fits", fb_96.getvalue(), "application/fits")})
        assert up_96.status_code == 200, up_96.text
        id_96 = up_96.json()["document"]["id"]
        try:
            exp_96 = client.get(f"/api/documents/{id_96}/export?fmt=fits")
            assert exp_96.status_code == 200
            up_96_rt = client.post("/api/documents/upload", files={"file": ("reopened_96x256x3.fits", exp_96.content, "application/fits")})
            assert up_96_rt.status_code == 200, up_96_rt.text
            id_96_rt = up_96_rt.json()["document"]["id"]
            try:
                got_96_rt = workspace.get_doc(id_96_rt).data
                assert got_96_rt.shape == (96, 256, 3)
                assert got_96_rt.size == 73728
                np.testing.assert_allclose(got_96_rt, arr_96, atol=1e-5)
            finally:
                workspace.delete_doc(id_96_rt)
        finally:
            workspace.delete_doc(id_96)

        # R33-P0-04, R33-P1-01, R34-P0-03, & R34-P1-01: Permuted planar STOKES cubes (3,240,320) and narrow (3,240,8) with modern PC/CD AND legacy PC00i00j/CD00i00j permutation matrix [[0,0,1],[1,0,0],[0,1,0]] retain all columns on import AND exact world coordinates on FITS export
        from astropy.wcs import WCS as AstropyWCS

        for mat_kind in ("pc", "cd", "pc_legacy", "cd_legacy"):
            for w_perm in (320, 8):
                arr_perm = np.zeros((3, 240, w_perm), dtype=np.float32)
                arr_perm[0, :, :] = 0.7
                arr_perm[1, :, :] = 0.4
                arr_perm[2, :, -1] = 0.9
                fh_perm = fits.Header()
                fh_perm["CTYPE1"] = "STOKES"
                fh_perm["CTYPE2"] = "RA---TAN"
                fh_perm["CTYPE3"] = "DEC--TAN"
                fh_perm["CRPIX1"] = w_perm / 2.0 + 0.5
                fh_perm["CRPIX2"] = 120.5
                fh_perm["CRPIX3"] = 1.0
                fh_perm["CRVAL1"] = 1.0
                fh_perm["CRVAL2"] = 83.82
                fh_perm["CRVAL3"] = -5.39
                if mat_kind == "pc":
                    fh_perm["CDELT1"] = 1.0
                    fh_perm["CDELT2"] = -0.001
                    fh_perm["CDELT3"] = 0.001
                    fh_perm["PC1_1"] = 0.0
                    fh_perm["PC1_2"] = 0.0
                    fh_perm["PC1_3"] = 1.0
                    fh_perm["PC2_1"] = 1.0
                    fh_perm["PC2_2"] = 0.0
                    fh_perm["PC2_3"] = 0.0
                    fh_perm["PC3_1"] = 0.0
                    fh_perm["PC3_2"] = 1.0
                    fh_perm["PC3_3"] = 0.0
                elif mat_kind == "pc_legacy":
                    fh_perm["CDELT1"] = 1.0
                    fh_perm["CDELT2"] = -0.001
                    fh_perm["CDELT3"] = 0.001
                    fh_perm["PC001001"] = 0.0
                    fh_perm["PC001002"] = 0.0
                    fh_perm["PC001003"] = 1.0
                    fh_perm["PC002001"] = 1.0
                    fh_perm["PC002002"] = 0.0
                    fh_perm["PC002003"] = 0.0
                    fh_perm["PC003001"] = 0.0
                    fh_perm["PC003002"] = 1.0
                    fh_perm["PC003003"] = 0.0
                elif mat_kind == "cd_legacy":
                    fh_perm["CD001003"] = 1.0
                    fh_perm["CD002001"] = -0.001
                    fh_perm["CD003002"] = 0.001
                else:
                    fh_perm["CD1_3"] = 1.0
                    fh_perm["CD2_1"] = -0.001
                    fh_perm["CD3_2"] = 0.001
                fb_perm = io.BytesIO()
                fits.PrimaryHDU(arr_perm, header=fh_perm).writeto(fb_perm)
                up_perm = client.post(
                    "/api/documents/upload",
                    files={"file": (f"perm_{mat_kind}_{w_perm}.fits", fb_perm.getvalue(), "application/fits")},
                )
                assert up_perm.status_code == 200, up_perm.text
                id_perm = up_perm.json()["document"]["id"]
                try:
                    got_perm = workspace.get_doc(id_perm).data
                    assert got_perm.shape == (240, w_perm, 3)
                    assert got_perm.size == 240 * w_perm * 3
                    np.testing.assert_allclose(got_perm, np.transpose(arr_perm, (1, 2, 0)), atol=1e-6)
                    exp_perm = client.get(f"/api/documents/{id_perm}/export?fmt=fits")
                    assert exp_perm.status_code == 200
                    with fits.open(io.BytesIO(exp_perm.content)) as hdul_perm:
                        assert hdul_perm[0].data.shape == (3, 240, w_perm)
                        w_perm_out = AstropyWCS(hdul_perm[0].header)
                        cx, cy = w_perm / 2.0 - 0.5, 119.5
                        stokes_v, ra_v, dec_v = w_perm_out.all_pix2world([[cx, cy, 0.0]], 0)[0]
                        assert abs(float(stokes_v) - 1.0) < 1e-6
                        assert abs(float(ra_v) - 83.82) < 1e-6
                        assert abs(float(dec_v) - (-5.39)) < 1e-6
                finally:
                    workspace.delete_doc(id_perm)

        # R33-P1-02: Interleaved (3, 256, 4) RGBA FITS with alternate CTYPE1A/2A/3A WCS imports as (3, 256, 3) (sum 448, alpha excluded) and survives FITS round-trip
        arr_alt = np.zeros((3, 256, 4), dtype=np.float32)
        arr_alt[2, :, :3] = np.array([1.0, 0.5, 0.25], dtype=np.float32)
        arr_alt[:, :, 3] = 1.0
        fh_alt = fits.Header()
        fh_alt["CTYPE1A"] = "RGBA"
        fh_alt["CTYPE2A"] = "RA---TAN"
        fh_alt["CTYPE3A"] = "DEC--TAN"
        fb_alt = io.BytesIO()
        fits.PrimaryHDU(arr_alt, header=fh_alt).writeto(fb_alt)
        up_alt = client.post("/api/documents/upload", files={"file": ("alt_wcs_rgba.fits", fb_alt.getvalue(), "application/fits")})
        assert up_alt.status_code == 200, up_alt.text
        id_alt = up_alt.json()["document"]["id"]
        try:
            got_alt = workspace.get_doc(id_alt).data
            assert got_alt.shape == (3, 256, 3)
            assert abs(float(np.sum(got_alt)) - 448.0) < 1e-4
            exp_alt = client.get(f"/api/documents/{id_alt}/export?fmt=fits")
            assert exp_alt.status_code == 200
            up_alt_rt = client.post("/api/documents/upload", files={"file": ("alt_wcs_rgba_rt.fits", exp_alt.content, "application/fits")})
            assert up_alt_rt.status_code == 200
            id_alt_rt = up_alt_rt.json()["document"]["id"]
            try:
                got_alt_rt = workspace.get_doc(id_alt_rt).data
                assert got_alt_rt.shape == (3, 256, 3)
                assert abs(float(np.sum(got_alt_rt)) - 448.0) < 1e-4
            finally:
                workspace.delete_doc(id_alt_rt)
        finally:
            workspace.delete_doc(id_alt)

        # R32-P1-02: Two-channel FITS imports — both interleaved (3, 256, 2) and planar (2, 96, 256) STOKES — succeed with HTTP 200 across all 7 document endpoints & exports
        arr_i2 = np.zeros((3, 256, 2), dtype=np.float32)
        arr_i2[1, :, 0] = 0.5
        arr_i2[1, :, 1] = 0.25
        fb_i2 = io.BytesIO()
        fits.PrimaryHDU(arr_i2, header=fh_i3).writeto(fb_i2)
        arr_p2 = np.zeros((2, 96, 256), dtype=np.float32)
        arr_p2[0, 10:20, 10:20] = 0.6
        arr_p2[1, 10:20, 10:20] = 0.3
        fh_p2 = fits.Header()
        fh_p2["CTYPE1"] = "RA---TAN"
        fh_p2["CTYPE2"] = "DEC--TAN"
        fh_p2["CTYPE3"] = "STOKES"
        fb_p2 = io.BytesIO()
        fits.PrimaryHDU(arr_p2, header=fh_p2).writeto(fb_p2)
        for fn_2c, raw_2c, exp_sh in (
            ("interleaved_3x256x2.fits", fb_i2.getvalue(), (3, 256, 2)),
            ("planar_2x96x256_stokes.fits", fb_p2.getvalue(), (96, 256, 2)),
        ):
            up_2c = client.post("/api/documents/upload", files={"file": (fn_2c, raw_2c, "application/fits")})
            assert up_2c.status_code == 200, up_2c.text
            id_2c = up_2c.json()["document"]["id"]
            try:
                assert workspace.get_doc(id_2c).data.shape == exp_sh
                for ep_2c in (
                    f"/api/documents/{id_2c}",
                    f"/api/documents/{id_2c}/webgl-base",
                    f"/api/documents/{id_2c}/tile/0/0/0",
                    f"/api/documents/{id_2c}/preview",
                    f"/api/documents/{id_2c}/histogram",
                    f"/api/documents/{id_2c}/quality",
                    f"/api/documents/{id_2c}/probe?x=0&y=0",
                    f"/api/documents/{id_2c}/export?fmt=fits",
                    f"/api/documents/{id_2c}/export?fmt=png",
                    f"/api/documents/{id_2c}/export?fmt=tiff16",
                    f"/api/documents/{id_2c}/export?fmt=xisf",
                ):
                    r2c = client.get(ep_2c)
                    assert r2c.status_code == 200, f"{fn_2c} failed {ep_2c}: {r2c.status_code} {r2c.text}"
            finally:
                workspace.delete_doc(id_2c)

        # 52. R31-P1-03 & R32-P1-03: Multi-word relative paths, numeric-leading extensions (.3fr), 'vs' inside filename/dirs, repeated separators ('raw/Alice//M42.fits'), dotted dirs (Bob.v2/), and Windows relative backslash paths scrubbed across votes, manifest, and all 6 FITS exports (while sparing benign prose)
        assert _scrub_embedded_paths("compare a.fits vs bob/b.fits") == "compare a.fits vs bob/b.fits"
        assert _scrub_embedded_paths("narrowband Ha/OIII vs SII/OIII") == "narrowband Ha/OIII vs SII/OIII"
        assert _scrub_embedded_paths("compare raw/Alice/a.fits vs raw/Bob/b.fits") == "compare a.fits vs b.fits"
        for idx_r31, (p31, f31) in enumerate([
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
        ]):
            hdr_31 = {"WCSNAME": p31, "FILTER": "Ha/OIII"}
            d_31s = workspace.create_document(f"r31_p{idx_r31}_s.fits", src.copy(), header=dict(hdr_31))
            d_31a = workspace.create_document(f"r31_p{idx_r31}_a.fits", np.clip(src * 0.95, 0.0, 1.0), header=dict(hdr_31))
            d_31b = workspace.create_document(f"r31_p{idx_r31}_b.fits", np.clip(src * 0.90, 0.0, 1.0), header=dict(hdr_31))
            try:
                cr_31 = client.post(
                    "/api/ai/blindtest/create",
                    json={
                        "source_doc_id": d_31s.id, "task": "denoise",
                        "candidate_a_doc_id": d_31a.id, "candidate_b_doc_id": d_31b.id,
                        "candidate_a_label": p31, "blind": True,
                    },
                )
                assert cr_31.status_code == 200
                sid_31 = cr_31.json()["session"]["session_id"]
                assert client.post(
                    f"/api/ai/blindtest/{sid_31}/vote",
                    json={"winner": "tie", "notes": p31, "rois": [{"x": 4, "y": 4, "w": 32, "h": 32, "label": p31}]},
                ).status_code == 200
                v31 = (mgr.data_dir / "votes.jsonl").read_text(encoding="utf-8")
                for fb in f31:
                    assert fb not in v31, f"Leaked {fb!r} for {p31!r} in votes.jsonl"
                exp_31 = client.post(f"/api/ai/blindtest/{sid_31}/export-case", json={"user_consent": True, "include_full_frames": True})
                assert exp_31.status_code == 200
                with zipfile.ZipFile(mgr.export_dir / f"{exp_31.json()['case_id']}.zip", "r") as zf:
                    m31 = zf.read("manifest.json").decode("utf-8")
                    for fb in f31:
                        assert fb not in m31, f"Leaked {fb!r} for {p31!r} in manifest.json"
                    parsed_31 = json.loads(m31)
                    for fn in (
                        "full_source.fits", "full_candidate_a.fits", "full_candidate_b.fits",
                        parsed_31["rois"][0]["members"]["source"],
                        parsed_31["rois"][0]["members"]["candidate_a"],
                        parsed_31["rois"][0]["members"]["candidate_b"],
                    ):
                        with fits.open(io.BytesIO(zf.read(fn))) as hdul:
                            hs31 = str(hdul[0].header)
                            for fb in f31:
                                assert fb not in hs31, f"Leaked {fb!r} for {p31!r} in {fn}"
            finally:
                workspace.delete_doc(d_31s.id)
                workspace.delete_doc(d_31a.id)
                workspace.delete_doc(d_31b.id)
    finally:
        workspace.delete_doc(d_src.id)
        workspace.delete_doc(d_a.id)
        workspace.delete_doc(d_b.id)
