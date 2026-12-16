"""Tests for AstroLab AI Anonymous A/B Blind-Test, Diff View & Failure-ROI Case-Pack APIs."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.api import ai_blindtest as bt_api
from backend.engine.ai_blindtest import BlindTestManager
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

    # 1. Catalog endpoint
    cat_res = client.get("/api/ai/blindtest/catalog")
    assert cat_res.status_code == 200
    cat_body = cat_res.json()
    assert len(cat_body["profiles"]) >= 5
    assert any(t["id"] == "halo_ring" for t in cat_body["failure_tags"])

    # 2. Import external commercial reference (e.g. BXT/SXT/NXT FITS)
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

    # 4. Render all 6 views across stretch modes
    for view in ("left", "right", "source", "diff_lr", "diff_l_src", "diff_r_src"):
        img_res = client.get(f"/api/ai/blindtest/{sid}/image/{view}", params={"stretch": "strong_stf", "diff_gain": 12})
        assert img_res.status_code == 200
        assert img_res.headers["content-type"] == "image/png"
        assert img_res.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 5. Export without consent must fail
    no_consent = client.post(
        f"/api/ai/blindtest/{sid}/export-case",
        json={"user_consent": False, "rois": [{"x": 10, "y": 12, "w": 32, "h": 32}]},
    )
    assert no_consent.status_code == 400

    # 6. Cast blind vote (including both_bad support & ROI boxes) and verify unblind reveal
    vote_res = client.post(
        f"/api/ai/blindtest/{sid}/vote",
        json={
            "winner": "both_bad",
            "failure_tags": ["halo_ring", "diffraction_spike"],
            "rois": [{"x": 16, "y": 16, "w": 32, "h": 32, "label": "Bright Star Halo"}],
            "notes": "Both left residual outer ring",
        },
    )
    assert vote_res.status_code == 200
    vbody = vote_res.json()
    assert vbody["session"]["unblinded"] is True
    assert "reveal" in vbody["session"]
    assert vbody["summary"]["total_votes"] == 1
    assert vbody["summary"]["both_bad_count"] == 1
    assert vbody["summary"]["retrain_ready_tags"] == []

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
            "roi_1_source.fits",
            "roi_1_candidate_a.fits",
            "roi_1_candidate_b.fits",
            "roi_1_comparison_strip.png",
        }.issubset(names)
        man = json.loads(zf.read("manifest.json"))
        assert man["user_consent"] is True
        assert man["rig_hash"].startswith("rig_")
        assert man["vote"]["winner_side"] == "both_bad"

    # 8. Verify >=3 independent rigs reproduction triggers retrain_ready_tags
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
    assert "halo_ring" in sbody["retrain_ready_tags"]
