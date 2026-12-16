"""Tests for AstroLab v1.2 CLI parity additions (ai-run, ai-models, star-separate/recombine, nightscape, lucky)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.cli import build_parser, main as cli_main
from backend.engine.io_handler import export_image_bytes, load_image_bytes
from backend.engine.lucky_imaging import write_ser_file


def _save_fits(path: Path, data: np.ndarray) -> Path:
    raw, _, _ = export_image_bytes(data.astype(np.float32), {"OBJECT": path.stem}, fmt="fits")
    path.write_bytes(raw)
    return path


def _make_nightscape_frame(h: int = 96, w: int = 96, *, shift_x: float = 0.0, add_stars: bool = True) -> np.ndarray:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    horizon = 0.56 * h + 3.0 * np.sin(xx / 15.0)
    sky = np.clip((horizon - yy) / 4.0, 0.0, 1.0)
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Sky gradient + warm forest silhouette
    img[..., 0] = sky * 0.06 + (1.0 - sky) * 0.025
    img[..., 1] = sky * 0.09 + (1.0 - sky) * 0.045
    img[..., 2] = sky * 0.16 + (1.0 - sky) * 0.030
    if add_stars:
        stars_pts = [
            (20.0 + shift_x, 14.0, 0.72),
            (38.0 + shift_x, 22.0, 0.60),
            (54.0 + shift_x, 12.0, 0.68),
            (72.0 + shift_x, 28.0, 0.58),
            (82.0 + shift_x, 16.0, 0.70),
            (30.0 + shift_x, 36.0, 0.55),
        ]
        for sx, sy, amp in stars_pts:
            img += (amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4**2)))[..., None]
    img += rng.normal(0.0, 0.002, size=(h, w, 3)).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_cli_parser_has_all_35_commands_and_ai_run_defaults() -> None:
    parser = build_parser()
    sub_actions = [a for a in parser._actions if getattr(a, "choices", None) and "ai-run" in a.choices]
    assert len(sub_actions) == 1
    commands = set(sub_actions[0].choices.keys())
    assert len(commands) == 35
    for expected in ("ai-run", "ai-models", "star-separate", "star-recombine", "nightscape", "lucky", "accel"):
        assert expected in commands

    ns = parser.parse_args(["ai-run", "in.fits", "--profile", "openastroai_deconv", "--task", "deconv", "-o", "out.fits"])
    assert ns.tile is None
    assert ns.overlap is None
    assert ns.guard_margin is None
    assert ns.cond is None
    assert ns.auto_linear_norm is None


def test_cli_ai_models_status_and_list(capsys) -> None:
    assert cli_main(["ai-models", "status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert "profiles" in status and "openastroai_deconv" in status["profiles"]
    assert "openastroai_starsep_rgb" in status["profiles"]
    assert "openastroai_deconv_rgb" in status["profiles"]

    assert cli_main(["ai-models", "list"]) == 0
    out = capsys.readouterr().out
    assert "openastroai_denoise_v1" in out
    assert "openastroai_starsep_v1" in out
    assert "openastroai_starsep_rgb_v2" in out
    assert "openastroai_deconv_v1" in out
    assert "openastroai_deconv_rgb_v2" in out

    assert cli_main(["accel"]) == 0
    accel = json.loads(capsys.readouterr().out)
    assert "gpu_metal" in accel and "backend" in accel["gpu_metal"]


def test_cli_ai_run_starless_with_stars_out_and_star_sep_recombine(tmp_path: Path, capsys) -> None:
    frame = _make_nightscape_frame(128, 128)
    inp = _save_fits(tmp_path / "scene.fits", frame)
    ai_sl = tmp_path / "ai_starless.fits"
    ai_st = tmp_path / "ai_stars.fits"

    assert cli_main([
        "ai-run", str(inp),
        "--profile", "openastroai_starsep",
        "--tile", "128",
        "--overlap", "32",
        "--stars-out", str(ai_st),
        "-o", str(ai_sl),
    ]) == 0
    stdout_ai = capsys.readouterr().out
    assert "pre_stretch=" in stdout_ai and "auto_norm=" in stdout_ai
    assert ai_sl.exists() and ai_st.exists()
    sl_arr, _ = load_image_bytes(ai_sl.name, ai_sl.read_bytes())
    assert sl_arr.shape == frame.shape and np.all(np.isfinite(sl_arr))

    # Additive round-trip recombination matches original input where out <= input
    add_rec = tmp_path / "recombined_additive.fits"
    assert cli_main(["star-recombine", "--starless", str(ai_sl), "--stars", str(ai_st), "--mode", "additive", "-o", str(add_rec)]) == 0
    add_arr, _ = load_image_bytes(add_rec.name, add_rec.read_bytes())
    valid_mask = sl_arr <= frame + 1e-4
    assert float(np.max(np.abs(add_arr[valid_mask] - frame[valid_mask]))) < 1e-4

    # Screen star export + screen recombine round-trip
    scr_sl = tmp_path / "ai_scr_starless.fits"
    scr_st = tmp_path / "ai_scr_stars.fits"
    scr_rec = tmp_path / "recombined_screen.fits"
    assert cli_main([
        "ai-run", str(inp),
        "--profile", "openastroai_starsep",
        "--tile", "128",
        "--overlap", "32",
        "--stars-out", str(scr_st),
        "--stars-mode", "screen",
        "-o", str(scr_sl),
    ]) == 0
    assert cli_main(["star-recombine", "--starless", str(scr_sl), "--stars", str(scr_st), "--mode", "screen", "-o", str(scr_rec)]) == 0
    scr_rec_arr, _ = load_image_bytes(scr_rec.name, scr_rec.read_bytes())
    scr_sl_arr, _ = load_image_bytes(scr_sl.name, scr_sl.read_bytes())
    ok_scr = (scr_sl_arr <= frame + 1e-4) & (scr_sl_arr < 0.99)
    assert float(np.max(np.abs(scr_rec_arr[ok_scr] - frame[ok_scr]))) < 1e-4

    # Multi-output collision preflight rejects identical -o and --stars-out before writing
    coll_out = tmp_path / "coll.fits"
    assert cli_main(["ai-run", str(inp), "--stars-out", str(coll_out), "-o", str(coll_out)]) == 1
    assert not coll_out.exists()
    assert cli_main(["star-separate", str(inp), "--starless", str(coll_out), "--stars", str(coll_out)]) == 1
    assert not coll_out.exists()

    cls_sl = tmp_path / "cls_starless.fits"
    cls_st = tmp_path / "cls_stars.fits"
    recomb = tmp_path / "recombined.fits"
    assert cli_main(["star-separate", str(inp), "--starless", str(cls_sl), "--stars", str(cls_st)]) == 0
    assert cli_main(["star-recombine", "--starless", str(cls_sl), "--stars", str(cls_st), "--strength", "0.9", "-o", str(recomb)]) == 0
    rec_arr, _ = load_image_bytes(recomb.name, recomb.read_bytes())
    assert rec_arr.shape == frame.shape and np.all(np.isfinite(rec_arr))


def test_cli_ai_run_deconv_fallback_and_nightscape_rejection(tmp_path: Path, monkeypatch, capsys) -> None:
    from backend.engine import ai_onnx as ai_mod
    from backend.engine.starscape_stack import run_sky_ground_dual_stack

    monkeypatch.setattr(ai_mod, "MODEL_DIR", tmp_path / "empty_models")
    frame = _make_nightscape_frame(96, 96)
    inp = _save_fits(tmp_path / "deconv_in.fits", frame)
    dec_out = tmp_path / "deconv_fallback.fits"
    assert cli_main(["ai-run", str(inp), "--profile", "openastroai_deconv", "-o", str(dec_out)]) == 0
    assert "builtin_bxt_lite" in capsys.readouterr().out and dec_out.exists()

    # Blank cloudy frame must be rejected from sky alignment instead of warped/stacked with RMS=99
    f1 = _make_nightscape_frame(96, 96, shift_x=0.0)
    f2 = _make_nightscape_frame(96, 96, shift_x=2.0)
    cloudy = np.full((96, 96, 3), 0.15, dtype=np.float32)
    _, info = run_sky_ground_dual_stack([f1, cloudy, f2], ref_index=0)
    assert info["sky_frames_used"] == 2
    assert len(info["rejected_sky_frames"]) == 1
    assert info["rejected_sky_frames"][0]["frame_index"] == 1


def test_cli_nightscape_composite_dual_stack_and_lucky(tmp_path: Path, capsys) -> None:
    sky = _save_fits(tmp_path / "sky.fits", _make_nightscape_frame(96, 96, shift_x=0.0))
    ground = _save_fits(tmp_path / "ground.fits", _make_nightscape_frame(96, 96, shift_x=2.0))
    comp_out = tmp_path / "comp.fits"
    assert cli_main(["nightscape", "composite", "--sky", str(sky), "--ground", str(ground), "-o", str(comp_out)]) == 0
    comp_stdout = capsys.readouterr().out
    assert comp_out.exists() and "None" not in comp_stdout

    dual_out = tmp_path / "dual.fits"
    assert cli_main(["nightscape", "dual-stack", str(sky), str(ground), "-o", str(dual_out)]) == 0
    dual_stdout = capsys.readouterr().out
    assert dual_out.exists() and "None" not in dual_stdout

    # Synthetic SER planetary frames for lucky imaging
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    planet = 0.05 + 0.75 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 7.0**2))
    frames = [np.clip(np.roll(planet, shift=i % 2, axis=1), 0.0, 1.0).astype(np.float32) for i in range(6)]
    ser_path = write_ser_file(tmp_path / "jupiter.ser", frames, pixel_depth=16)
    lucky_out = tmp_path / "lucky.fits"
    assert cli_main(["lucky", str(ser_path), "--keep", "0.5", "--ap-size", "32", "-o", str(lucky_out)]) == 0
    lucky_stdout = capsys.readouterr().out
    assert "None" not in lucky_stdout
    lk_arr, _ = load_image_bytes(lucky_out.name, lucky_out.read_bytes())
    assert lk_arr.shape == (64, 64) and np.all(np.isfinite(lk_arr))


def test_dual_stack_auto_recovers_from_cloudy_middle_reference(tmp_path: Path, capsys) -> None:
    """P0-2: Without ref_index, a cloudy middle frame must not become sky reference."""
    from backend.engine.starscape_stack import run_sky_ground_dual_stack

    f1 = _make_nightscape_frame(96, 96, shift_x=0.0)
    cloudy = np.full((96, 96, 3), 0.15, dtype=np.float32)
    f2 = _make_nightscape_frame(96, 96, shift_x=2.0)

    fused, info = run_sky_ground_dual_stack([f1, cloudy, f2])
    assert fused.shape == f1.shape and np.all(np.isfinite(fused))
    assert info["reference_index"] != 1
    assert info["reference_selection_reason"] == "auto_best_stars_fallback"
    assert info["sky_frames_used"] == 2
    assert len(info["rejected_sky_frames"]) == 1
    assert info["rejected_sky_frames"][0]["frame_index"] == 1
    assert info["sky_stack_degraded"] is False

    # CLI execution on the same cloudy-middle sequence
    p1 = _save_fits(tmp_path / "seq_1.fits", f1)
    p2 = _save_fits(tmp_path / "seq_2.fits", cloudy)
    p3 = _save_fits(tmp_path / "seq_3.fits", f2)
    cli_out = tmp_path / "cli_cloudy_dual.fits"
    assert cli_main(["nightscape", "dual-stack", str(p1), str(p2), str(p3), "-o", str(cli_out)]) == 0
    stdout = capsys.readouterr().out
    assert "星空入栈=2" in stdout and "剔除坏帧=1" in stdout

    # When every frame is cloudy, report explicit degradation warning rather than failing silently
    _, deg_info = run_sky_ground_dual_stack([cloudy, cloudy.copy(), cloudy.copy()])
    assert deg_info["sky_stack_degraded"] is True
    assert deg_info["reference_selection_reason"] == "no_valid_sky_reference"
    assert len(deg_info["warnings"]) >= 1


def test_cli_overwrite_guards_extensionless_collision_and_tiff_stf_warn(tmp_path: Path, monkeypatch, capsys) -> None:
    """P0-3 & P1-4: Refuse overwriting inputs/existing outputs unless --overwrite, warn on tiff16 --stf."""
    from backend.engine import ai_onnx as ai_mod

    monkeypatch.setattr(ai_mod, "MODEL_DIR", tmp_path / "empty_models")
    sl_path = _save_fits(tmp_path / "starless.fits", _make_nightscape_frame(64, 64))
    st_path = _save_fits(tmp_path / "stars.fits", np.full((64, 64, 3), 0.05, dtype=np.float32))

    # star-recombine refuses overwriting --starless input or pre-existing output
    assert cli_main(["star-recombine", "--starless", str(sl_path), "--stars", str(st_path), "-o", str(sl_path)]) == 1
    existing = tmp_path / "existing.fits"
    existing.write_bytes(sl_path.read_bytes())
    assert cli_main(["star-recombine", "--starless", str(sl_path), "--stars", str(st_path), "-o", str(existing)]) == 1
    assert cli_main(["star-recombine", "--starless", str(sl_path), "--stars", str(st_path), "-o", str(existing), "--overwrite"]) == 0

    # ai-run refuses extensionless collision (-o out + --stars-out out.fits) before touching disk
    base_no_ext = tmp_path / "same_target"
    assert cli_main([
        "ai-run", str(sl_path),
        "--profile", "openastroai_starsep",
        "-o", str(base_no_ext),
        "--stars-out", f"{base_no_ext}.fits",
    ]) == 1
    assert not Path(f"{base_no_ext}.fits").exists()

    # convert --to tiff16 --stf must warn on stderr that --stf applies only to PNG/JPEG
    conv_dir = tmp_path / "tiff_out"
    capsys.readouterr()
    assert cli_main(["convert", str(sl_path), "--to", "tiff16", "--stf", "-o", str(conv_dir)]) == 0
    err = capsys.readouterr().err
    assert "[WARN]" in err and "tiff16" in err
