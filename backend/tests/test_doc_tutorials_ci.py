"""Executable CI tests ensuring documented CLI commands, tutorials, SEO/GEO, and version stay consistent."""

from __future__ import annotations

import html
import json
import plistlib
import re
import shlex
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from backend.cli import build_parser, main as cli_main
from backend.engine.io_handler import export_image_bytes


def _fits_bytes(arr: np.ndarray) -> bytes:
    raw, _, _ = export_image_bytes(arr.astype(np.float32), {"OBJECT": "TutorialSample"}, fmt="fits")
    return raw
from backend.engine.lucky_imaging import write_ser_file
from backend.main import app as fastapi_app
from backend.registry import PROCESS_REGISTRY


REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_astrolab_commands(text: str) -> list[tuple[str, list[str]]]:
    """Extract all `./astrolab ...` invocations from Markdown or HTML, joining `\\` continuations."""
    raw_lines = html.unescape(text).splitlines()
    cmds: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(raw_lines):
        stripped = raw_lines[i].strip()
        if stripped.startswith("./astrolab "):
            parts = [stripped]
            while parts[-1].endswith("\\") and i + 1 < len(raw_lines):
                parts[-1] = parts[-1][:-1].rstrip()
                i += 1
                parts.append(raw_lines[i].strip())
            full_cmd = " ".join(parts)
            # Strip trailing inline shell comment outside quotes
            tokens = shlex.split(full_cmd)
            if "#" in tokens:
                tokens = tokens[: tokens.index("#")]
            cmds.append((full_cmd, tokens[1:]))
        i += 1
    return cmds


def _make_deep_sky(h: int = 96, w: int = 96) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg_x = 0.04 + 0.02 * (xx / max(1.0, float(w))) + 0.015 * (yy / max(1.0, float(h)))
    img = np.stack([bg_x, bg_x * 1.05, bg_x * 1.15], axis=-1).astype(np.float32)
    coords = ((18, 22), (34, 68), (74, 24), (66, 72), (48, 46), (26, 42))
    for cx, cy in coords:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        g = 0.72 * np.exp(-r2 / (2.0 * 1.45**2))
        img[:, :, 0] += g * 0.95
        img[:, :, 1] += g * 0.90
        img[:, :, 2] += g * 1.0
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _make_synthetic_sky(h: int = 72, w: int = 72, *, shift_x: float = 0.0, stars: bool = True) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 0.03, dtype=np.float32)
    horizon = int(h * 0.68)
    img[horizon:, :, :] = [0.015, 0.02, 0.012]
    if stars:
        coords = ((14, 14), (24, 18), (52, 16), (20, 32), (46, 30), (35, 22))
        for cx, cy in coords:
            px = cx + shift_x
            r2 = (xx - px) ** 2 + (yy - cy) ** 2
            g = 0.72 * np.exp(-r2 / (2.0 * 1.45**2))
            img[:, :, 0] += g * 0.95
            img[:, :, 1] += g * 0.90
            img[:, :, 2] += g * 1.0
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_all_documented_cli_commands_parse() -> None:
    """Parse every `./astrolab ...` command across READMEs, index.html, examples, and tutorials."""
    doc_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README_EN.md",
        REPO_ROOT / "docs" / "index.html",
        REPO_ROOT / "docs" / "examples" / "README.md",
        *sorted((REPO_ROOT / "docs" / "tutorials").glob("*.md")),
    ]
    parser = build_parser()
    total = 0
    for path in doc_files:
        cmds = _extract_astrolab_commands(path.read_text(encoding="utf-8"))
        for raw, argv in cmds:
            args = parser.parse_args(argv)
            if getattr(args, "func", None).__name__ == "cmd_run_op":
                assert args.op in PROCESS_REGISTRY, f"Unknown op '{args.op}' in {path.name}: {raw}"
            total += 1
    assert total >= 75, f"Expected >= 75 documented commands, got {total}"


def test_tutorial_workflows_execute_end_to_end(tmp_path: Path, capsys) -> None:
    """Execute synthetic end-to-end flows mirroring Deep-Sky, Nightscape, Planetary, and RAW Dehaze tutorials."""
    work = tmp_path / "work"
    work.mkdir()

    # Tutorial 1 (Deep-Sky CLI parity): stack -> auto_crop -> gc -> star-separate -> mas -> star-recombine -> convert
    lights = []
    for k in range(2):
        p = tmp_path / f"light_{k}.fits"
        p.write_bytes(_fits_bytes(_make_deep_sky(96, 96)))
        lights.append(str(p))
    master = work / "master_stack.fits"
    assert cli_main(["stack", "--lights", *lights, "--method", "winsorized_sigma", "-o", str(master)]) == 0
    cropped = work / "01_crop.fits"
    assert cli_main(["run", "auto_crop", str(master), "-o", str(cropped)]) == 0
    gc_out = work / "02_gc.fits"
    assert cli_main(["run", "gc", str(cropped), "-o", str(gc_out)]) == 0
    sl = work / "06_classic_starless.fits"
    st = work / "06_classic_stars_screen.fits"
    assert cli_main(["star-separate", str(gc_out), "--starless", str(sl), "--stars", str(st)]) == 0
    sl_stretched = work / "07_classic_starless_stretched.fits"
    assert cli_main(["run", "mas", str(sl), "-o", str(sl_stretched)]) == 0
    final_ds = work / "08_classic_recombined.fits"
    assert cli_main(["star-recombine", "--starless", str(sl_stretched), "--stars", str(st), "--mode", "screen", "--strength", "0.9", "-o", str(final_ds)]) == 0
    export_ds = work / "export_ds"
    assert cli_main(["convert", str(final_ds), "--to", "tiff16", "--icc", "display_p3", "-o", str(export_ds)]) == 0
    assert (export_ds / "08_classic_recombined.tiff").exists()

    # Tutorial 2 (Nightscape dual-stack): cloudy middle frame auto-recovery
    ns_dir = tmp_path / "tripod_seq"
    ns_dir.mkdir()
    (ns_dir / "f1.fits").write_bytes(_fits_bytes(_make_synthetic_sky(72, 72, shift_x=0.0, stars=True)))
    (ns_dir / "f2.fits").write_bytes(_fits_bytes(_make_synthetic_sky(72, 72, shift_x=0.0, stars=False)))
    (ns_dir / "f3.fits").write_bytes(_fits_bytes(_make_synthetic_sky(72, 72, shift_x=1.5, stars=True)))
    ns_out = work / "tripod_dual.fits"
    assert cli_main(["nightscape", "dual-stack", str(ns_dir / "f1.fits"), str(ns_dir / "f2.fits"), str(ns_dir / "f3.fits"), "-o", str(ns_out)]) == 0
    assert ns_out.exists()

    # Tutorial 3 (Planetary lucky imaging)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    disk = 0.05 + 0.72 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 6.5**2))
    ser = write_ser_file(tmp_path / "jupiter.ser", [np.roll(disk, i % 2, axis=1).astype(np.float32) for i in range(6)], pixel_depth=16)
    lucky_out = work / "jupiter_lucky.fits"
    assert cli_main(["lucky", str(ser), "--keep", "0.5", "--ap-size", "32", "-o", str(lucky_out)]) == 0
    assert lucky_out.exists()

    # Tutorial 4 (Dehaze + mas + tiff16 + png preview)
    raw_sim = tmp_path / "hazy_raw.fits"
    raw_sim.write_bytes(_fits_bytes(_make_synthetic_sky(72, 72, stars=True)))
    dehazed = work / "dehazed.fits"
    assert cli_main(["run", "dehaze", str(raw_sim), "-o", str(dehazed)]) == 0
    dehazed_stretched = work / "dehazed_stretched.fits"
    assert cli_main(["run", "mas", str(dehazed), "-o", str(dehazed_stretched)]) == 0
    tiff_dir = work / "deliver_tiff"
    png_dir = work / "preview_png"
    assert cli_main(["convert", str(dehazed_stretched), "--to", "tiff16", "--icc", "display_p3", "-o", str(tiff_dir)]) == 0
    assert cli_main(["convert", str(dehazed), "--to", "png", "--stf", "--icc", "srgb", "-o", str(png_dir)]) == 0
    assert (tiff_dir / "dehazed_stretched.tiff").exists()
    assert (png_dir / "dehazed.png").exists()
    capsys.readouterr()


def test_seo_geo_and_version_consistency() -> None:
    """Ensure version alignment across app/plist/docs, synced llms copies, valid JSON-LD, and clean copy."""
    with open(REPO_ROOT / "macos_app" / "Info.plist", "rb") as fp:
        plist_ver = plistlib.load(fp)["CFBundleShortVersionString"]
    assert fastapi_app.version == plist_ver == "11.6.0"

    assert (REPO_ROOT / "llms.txt").read_bytes() == (REPO_ROOT / "docs" / "llms.txt").read_bytes()
    assert (REPO_ROOT / "llms-full.txt").read_bytes() == (REPO_ROOT / "docs" / "llms-full.txt").read_bytes()

    html_doc = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "AstroLab v1.2.0" not in html_doc
    m = re.search(r'<script type="application/ld\+json">(.*?)</script>', html_doc, re.S)
    assert m is not None
    ld = json.loads(m.group(1))
    assert {"SoftwareApplication", "FAQPage"} <= {item["@type"] for item in ld["@graph"]}

    tree = ET.parse(REPO_ROOT / "docs" / "sitemap.xml")
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    prefix = "https://openastrolab.github.io/astrolab/"
    for el in tree.findall(".//sm:loc", ns):
        rel = el.text.strip()[len(prefix) :]
        target = REPO_ROOT / "docs" / ("index.html" if rel == "" else rel)
        assert target.exists(), f"Missing sitemap target {target}"

    for md in sorted((REPO_ROOT / "docs" / "tutorials").glob("*.md")):
        assert "манифест" not in md.read_text(encoding="utf-8")

    # Published docs/site/tutorials must reflect the mixed v3.0/v2.1 OpenAstroAI matrix (not stale all-v2.1)
    for rel_path in (
        "docs/index.html",
        "docs/Documentation.md",
        "docs/examples/README.md",
        "docs/tutorials/README.md",
        "docs/tutorials/deep-sky-wbpp-openastroai.md",
    ):
        txt = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "OpenAstroAI v2.1" not in txt, f"Stale all-v2.1 wording in {rel_path}"
        assert "OpenAstroAI `v2.1.0`" not in txt, f"Stale all-v2.1.0 wording in {rel_path}"
        assert "v3.0" in txt, f"Missing v3.0 matrix reference in {rel_path}"

    # Published function/file counts must stay synchronized with docs/reference/README.md
    ref_readme = (REPO_ROOT / "docs" / "reference" / "README.md").read_text(encoding="utf-8")
    cm = re.search(r"Reference entries for \*\*([\d,]+)\*\* .*? in \*\*(\d+)\*\* first-party source files", ref_readme)
    assert cm is not None, "Could not parse counts from docs/reference/README.md"
    fn_count, file_count = cm.group(1), cm.group(2)
    assert fn_count in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert fn_count in (REPO_ROOT / "README_EN.md").read_text(encoding="utf-8")
    assert f"<strong>{fn_count}</strong><span>Indexed Functions across {file_count} Files</span>" in html_doc
    assert f"({file_count} first-party source files)" in (REPO_ROOT / "docs" / "Documentation.md").read_text(encoding="utf-8")
