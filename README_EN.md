# AstroLab — 32-bit Linear Astrophotography & RAW Darkroom

[![Release Gate](https://github.com/OpenAstroLab/astrolab/actions/workflows/release-check.yml/badge.svg)](https://github.com/OpenAstroLab/astrolab/actions/workflows/release-check.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/OpenAstroLab/astrolab?color=blue)](https://github.com/OpenAstroLab/astrolab/releases)
[![Website](https://img.shields.io/badge/Website-GitHub%20Pages-0ea5e9.svg)](https://openastrolab.github.io/astrolab/)
[![GitHub Wiki](https://img.shields.io/badge/Wiki-Documentation-8b5cf6.svg)](https://github.com/OpenAstroLab/astrolab/wiki)

[Website](https://openastrolab.github.io/astrolab/) · [Tutorials (4, Chinese)](docs/tutorials/README.md) · [Documentation](docs/Documentation.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki) · [CLI Examples (35, Chinese)](docs/examples/README.md) · [Function Wiki (1,428)](docs/reference/README.md) · [`llms.txt`](llms.txt)

> **[中文](README.md)** | **English**  
> **License**: [MIT License](LICENSE) · **Version**: `v11.6.0` · **Platform**: macOS Apple Silicon (`.dmg`, CI-verified) / Linux & Windows (Python Source Web + CLI)

**AstroLab** is a full-pipeline **32-bit floating-point linear** astrophotography & camera RAW darkroom workstation. It combines **WBPP 3.0 multi-night calibration & disk-streaming stacking, SPCC/SPFC spectrophotometric calibration, OpenAstroAI (v3.0/v2.1 per-model matrix) local ONNX/CoreML inference (Mono + RGB + spatially varying PSF), empirical PSF aberration restoration (`BXT-Lite`), 2D FFT periodic notch filtering, linear physical dehazing (`LinearDehaze`), widefield `Nightscape Pack` + sky-ground dual-stacking, `.SER` planetary lucky imaging**, and a **GPU-accelerated WebGL2 `RGBA16F` real-time preview**. Both the UI and the `./astrolab` CLI share the same **60** registered processes.

![AstroLab Darkroom UI](docs/images/astrolab_darkroom_ui.png)

---

## Showcase: `LinearDehaze` in Linear Space (Sony A7R II 42MP `.ARW`, 100% Crops)

Physical Dark Channel Prior + Fast Guided Filter scattering inversion in unstretched linear photon space recovers distant bridge towers, city skylines, and an approaching Boeing 747 through heavy marine haze with reduced high-contrast edge halos:

![LinearDehaze 100% Comparison](docs/images/dehaze_comparison.jpg)

---

## OpenAstroAI Local ONNX / CoreML Host (`v3.0.0` + `v2.1.0` Curated Matrix)

AstroLab includes built-in host support for all five [OpenAstroAI](https://github.com/OpenAstroLab/OpenAstroAI/releases) FP32 ONNX weights (downloaded on demand with SHA-256 verification) plus optional local Apple Silicon CoreML `.mlpackage` acceleration (with `astrolab_provenance.json` source-digest verification), supporting `linked` RGB color preservation, automatic 2D `psf_map` estimation, and low-SNR/pre-stretch/`co_gate` safety guardrails (`StarSep Mono` and `Deconv RGB+PSF` ship `v3.0.0`, while `Denoise` intentionally retains the two-control photometric `v2.1.0` checkpoint):

| Model ID | Profile | Pinned Release | Default Tile / Overlap / Guard | `--rgb-mode` | Default `--cond` | Capabilities & Guardrails |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `openastroai_denoise_v1` | `openastroai_denoise` | `v2.1.0` | `512 / 32 / 0` | `linked` | `[1.0, 0.65]` | Two-control Asinh denoise preserving photometric consistency, pinpoint stars & dust |
| `openastroai_starsep_rgb_v2` | `openastroai_starsep_rgb` | `v2.1.0` | `512 / 96 / 0` | `linked` | `—` | **RGB recommended**: native 3-channel color-preserving star separation with floor clamp |
| `openastroai_starsep_v1` | `openastroai_starsep` | `v3.0.0` | `512 / 96 / 0` | `independent` | `—` | Mono/narrowband SHO 512 multi-scale star separation with reduced saturated-core residuals |
| `openastroai_deconv_rgb_v2` | `openastroai_deconv_rgb` | `v3.0.0` | `640 / 256 / 96` | `linked` | `[1.0, 0.85, 0.65]` | **RGB recommended**: automatic 2D PSF field estimation, Correct-Only coma adapter & `co_gate` guard |
| `openastroai_deconv_v1` | `openastroai_deconv` | `v2.1.0` | `640 / 256 / 96` | `linked` | `[1.0, 0.85, 0.65]` | Mono spatially varying PSF deconvolution with low-SNR/pre-stretch damping |

```bash
# Download & SHA-256 verify all 5 pinned OpenAstroAI weights (shows outdated warning if local SHA mismatches)
./astrolab ai-models download --all-openastroai

# Linear deconv -> denoise -> extract additive stars -> MAS stretch -> recombine matching layers
./astrolab ai-run stack.fits --profile openastroai_deconv_rgb -o deconv.fits
./astrolab ai-run deconv.fits --profile openastroai_denoise --cond 1.0 0.65 -o denoised.fits
./astrolab ai-run denoised.fits --profile openastroai_starsep_rgb --stars-out stars.fits --stars-mode additive -o starless.fits
./astrolab run mas starless.fits -o starless_stretched.fits
./astrolab star-recombine --starless starless_stretched.fits --stars stars.fits --mode additive --strength 0.9 -o final.fits
```

---

## Quick Installation & Launch

### Option 1: macOS Apple Silicon Standalone App (Recommended)
1. Download `AstroLab-11.6.0-AppleSilicon.dmg` from [**GitHub Releases**](https://github.com/OpenAstroLab/astrolab/releases).
2. Drag **`AstroLab.app`** into your `Applications` folder.
3. **First-launch Gatekeeper bypass** (free ad-hoc signing):
   - **Method A**: Hold `Control` + click `AstroLab.app` in `Applications` → **Open** → click **Open** again (one-time only).
   - **Method B**: Or run in Terminal:
     ```bash
     xattr -cr /Applications/AstroLab.app && open /Applications/AstroLab.app
     ```

### Option 2: macOS / Linux from Source
```bash
git clone https://github.com/OpenAstroLab/astrolab.git
cd astrolab
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh
# Open http://127.0.0.1:8766 in your browser
```

### Option 3: Windows PowerShell from Source (CI currently verifies macOS Apple Silicon only)
```powershell
git clone https://github.com/OpenAstroLab/astrolab.git
cd astrolab
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.cli serve
# Use .\.venv\Scripts\python.exe -m backend.cli <subcommand> instead of bash ./astrolab
```

---

## Step-by-Step Tutorials (Chinese)

| Workflow | Summary | Guide (Chinese) |
| :--- | :--- | :--- |
| **1. Deep-Sky WBPP 3.0 + OpenAstroAI** | Calibration/stacking, blind WCS SPFC, OpenAstroAI (`v3.0/v2.1`) deconv/denoise/starsep, `MAS` stretch & recombination | [deep-sky-wbpp-openastroai.md](docs/tutorials/deep-sky-wbpp-openastroai.md) |
| **2. Widefield Milky Way & Nightscape** | `Nightscape Pack`, tracked sky+ground compositing & tripod `dual-stack` with auto cloudy-reference fallback | [nightscape-milkyway.md](docs/tutorials/nightscape-milkyway.md) |
| **3. Planetary & Lunar Lucky Imaging** | `.ser`/`.avi`/`.mp4` sharpness ranking, AP multipoint grid alignment & wavelet sharpening | [planetary-lucky-imaging.md](docs/tutorials/planetary-lucky-imaging.md) |
| **4. Camera RAW Darkroom & `LinearDehaze`** | 26 camera RAW formats, 3 decode strategies, EXIF readout & low-halo linear dehazing | [raw-linear-dehaze.md](docs/tutorials/raw-linear-dehaze.md) |

---

## Core Capabilities (`v11.6.0` · 60 Processes / 35 CLI Commands / 1,428 Indexed Functions)

- **32-bit Linear I/O & Apple Silicon SIMD**: FITS, XISF, 16/32-bit TIFF, and 26 camera RAW formats with 3 decode strategies (incl. 6×6 X-Trans); CI (`macos-15`) measured 42MP `LinearDehaze` in `0.963s` (`apple_neon_simd`), 4K `BXT-Lite` in `0.754s`, and Peak RSS `0.874 GB` across 3×42MP mmap stacks.
- **Deep-Sky Calibration & Astrometry**: Disk-streaming WBPP 3.0 (`winsorized_sigma`, `esd`, `linear_fit`, `NSG`, `CFA Drizzle`, `WBPPFSCL`), hint-free Quad-Hash + TAN-SIP blind solver, offline `Gaia DR3 / XPSD` 35-band calibration, and time-series differential photometry (AAVSO/CSV).
- **Local AI, Starscape & Planetary**: OpenAstroAI (`v3.0/v2.1`) + anonymous A/B blind-test workbench + `StarNet v2` / `GraXpert` / `CosmicClarity` ONNX host, continuous radial `BXT-Lite`, 2D FFT periodic notch filtering, `Nightscape Pack` (`widefield_defringe`, `round_edge_stars`, `thin_faint_stars`, `orton_dream_glow`), `nightscape dual-stack`, and `.SER` lucky imaging.

---

## Verification & CLI

```bash
# Run all 6 automated release gates (pytest + 52 benchmarks + GPU/memory redline + smoke + Playwright Chromium UI)
make release-check

# Run multi-brand real camera RAW & deep-sky FITS end-to-end stress test
.venv/bin/python scripts/realworld_stress_test.py

# Batch CLI (all 35 commands documented in docs/examples/README.md; pass --overwrite to replace existing outputs)
./astrolab auto input.fits -o output.fits --preset broadband_nebula
./astrolab ai-run stack.fits --profile openastroai_denoise -o denoised.fits
./astrolab nightscape dual-stack seq/*.fits -o dual.fits
./astrolab lucky capture.ser --keep 0.30 --ap-size 40 -o planet.fits
./astrolab star-separate input.fits --starless sl.fits --stars st.fits
./astrolab star-recombine --starless sl.fits --stars st.fits --mode screen --strength 0.9 -o out.fits
./astrolab benchmark
```

- WBPP stages intermediate frames on disk and uses a shared scale for FITS inputs. The master FITS header records the divisor in `WBPPFSCL`.
- The photometry CLI reads FITS timestamps and filter metadata. Use `--times-jd` for explicit UTC exposure midpoints and `--filter` for an explicit band.

## Contributing & License
Released under the [MIT License](LICENSE). Contributions and real camera RAW/FITS compatibility samples are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
