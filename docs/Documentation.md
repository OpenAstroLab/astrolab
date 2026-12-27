# AstroLab · 32-bit linear astrophotography and scientific calibration (`v11.6.0`)

> [Official Website](https://openastrolab.github.io/astrolab/) · [实战教程 Tutorials (中文)](https://github.com/OpenAstroLab/astrolab/blob/main/docs/tutorials/README.md) · [CLI 示例 Examples (中文)](https://github.com/OpenAstroLab/astrolab/blob/main/docs/examples/README.md) · [Function Wiki](https://github.com/OpenAstroLab/astrolab/blob/main/docs/reference/README.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki) · [`llms.txt`](https://openastrolab.github.io/astrolab/llms.txt) · [`llms-full.txt`](https://openastrolab.github.io/astrolab/llms-full.txt)

AstroLab (`v11.6.0`, MIT License) is a macOS Apple Silicon (`.dmg`, CI-verified) and Linux/Windows (Python source Web + CLI) 32-bit floating-point linear astrophotography studio and camera RAW darkroom. It integrates WBPP 3.0 multi-night calibration & disk-streaming stacking, SPCC/SPFC spectrophotometric calibration, blind Quad-Hash TAN-SIP astrometry, local ONNX/CoreML OpenAstroAI (`v3.0.0` StarSep Mono & Deconv RGB + `v2.1.0` photometric Denoise, StarSep RGB & Deconv Mono), anonymous A/B blind-test workbench, `BXT-Lite` empirical PSF deconvolution, `LinearDehaze` physical dehazing, `.SER` planetary lucky imaging, sky-ground nightscape dual-stacking, and differential aperture photometry. The CLI (`./astrolab` / `python -m backend.cli`, 35 commands) shares the same 60-operation registry (`backend/registry.py`) as the GPU-accelerated WebGL2 `RGBA16F` UI.

## Core Modules & Tutorials (Chinese)

| Workflow | Core Capabilities | Guide (Chinese) |
| :--- | :--- | :--- |
| **Deep-Sky & OpenAstroAI (v3.0/v2.1)** | WBPP 3.0 (`winsorized_sigma` / `esd` / `CFA Drizzle`), `GC`/`MGC`, `SPFC`, local ONNX Mono/RGB `Denoise` (`v2.1.0`), `StarSep` (`v3.0.0`/`v2.1.0`), `Deconv` (`v3.0.0`/`v2.1.0`, `psf_map`), `MAS`/`GHS`, matched `star-recombine` (`additive`/`screen`) | [深空 WBPP + OpenAstroAI 教程](tutorials/deep-sky-wbpp-openastroai.md) |
| **Widefield Milky Way & Nightscape** | `Nightscape Pack` (`widefield_defringe`, `round_edge_stars`, `thin_faint_stars`, `orton_dream_glow`), `nightscape composite`, tripod `dual-stack` with auto cloudy-reference fallback | [广角银河与星野双栈教程](tutorials/nightscape-milkyway.md) |
| **Planetary & Lunar Lucky Imaging** | `.ser`/`.avi`/`.mp4`/sequence sharpness sorting, AP multipoint alignment, linear wavelet sharpening | [行星与月面幸运成像教程](tutorials/planetary-lucky-imaging.md) |
| **Camera RAW Darkroom & Dehaze** | 26 camera RAW formats (incl. 6×6 X-Trans), EXIF inspector, low-halo 32-bit `LinearDehaze`, 16/32-bit TIFF & ICC export | [相机 RAW 暗房与 LinearDehaze 教程](tutorials/raw-linear-dehaze.md) |

## Documentation & Reference Index

- [实战教程中心 (4 篇端到端教程，中文)](tutorials/README.md)
- [Basic CLI & feature examples (35 commands, 中文)](examples/README.md)
- [60 Registered processing operations](examples/Registered-Processes.md)
- [Source Function Wiki (87 first-party source files)](reference/README.md)
- [中文首页 (GitHub)](https://github.com/OpenAstroLab/astrolab/blob/main/README.md) · [English README (GitHub)](https://github.com/OpenAstroLab/astrolab/blob/main/README_EN.md) · [ROADMAP (GitHub)](https://github.com/OpenAstroLab/astrolab/blob/main/ROADMAP.md)
- [macOS Apple Silicon `.dmg` Releases](https://github.com/OpenAstroLab/astrolab/releases)

## Common questions (FAQ)

### 如何安全打开首次下载的 macOS `AstroLab.app`？

`AstroLab-11.6.0-AppleSilicon.dmg` 使用免费 Ad-hoc 本地签名（无付费 Apple Developer ID），首次启动会被 macOS Gatekeeper 拦截。可在 `应用程序` 中按住 `Control` 点击 `AstroLab.app` → **打开** → 再次确认；或在终端执行 `xattr -cr /Applications/AstroLab.app && open /Applications/AstroLab.app`。

### 如何批量应用同一个处理流程？

在工作台导出 JSON 配方，然后使用 `./astrolab process` 对单张或整目录图像运行。`ai-run`、`star-separate`、`star-recombine`、`nightscape`、`lucky`、`process`、`run`、`auto` 与 `convert` 均默认先规范化输出扩展名再通过 `_check_output_paths` 检查冲突并拒绝覆盖；如确认需要覆盖，显式传入 `--overwrite`。

### 如何下载并更新 OpenAstroAI（`v3.0.0` + `v2.1.0` 精选矩阵）本地模型，出现 `[旧版本/需更新]` 怎么办？

运行 `./astrolab ai-models download --all-openastroai`（或在工作台 AI 面板点击一键下载）即可按需拉取经过 SHA-256 校验的 5 个绑定权重（`StarSep Mono` 与 `Deconv RGB+PSF` 为 `v3.0.0`，`Denoise`、`StarSep RGB` 与 `Deconv Mono+PSF` 保留 `v2.1.0`）。若内置 manifest 更新后本地文件 SHA-256 不一致，界面会标注 `[旧版本/需更新]`，推理结果也会输出 `weight_outdated` 告警，重新下载即可刷新。

### 为什么推荐在线性阶段运行 OpenAstroAI，遇到警告怎么办？

`openastroai_deconv*` 与 `openastroai_denoise` 在 32-bit 线性光强域效果最稳。开启 `auto_linear_norm` 且保持勾选 Profile 默认参数时，若传入 8-bit 或已做非线性拉伸的图像，AstroLab 会自动检测并发出告警，反卷积还会启用保护衰减防暗角亮斑伪影。

### `star-recombine` 的 `--mode additive` 和 `--mode screen` 有什么区别？

`--mode additive`（`starless + strength * stars`）对应 AI `--stars-mode additive` 线性减法并截断负残差后的星点层；`--mode screen`（`1 - (1 - starless) * (1 - strength * stars)`）对应传统 `star-separate` 生成的 Screen 星点层，也可避免已拉伸底图回融时亮星核心过曝。

### 三脚架拍摄序列中有多云或抖动废帧，`nightscape dual-stack` 如何处理？

`dual-stack` 会先统计每帧天空有效星点数：若默认中间帧星点不足（如中间帧被云遮挡），自动改选星点数最多的清晰帧作为参考（也可用 `--ref-index` 手动指定）；随后对配准星点 `< 3` 或对齐残差 `> 3.0 px` 的帧仅剔除其天空部分并计入 `rejected_sky_frames`。若有效天空帧少于 2 帧，将保留地景叠加并在 `warnings` 中明确告警天空已降级。

### `convert --to tiff16 --stf` 为什么导出的 TIFF 看起来还是偏暗？

`--stf` 显示拉伸仅作用于 `png` 与 `jpeg` 预览导出；`fits` / `xisf` / `tiff16` / `tiff32` 默认保持线性数据。若需要已拉伸、看图软件直接明亮可见的 16-bit TIFF，请先运行 `./astrolab run mas input.fits -o stretched.fits`，再执行 `convert stretched.fits --to tiff16`。

### 相机 RAW 的三种解码策略怎么选，怎么验证发布版的科学精度？

- `RAW:天文线性`：不做相机白平衡与 Gamma，输出纯线性传感器响应；
- `RAW:摄影色彩`：保留相机白平衡矩阵但仍在 32-bit 线性域，适合 `LinearDehaze` 物理去雾；
- `RAW:原始CFA`：保留未去马赛克 Bayer / X-Trans 原图供科学校准。

运行 `./astrolab benchmark` 可复测全部 52 项科学真值基准；执行 `make release-check` 会依次跑完 Apple Silicon 6 大发布门禁。

## Versioned references

Examples and function signatures follow this branch. Open the same path under the release tag when working with an installed release.
