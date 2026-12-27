# AstroLab — 32-bit Linear Astrophotography & RAW Darkroom

[![Release Gate](https://github.com/OpenAstroLab/astrolab/actions/workflows/release-check.yml/badge.svg)](https://github.com/OpenAstroLab/astrolab/actions/workflows/release-check.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/OpenAstroLab/astrolab?color=blue)](https://github.com/OpenAstroLab/astrolab/releases)
[![Website](https://img.shields.io/badge/Website-GitHub%20Pages-0ea5e9.svg)](https://openastrolab.github.io/astrolab/)
[![GitHub Wiki](https://img.shields.io/badge/Wiki-Documentation-8b5cf6.svg)](https://github.com/OpenAstroLab/astrolab/wiki)

[官网主页](https://openastrolab.github.io/astrolab/) · [实战教程 (4 篇)](docs/tutorials/README.md) · [文档总览](docs/Documentation.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki) · [CLI 示例 (35 命令)](docs/examples/README.md) · [函数 Wiki (1,428 条目)](docs/reference/README.md) · [`llms.txt`](llms.txt)

> **中文** | **[English](README_EN.md)**  
> **开源协议**: [MIT License](LICENSE) · **当前版本**: `v11.6.0` · **支持平台**: macOS Apple Silicon (`.dmg` 原生包，CI 实测) / Linux & Windows (源码 Web + CLI 模式)

**AstroLab** 是一款全流程 **32-bit 浮点线性** 天文摄影后期与相机 RAW 暗房工作台：集成了 **WBPP 3.0 多夜校准叠加、SPCC/SPFC 光谱定标、OpenAstroAI（v3.0/v2.1 混合优选）本地 ONNX/CoreML 推理（Mono + RGB + 空变 PSF）、连续径向物理像差复原 (`BXT-Lite`)、2D FFT 周期条纹消除、线性物理去雾 (`LinearDehaze`)、银河星野 `Nightscape Pack` 与双栈、行星 `.SER` 幸运成像** 以及 **WebGL2 `RGBA16F` GPU 加速实时预览**。UI 与 `./astrolab` CLI 共享同一套 **60 项** 注册处理操作。

![AstroLab Darkroom UI](docs/images/astrolab_darkroom_ui.png)

---

## 实拍效果：`LinearDehaze` 线性物理去雾（Sony A7R II 42MP `.ARW` 100% 局部对比）

在未做 Gamma 压缩的 32-bit 线性光强空间执行暗通道先验 + 快速导向滤波大气散射反演，显著降低高反差边缘光晕，从重度海雾中还原远方青州航道桥主塔、澳门天际线与降落中的波音 747 货机：

![LinearDehaze 100% Comparison](docs/images/dehaze_comparison.jpg)

---

## OpenAstroAI 本地 ONNX / CoreML 引擎（`v3.0.0` + `v2.1.0` 测光优选矩阵）

AstroLab 内置对 [OpenAstroAI](https://github.com/OpenAstroLab/OpenAstroAI/releases) 五个 FP32 ONNX 模型（Mono + RGB）的支持（权重按需下载并校验 SHA-256，可选本地 Apple Silicon CoreML `.mlpackage` 加速并支持 `astrolab_provenance.json` 来源校验，支持 `linked` RGB 保色归一化、自动 2D `psf_map` 估计与低 SNR/预拉伸 + `co_gate` 护栏；其中 `StarSep Mono` 与 `Deconv RGB+PSF` 升级至 `v3.0.0`，`Denoise` 保持两控测光保真 `v2.1.0`）：

| 模型 ID | Profile | 绑定版本 | 默认分块 / 重叠 / Guard | `--rgb-mode` | 默认 `--cond` | 核心能力与护栏 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `openastroai_denoise_v1` | `openastroai_denoise` | `v2.1.0` | `512 / 32 / 0` | `linked` | `[1.0, 0.65]` | Asinh 域测光一致性导向降噪（保持两控测光保真，保留弱星与暗尘埃细丝） |
| `openastroai_starsep_rgb_v2` | `openastroai_starsep_rgb` | `v2.1.0` | `512 / 96 / 0` | `linked` | `—` | **宽带 RGB 推荐**：原生 3 通道保色去星与底噪夹紧 |
| `openastroai_starsep_v1` | `openastroai_starsep` | `v3.0.0` | `512 / 96 / 0` | `independent` | `—` | 单通道/窄带 SHO 512 多尺度上下文去星（过饱和星核与长星芒残留显著降低） |
| `openastroai_deconv_rgb_v2` | `openastroai_deconv_rgb` | `v3.0.0` | `640 / 256 / 96` | `linked` | `[1.0, 0.85, 0.65]` | **宽带 RGB 推荐**：自动 2D PSF 场先验彩色空变反卷积 + Correct-Only 强彗差校正与 `co_gate` 护栏 |
| `openastroai_deconv_v1` | `openastroai_deconv` | `v2.1.0` | `640 / 256 / 96` | `linked` | `[1.0, 0.85, 0.65]` | 单通道空变 PSF 彗差反卷积；低 SNR / 预拉伸自动衰减防亮斑 |

```bash
# 按需下载并校验 OpenAstroAI 全部 5 个绑定权重（本地哈希过期会在 UI 标注 [旧版本/需更新] 并在 CLI 报警）
./astrolab ai-models download --all-openastroai

# 线性反卷积 -> 线性降噪 -> 提取加法星点层 -> MAS 非线性拉伸 -> 匹配模式星点回融
./astrolab ai-run stack.fits --profile openastroai_deconv_rgb -o deconv.fits
./astrolab ai-run deconv.fits --profile openastroai_denoise --cond 1.0 0.65 -o denoised.fits
./astrolab ai-run denoised.fits --profile openastroai_starsep_rgb --stars-out stars.fits --stars-mode additive -o starless.fits
./astrolab run mas starless.fits -o starless_stretched.fits
./astrolab star-recombine --starless starless_stretched.fits --stars stars.fits --mode additive --strength 0.9 -o final.fits
```

---

## 快速安装与启动

### 方式一：macOS Apple Silicon 独立安装包（推荐）
1. 前往 [**GitHub Releases**](https://github.com/OpenAstroLab/astrolab/releases) 下载 `AstroLab-11.6.0-AppleSilicon.dmg`。
2. 打开 `.dmg`，将 **`AstroLab.app`** 拖入 `应用程序 (Applications)` 文件夹。
3. **首次打开解除 macOS Gatekeeper 拦截**（采用免费 Ad-hoc 本地签名）：
   - **方法 A**：在 `应用程序` 中 **按住 `Control` 点击 `AstroLab.app` → 打开 → 再次点击“打开”**（仅需一次）。
   - **方法 B**：或在终端执行：
     ```bash
     xattr -cr /Applications/AstroLab.app && open /Applications/AstroLab.app
     ```

### 方式二：macOS / Linux 源码启动
```bash
git clone https://github.com/OpenAstroLab/astrolab.git
cd astrolab
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh
# 浏览器打开 http://127.0.0.1:8766
```

### 方式三：Windows PowerShell 源码启动（当前 CI 仅实测 macOS Apple Silicon）
```powershell
git clone https://github.com/OpenAstroLab/astrolab.git
cd astrolab
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.cli serve
# CLI 请使用 .\.venv\Scripts\python.exe -m backend.cli <子命令>
```

---

## 实战教程（端到端工作流）

| 题材 | 说明 | 教程入口 |
| :--- | :--- | :--- |
| **1. 深空 WBPP 3.0 + OpenAstroAI** | 多夜校准叠加、盲解 SPFC、OpenAstroAI (v3.0/v2.1) 反卷积/降噪/去星、`MAS` 拉伸与回融 | [deep-sky-wbpp-openastroai.md](docs/tutorials/deep-sky-wbpp-openastroai.md) |
| **2. 广角银河与星野地景双栈** | `Nightscape Pack` 四件套、`composite` 合成与自动切换多云参考帧的 `dual-stack` | [nightscape-milkyway.md](docs/tutorials/nightscape-milkyway.md) |
| **3. 行星与月面 `.SER` 幸运成像** | `.ser`/`.avi`/`.mp4` 自动选帧、AP 多点对齐叠加与线性小波锐化 | [planetary-lucky-imaging.md](docs/tutorials/planetary-lucky-imaging.md) |
| **4. 相机 RAW 与 `LinearDehaze`** | 支持 26 种 RAW 格式及三种解码策略、EXIF 提取与低光晕线性去雾 | [raw-linear-dehaze.md](docs/tutorials/raw-linear-dehaze.md) |

> 更多速查：[实战教程中心](docs/tutorials/README.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki) · [OpenAstroAI 与星野指南 (Wiki)](https://github.com/OpenAstroLab/astrolab/wiki/OpenAstroAI-and-Nightscape-Guide)

---

## 核心能力矩阵（`v11.6.0` · 60 项处理 / 35 个 CLI 命令 / 1,428 个源码索引）

| 模块 | 核心特性 |
| :--- | :--- |
| **线性 I/O 与硬件加速** | FITS / XISF / 16·32-bit TIFF / 26 种相机 RAW 格式与三种解码策略（含 6×6 X-Trans）；Apple Silicon NEON/SIMD 加速（CI `macos-15` 测得 42MP Dehaze `0.963s`、4K BXT `0.754s`）；`mmap` 内存红线（3×42MP Peak RSS `0.874 GB`） |
| **深空校准与叠加** | 300 帧 60MP 行条带磁盘流式 WBPP、`winsorized_sigma` / `esd` / `linear_fit`、`NSG` 测光梯度对齐、2× Drop-Shrink & CFA Drizzle |
| **本地 AI 与像差复原** | OpenAstroAI `v3.0/v2.1` (`Denoise` / `StarSep` / `Deconv` Mono+RGB) + 匿名 A/B 盲测工作台 + `StarNet++ v2` / `GraXpert` / `CosmicClarity` 宿主（SHA-256 检验 + 预拉伸/低 SNR/`co_gate` 护栏）、连续径向 `BXT-Lite`、2D FFT 周期条纹消除 |
| **天文测绘、定标与扩展** | 无提示 Quad-Hash + TAN-SIP 盲解星、WCS 矢量星图叠加、可挂载离线 `Gaia DR3 / XPSD` 35 波段索引、时间序列差分测光（AAVSO/CSV）、安全沙盒插件（`~/.astrolab/plugins/*.py`） |
| **星野地景与行星幸运** | `Nightscape Pack`（`widefield_defringe`、`round_edge_stars`、`thin_faint_stars`、`orton_dream_glow`）、`nightscape composite / dual-stack`（自动优选星点参考帧并剔除未通过配准的废帧）、`.SER`/`.AVI` 幸运成像、泊松无缝马赛克、HDR、彗星分离 |

---

## CLI 批处理与自检门禁

```bash
# 运行全部 6 大发布门禁 (pytest + 52 科学基准 + GPU/内存红线 + 独立应用冒烟 + Playwright Chromium WebGL2 门禁)
make release-check

# 多品牌真机 RAW & 深空 FITS 端到端压测
.venv/bin/python scripts/realworld_stress_test.py

# 常用 CLI 批处理示例（全部 35 个命令见 docs/examples/README.md；默认禁止覆盖已有输出，需覆盖可加 --overwrite）
./astrolab auto input.fits -o output.fits --preset broadband_nebula
./astrolab ai-run stack.fits --profile openastroai_denoise -o denoised.fits
./astrolab nightscape dual-stack seq/*.fits -o dual.fits
./astrolab lucky capture.ser --keep 0.30 --ap-size 40 -o planet.fits
./astrolab star-separate input.fits --starless sl.fits --stars st.fits
./astrolab star-recombine --starless sl.fits --stars st.fits --mode screen --strength 0.9 -o out.fits
./astrolab benchmark
```

- WBPP 将中间帧暂存到磁盘。流程采用共同的 FITS 像素缩放，主图头中的 `WBPPFSCL` 记录缩放除数。
- 测光 CLI 读取 FITS 时间和滤镜，时间也可用 `--times-jd` 指定为曝光中点的 UTC JD，滤镜可用 `--filter` 指定。

---

## 致谢与社区参与
欢迎通过 [Issues](https://github.com/OpenAstroLab/astrolab/issues) 提交 Bug 或各品牌相机 RAW / 非标 FITS 兼容样本，贡献指南见 [CONTRIBUTING.md](CONTRIBUTING.md)。
