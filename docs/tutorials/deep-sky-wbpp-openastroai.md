# 教程 1：深空天体 WBPP 3.0 校准叠加 + OpenAstroAI (v3.0/v2.1) 全链路后期

[返回教程中心](README.md) · [文档总览](../Documentation.md) · [CLI 示例](../examples/README.md) · [源码函数索引](../reference/README.md)

本教程演示如何把一组深空多夜原始帧（亮场 / 暗场 / 偏置 / 平场），通过 **WBPP 3.0 线性叠加**、**OpenAstroAI (`v3.0.0` + `v2.1.0` 精选矩阵) 本地 ONNX/CoreML 推理** 与 **匹配模式星点分离/回融**，输出 16/32-bit 成片。

---

## 第一步：WBPP 3.0 校准、配准与叠加

### Web 工作台操作
1. 点击顶栏 **`叠加`** 打开 WBPP 3.0，分别载入 Lights、Darks、Biases、Flats（支持 macOS 本地文件夹直读与多滤镜自动分组）。
2. 选择拒绝算法（如 `winsorized_sigma` / `esd` / `linear_fit`）及可选 `2× Drop-Shrink` / `CFA Drizzle`。
3. 开始叠加；主图生成后会自动进入线性暗房视口并开启预览 Auto-STF。

### CLI 等价命令
```sh
./astrolab stack \
  --lights data/lights/*.fits \
  --darks data/darks/*.fits \
  --biases data/biases/*.fits \
  --flats data/flats/*.fits \
  --method winsorized_sigma \
  -o work/master_stack.fits
```

> **说明**：WBPP 将中间校准帧流式落盘，并对 FITS 输入统一共享像素缩放系数；主图 FITS 头关键字 `WBPPFSCL` 记录了该缩放除数。

---

## 第二步：线性阶段预清理（裁边 / 去光害 / 光谱校色）

在执行 AI 反卷积或降噪前，保持图像处于 **未拉伸的 32-bit 线性光强空间**：

```sh
# 1. 自动净切叠加黑边
./astrolab run auto_crop work/master_stack.fits -o work/01_crop.fits

# 2. 多尺度背景提取（或使用 mgc 参考底图去光害）
./astrolab run gc work/01_crop.fits -o work/02_gc.fits

# 3. 无提示盲解天体测量并写入 WCS，再执行 SPFC 光谱校色
./astrolab solve work/02_gc.fits --scale 1.5 -o work/02_wcs.fits
./astrolab spfc work/02_wcs.fits --white-ref G2V -o work/03_linear_clean.fits
```

---

## 第三步：下载并校验 OpenAstroAI（`v3.0.0` + `v2.1.0` 精选矩阵）本地权重

AstroLab 内置对 [OpenAstroAI Releases](https://github.com/OpenAstroLab/OpenAstroAI/releases) 五个绑定 FP32 ONNX 权重（`StarSep Mono` 与 `Deconv RGB+PSF` 使用 `v3.0.0`，`Denoise` 刻意保留双控测光保真的 `v2.1.0`，`StarSep RGB` 与 `Deconv Mono+PSF` 使用 `v2.1.0`）的宿主支持，首次使用前一次性按需拉取并完成 SHA-256 校验：

```sh
./astrolab ai-models download --all-openastroai
./astrolab ai-models status
```

| 模型 ID | Profile | 绑定版本 | 默认分块 / 重叠 / Guard | `--rgb-mode` | 默认 `--cond` | 用途与护栏 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `openastroai_deconv_rgb_v2` | `openastroai_deconv_rgb` | `v3.0.0` | `640 / 256 / 96` | `linked` | `[1.0, 0.85, 0.65]` | **彩色推荐**：自动估计 2D PSF 场（`psf_map`）、Correct-Only 强彗差适配与 `co_gate` 防误触发护栏 |
| `openastroai_deconv_v1` | `openastroai_deconv` | `v2.1.0` | `640 / 256 / 96` | `linked` | `[1.0, 0.85, 0.65]` | 单通道/窄带空变 PSF 反卷积 |
| `openastroai_denoise_v1` | `openastroai_denoise` | `v2.1.0` | `512 / 32 / 0` | `linked` | `[1.0, 0.65]` | 双控 Asinh 域测光一致性导向降噪，保留弱星与尘埃细丝 |
| `openastroai_starsep_rgb_v2` | `openastroai_starsep_rgb` | `v2.1.0` | `512 / 96 / 0` | `linked` | — | **彩色推荐**：原生 3 通道保色去星与底噪夹紧 |
| `openastroai_starsep_v1` | `openastroai_starsep` | `v3.0.0` | `512 / 96 / 0` | `independent` | — | 单通道/窄带 SHO 512 多尺度去星与连续谱填补 |

> 若本地权重与内置 manifest（清单）SHA-256 不一致，Web UI 会在模型名称旁标注 **`[旧版本/需更新]`**，推理结果也会返回过期告警（`weight_outdated=True` / CLI `[WARN]`），重新执行 `download --all-openastroai` 即可覆盖更新。

---

## 第四步：线性 AI 反卷积与降噪

### Web 工作台操作
1. 打开 **`冲洗 → 4 复原降噪 → AI ONNX 推理`** 面板，先执行 `openastroai_deconv_rgb`（窄带单通道可选 `openastroai_deconv`），再执行 `openastroai_denoise`。
2. 保持勾选 **`跟随 Profile 推荐默认参数`**，让后端自动使用每个模型验证过的 `tile_size / overlap / guard_margin / auto_linear_norm / rgb_mode / cond_vec`。

### CLI 命令
```sh
# 1. 空变 PSF 反卷积（省略 --tile/--overlap 时自动使用 640/256/96 与条件 [1.0, 0.85, 0.65]）
./astrolab ai-run work/03_linear_clean.fits \
  --profile openastroai_deconv_rgb \
  -o work/04_deconv.fits

# 2. 线性降噪（强降噪 1.0，保留 0.65 细节）
./astrolab ai-run work/04_deconv.fits \
  --profile openastroai_denoise \
  --cond 1.0 0.65 \
  -o work/05_denoised.fits
```

> 若输入图已经是 8-bit 或提前做过非线性拉伸，AstroLab 会在终端输出 `[WARN]` 并在工作台右上角弹出警告与 `deconv_damped` 提示。

---

## 第五步：星点分离、非线性拉伸与匹配模式回融

> 请根据分离星点层时所用的数学模式选择对应的回融方式：
> - **AI 加法残差层（`--stars-mode additive`）**：通过截断负残差后的 `stars = clip(input - starless, 0, 1)` 提取，应搭配 `star-recombine --mode additive`（若 AI 局部输出略高于原图，负残差截断处会产生微小正偏移，CLI 会输出 `[WARN]` 提示）。
> - **传统多尺度抠洞层（`star-separate`）**：采用 Screen 逆运算 `1 - (1 - input) / (1 - starless)` 提取，应搭配 `star-recombine --mode screen`。

### 方式 A：OpenAstroAI StarSep + 加法回融（宽带 RGB 推荐）
```sh
# 1. 分离 starless 与加法星点层
./astrolab ai-run work/05_denoised.fits \
  --profile openastroai_starsep_rgb \
  --stars-out work/06_stars_additive.fits \
  --stars-mode additive \
  -o work/06_starless_linear.fits

# 2. 对 starless 单独执行 MAS 自适应拉伸（也可在工作台「编辑」标签用 GHS / HDRMT / Curves 精修）
./astrolab run mas work/06_starless_linear.fits -o work/07_starless_stretched.fits

# 3. 按 additive 模式将星点回融至拉伸后的星云底图
./astrolab star-recombine \
  --starless work/07_starless_stretched.fits \
  --stars work/06_stars_additive.fits \
  --mode additive \
  --strength 0.90 \
  -o work/08_final_recombined.fits
```

### 方式 B：传统多尺度抠洞分离 + Screen 回融（无需下载 AI 权重）
```sh
./astrolab star-separate work/05_denoised.fits \
  --starless work/06_classic_starless.fits \
  --stars work/06_classic_stars_screen.fits

./astrolab run mas work/06_classic_starless.fits -o work/07_classic_starless_stretched.fits

./astrolab star-recombine \
  --starless work/07_classic_starless_stretched.fits \
  --stars work/06_classic_stars_screen.fits \
  --mode screen \
  --strength 0.90 \
  -o work/08_classic_recombined.fits
```

---

## 第六步：无损导出成片

- **Web 工作台**：点击右上角金色 **`导出`**，可选 `16-bit TIFF` / `32-bit TIFF` / `FITS` / `XISF` 与 `Display P3` / `AdobeRGB` / `sRGB` ICC 配置。
- **CLI 批量导出**（注意：`08_final_recombined.fits` 已在第五步拉伸完毕，直接导出 `tiff16` 即为可见成片）：

```sh
./astrolab convert work/08_final_recombined.fits --to tiff16 --icc display_p3 -o work/export
```
