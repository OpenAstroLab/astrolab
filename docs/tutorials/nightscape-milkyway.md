# 教程 2：广角银河与星野地景双栈教程

[返回教程中心](README.md) · [文档总览](../Documentation.md) · [CLI 示例](../examples/README.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki)

本教程覆盖两类常见星野拍摄工作流：
1. **单张高光圈广角银河精修**（`Nightscape Pack` 四件套）
2. **三脚架固定机位多帧序列** 与 **赤道仪跟踪天空 + 静止地景** 合成（自动多云参考帧切换与坏帧剔除 + 树冠前景边缘平滑过渡）

---

## 场景一：单张广角银河 `Nightscape Pack`

面向 14mm–35mm 大光圈广角镜头常见的边角彗差、亮星紫边、稠密暗弱背景星压制与银河亮区柔雾氛围：

```sh
# 一键预设（自动串联广角星野常用步骤）
./astrolab auto raw/milkyway.ARW --preset nightscape_milkyway -o work/mw_preset.fits
```

如需在 Web 工作台或 CLI 中精细分步调控 4 个专有算子：

| 算子 ID | 作用 | 推荐顺序 |
| :--- | :--- | :--- |
| `widefield_defringe` | 抑制亮星边缘蓝紫/品红轴向色差，同时保护 Hα 红区与冷色夜空 | 1 |
| `round_edge_stars` | 修复广角四角边缘的彗差/像散拖尾，重建近圆形点源 | 2 |
| `thin_faint_stars` | 按局部星等阈值选择性压薄背景碎星，保留亮主星星座轮廓 | 3 |
| `orton_dream_glow` | 对暗弱区零扰动，仅在亮星与银心高光触发去色柔雾溢光 | 4 |

```sh
./astrolab run widefield_defringe raw/milkyway.ARW -o work/01_defringe.fits
./astrolab run round_edge_stars work/01_defringe.fits -o work/02_round.fits
./astrolab run thin_faint_stars work/02_round.fits -o work/03_thin.fits
./astrolab run orton_dream_glow work/03_thin.fits -o work/04_mw_final.fits
```

---

## 场景二：赤道仪跟踪天空 + 静止地景合成（`nightscape composite`）

当你使用赤道仪追踪拍了干净的跟踪天空图 `sky.fits`，同时在同一机位关闭赤道仪拍摄了地景曝光 `ground.fits`（还可选一张人物/灯光补光前景帧 `subject.fits`）：

```sh
./astrolab nightscape composite \
  --sky data/tracked_sky.fits \
  --ground data/static_ground.fits \
  -o work/nightscape_composite.fits
```

AstroLab 会自动依据 sRGB 树冠/山脊轮廓生成柔和前景 Alpha 遮罩，压低森林剪影暗部彩噪、夹紧树梢伪亮边，输出平滑自然的山地/树林天地过渡。CLI 会打印 `地景像素` 与 `天空`（对应后端 `matte["sky_fraction"]`）占比以供核验抠像范围。

---

## 场景三：固定三脚架序列天地分离双叠加（`nightscape dual-stack`）

未使用赤道仪时，多张连续广角曝光会让星空相对地景缓慢位移。`dual-stack` 会自动同时做两件事：
1. 对地景通道直接静止均值/Winsorized 稳健叠加压噪；
2. 自动选出星点充足的参考帧（默认优先中间帧，若中间帧星点不足或被云遮挡，会自动改选星点数最多的清晰帧作为参考；也可用 `--ref-index 0` 手动指定），再计算各帧天空刚性配准矩阵并融合回静止地景前景。

```sh
./astrolab nightscape dual-stack data/tripod_seq/*.fits -o work/tripod_dual.fits
```

### 配准质量检查与降级保护
在星点过少（遮挡/薄云）或帧间对齐误差超过阈值（默认 `max_align_rms=3.0 px`、`min_matched_stars=3`）时，AstroLab 会自动跳过未通过校验帧的天空部分，若序列中所有帧均无足够星点则会在终端与结果中发出降级告警；后端 `info` 字典与 CLI 会返回以下核验字段：
- `frame_count`：输入总帧数
- `reference_index` 与 `reference_selection_reason`：实际使用的参考帧索引及选择原因（`auto_middle` / `auto_best_stars_fallback` / `explicit` / `no_valid_sky_reference`）
- `sky_frames_used`：实际参与天空叠加的合格帧数
- `rejected_sky_frames`：被剔除帧的对象列表（每项含 `frame_index`、`matched_stars`、`rms_px`、`reason`）
- `align_rms_px`（逐帧对齐残差列表，未对齐帧记为 `99.0`）与 `valid_align_rms_median_px`（合格天空帧有效 RMS 中位数，CLI 直接打印）
- `sky_stack_degraded` 与 `warnings`：若合格天空帧不足 2 帧或无有效参考帧，标记降级并在 CLI 打印 `[WARN]`

叠加完成后，可继续在 `work/tripod_dual.fits` 上运行 `Nightscape Pack`、先做 `./astrolab run mas` 拉伸再导出 16-bit TIFF，或直接 `./astrolab convert work/tripod_dual.fits --to png --stf -o work/preview` 导出预览图。
