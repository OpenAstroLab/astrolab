# 教程 4：相机 RAW 线性暗房与 `LinearDehaze` 重度去雾教程

[返回教程中心](README.md) · [文档总览](../Documentation.md) · [CLI 示例](../examples/README.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki)

大多数商业修图软件先对 RAW 套用相机风格化 S 曲线、高光滚降和非线性 Gamma，再做“去朦胧”，容易在建筑天际线、山脊或亮源边缘生成明显黑/白光晕并损失远景反差。AstroLab 支持 **26 种相机 RAW 格式**（`.ARW`、`.CR3`、`.NEF`、`.RAF` 含 6×6 X-Trans、`.DNG`、`.ORF` 等）与三种解码策略，在 **纯 32-bit 线性光强空间** 直接完成散射大气反演，显著降低高反差边缘光晕。

![LinearDehaze 100% 局部对比](../images/dehaze_comparison.jpg)

---

## 第一步：选择合适的 RAW 解码模式（Web 工作台）

将 `.ARW / .CR3 / .NEF / .RAF` 等文件拖入工作台后，可在顶栏左上角切换 3 种零 Gamma 压缩的 32-bit 浮点解码策略：

1. **`RAW:天文线性`**：关闭相机白平衡与 Gamma 压缩，输出纯线性传感器响应（推荐深空/银河后期）。
2. **`RAW:摄影色彩`**：保留相机标准白平衡矩阵，但图像数据仍保持在 32-bit 线性光强域（推荐自然风光、航拍、远摄城市天际线去雾）。
3. **`RAW:原始CFA`**：保留未去马赛克的原始 Bayer / X-Trans 单通道马赛克数据，用于科学平场分析或 CFA Drizzle。

导入同时，左侧栏自动解析并展示 **相机机型、镜头型号、焦距、光圈、快门、ISO 与 CFA 排列**。

---

## 第二步：在线性空间执行 `LinearDehaze` 物理去雾

### Web 工作台操作
1. 确保顶栏解码模式为 **`RAW:摄影色彩`**（风景/城市长焦）或 **`RAW:天文线性`**。
2. 切换到顶栏 **`冲洗 → 2 去光害 → 物理去雾 Dehaze`**。
3. 调节去雾强度与透射率下限，GPU 加速实时视口快速刷新，42MP 全画幅在 Apple Silicon NEON/SIMD 加速下约 `0.3s–1.0s` 内完成。
4. 若需要进一步拉平大范围低照暗角或校正白平衡，先运行多尺度背景平场（`GC`），再进 **`编辑`** 标签用 `MAS` / `GHS` / `Curves` 决定最终明暗关系。

### CLI 批处理命令

> 注意：`convert --stf` 仅对 `--to png` / `jpeg` 应用显示拉伸；若希望导出在看图软件中直接明亮可见的 16-bit TIFF，请先用 `mas` 完成非线性拉伸后再 `convert --to tiff16`。

```sh
# 1. 查看相机 RAW 的尺寸与头信息
./astrolab info raw/DSC03315.ARW

# 2. 对相机 RAW 执行 32-bit 线性物理去雾
./astrolab run dehaze raw/DSC03315.ARW -o work/dehazed.fits

# 3. 导出线性 16-bit TIFF 科学中间母版（不套用 STF，保留线性强度）
./astrolab convert work/dehazed.fits --to tiff16 --icc display_p3 -o work/deliver_linear

# 4a. 若需已拉伸的 16-bit TIFF 成片，先执行 MAS 拉伸再转换
./astrolab run mas work/dehazed.fits -o work/dehazed_stretched.fits
./astrolab convert work/dehazed_stretched.fits --to tiff16 --icc display_p3 -o work/deliver_tiff

# 4b. 或直接导出带 Auto-STF 拉伸的 PNG 预览图
./astrolab convert work/dehazed.fits --to png --stf --icc srgb -o work/preview
```

---

## 为什么在线性空间去雾能减少边缘光晕？

在大气光学传输模型 $I(x) = J(x) t(x) + A (1 - t(x))$ 中，像素亮度与大气透过率 $t(x)$ 只在**未做 Gamma 压缩的线性光强空间**内成立严格线性关系。如果在 8-bit/Gamma 空间套用暗通道先验，强明暗交界处的非线性误差会被快速导向滤波放大成边缘光晕；而在 AstroLab 的 32-bit 浮点管线里，$t(x)$ 与大气光 $A$ 均按物理光强反演，可在高反差城市天际线、山脊或远景边缘显著降低光晕并还原暗部细节。
