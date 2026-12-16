# 教程 3：行星与月面 `.SER` / `.AVI` 幸运成像教程

[返回教程中心](README.md) · [文档总览](../Documentation.md) · [CLI 示例](../examples/README.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki)

针对大气视宁度抖动导致的行星、木星条纹、土星环或月面环形山视频流，AstroLab 原生支持 `.ser`、`.avi`、`.mp4` 及图像文件夹序列的 **自动选帧 + AP 多点局部对齐叠加 + 线性小波锐化**。

---

## 第一步：通过 CLI 一键执行幸运成像

```sh
# 保留清晰度前 30% 的帧，使用 40px 对齐点（AP）网格并自动小波锐化
./astrolab lucky data/jupiter_capture.ser \
  --keep 0.30 \
  --ap-size 40 \
  -o work/jupiter_lucky.fits
```

如果是连续静帧文件夹或单帧列表，也可直接传入多个帧文件。执行结束后，后端 `info` 与终端会报告以下字段：
- `kept_frames` / `total_frames`：通过锐度质量排序保留并参与叠加的帧数 / 总读取帧数
- `ap_count`：实际生成的 AP 多点局部对齐网格数量

---

## 第二步：Web 工作台精细调优（视窗级小波与色彩微调）

1. 在工作台将输出的 `work/jupiter_lucky.fits` 拖入主视口（或直接在行星工具面板导入 `.ser` 运行）。
2. 进入 **`编辑`** 标签调整多尺度小波细节或 `Curves` 对比度，如色散明显可配合像素探针查看 RGB 边缘对齐度。
3. 完成后点击右上角 **`导出`** 保存 `16-bit TIFF` 或 `PNG`（sRGB / Display P3）：

```sh
./astrolab convert work/jupiter_lucky.fits --to png --stf -o work/planet_export
```

---

## 参数经验速查

| 视宁度与目标 | `--keep` 保留比例 | `--ap-size` AP 网格尺寸 | 建议说明 |
| :--- | :--- | :--- | :--- |
| 视宁度极佳（稳像时间多） | `0.40–0.60` | `32–48` | 保留更多帧以换取极低背景噪点，承接更强小波锐化 |
| 普通大气抖动（木星/土星常用） | `0.20–0.35` | `36–48` | 平衡信噪比与瞬间清晰切片 |
| 月面大视野拼接 | `0.15–0.30` | `48–64` | 适当增大 AP 窗口防止暗区环形山误匹配 |
