# AstroLab 实战教程中心

[官网主页](https://openastrolab.github.io/astrolab/) · [文档总览](../Documentation.md) · [CLI 示例](../examples/README.md) · [60 项注册处理操作](../examples/Registered-Processes.md) · [源码函数索引](../reference/README.md) · [GitHub Wiki](https://github.com/OpenAstroLab/astrolab/wiki)

本目录提供 4 篇从原始采集数据到成片的端到端实战教程，每篇均包含 **Web 暗房工作台操作步骤** 与 **可复现 CLI 命令**（均在 CI 中解析并执行验证）。

## 按拍摄题材选择教程

| 题材 | 输入格式 | 核心链路 | 教程入口 |
| :--- | :--- | :--- | :--- |
| **深空天体（星云 / 星系 / 窄带）** | FITS / XISF / RAW 校准组 | WBPP 3.0 校准叠加 → `AutoCrop` → `GC/MGC` → `SPFC` → `OpenAstroAI (v3.0/v2.1)` 反卷积/降噪/去星 → `MAS/GHS` → 星点回融 | [深空 WBPP + OpenAstroAI 实战教程](deep-sky-wbpp-openastroai.md) |
| **广角银河与星野地景** | 相机 RAW / FITS 单张或序列 | `Nightscape Pack` 四件套与三脚架 `dual-stack` / `composite` 天地分离双栈（自动切换多云参考帧并剔除坏帧） | [广角银河与星野地景双栈教程](nightscape-milkyway.md) |
| **行星与月面高帧率** | `.ser` / `.avi` / `.mp4` / 图像序列 | 清晰度自动筛选 → AP 多点对齐叠加 → 线性小波锐化 → 色彩导出 | [行星与月面幸运成像教程](planetary-lucky-imaging.md) |
| **相机 RAW 线性暗房与重度去雾** | `.ARW / .CR3 / .NEF / .RAF / .DNG / .ORF` | 3 种 32-bit 解码策略 → EXIF 解析 → `LinearDehaze` 物理去雾 → `mas` + TIFF/PNG ICC 导出 | [相机 RAW 暗房与 LinearDehaze 去雾教程](raw-linear-dehaze.md) |

## 运行前准备

- **macOS 桌面安装包**：前往 [GitHub Releases](https://github.com/OpenAstroLab/astrolab/releases) 下载 `AstroLab-11.6.0-AppleSilicon.dmg` 并拖入 `应用程序`。
- **源码 CLI（macOS / Linux）**：

```sh
git clone https://github.com/OpenAstroLab/astrolab.git
cd astrolab
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p work
```

- **Windows（PowerShell 源码模式，当前 CI 仅在 macOS Apple Silicon 实测）**：

```powershell
git clone https://github.com/OpenAstroLab/astrolab.git
cd astrolab
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
mkdir work
# Windows 请使用 Python 模块入口替代 bash 脚本 ./astrolab 与 ./run.sh
.\.venv\Scripts\python.exe -m backend.cli serve
```
