# TORCH-HPCA-2027-AE

## 噪声分析（Noise Analysis）

[实验说明](noise_experiment/README.md) · [参考数据 / Reference data](noise_experiment/reference/)

[全部图件 / All figures](noise_experiment/figures/README.md) · [合图 PDF / Full figure PDF](noise_experiment/figures/exp_NoiseAnalysis.pdf)

[![复现总图 / Reproduced noise-analysis figure](noise_experiment/figures/exp_NoiseAnalysis.png)](noise_experiment/figures/exp_NoiseAnalysis.png)

在 Linux 或 WSL 中运行以下命令，可重算论文噪声数据，并生成六张单图和一张完整合图。

Run on Linux or WSL to recompute the noise data and render six standalone panels plus the full paper figure.

```bash
cd noise_experiment
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

本地生成图件 / Local output: `noise_experiment/outputs/figures/`.

只重画、不重跑 / Redraw from the included CSVs: `python plot_noise.py --data-dir reference`.

## Flexible Tile 算力与功耗对比（Power Breakdown）

[实验说明](flex_tile_experiment/README.md) · [纯值工作表 / Values-only workbook](flex_tile_experiment/reference/flexible_tile.xlsx) · [矢量图 / Vector figure](flex_tile_experiment/reference/power_breakdown.pdf)

在 Python 3.10 或更新版本的环境中运行以下命令。实验根据 `config.json` 重算 8 组矩阵尺寸的光学功耗和归一化能效，并分别输出 XLSX 和 PDF。

Run with Python 3.10 or later to reproduce the optical power breakdown and normalized energy efficiency for eight matrix shapes. The XLSX has no formulas or embedded figures; the figure is exported as a separate PDF.

```bash
cd flex_tile_experiment
python -m pip install -r requirements.txt
python simulate.py
```

输出 / Outputs: `flex_tile_experiment/results/`.
