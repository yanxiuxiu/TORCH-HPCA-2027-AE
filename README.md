# TORCH-HPCA-2027-AE

## 噪声分析（Noise Analysis）

[实验说明](noise_experiment/README.md) · [参考数据 / Reference data](noise_experiment/reference/)

在 Linux 或 WSL 中运行以下命令，可重算论文噪声数据，并生成六张单图和一张完整合图。

Run on Linux or WSL to recompute the noise data and render six standalone panels plus the full paper figure.

```bash
cd noise_experiment
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

图件 / Figures: `noise_experiment/outputs/figures/`.

只重画、不重跑 / Redraw from the included CSVs: `python plot_noise.py --data-dir reference`.
