# Fig.17 — 逐算子功耗与 MZM 温度轨迹

[论文 PDF](figures/exp_powertrace_ae.pdf) · [预览](figures/exp_powertrace_ae.png) · [复绘环境](../thermal_tools/README.md)

- (a)(b) 使用[完整逐算子功耗轨迹](reference/operator_power_v2.csv)的 111 个时段。模拟层按段时长加权，图中仅绘为 **187.816830386 W/chip** 的水平线；这条显示均值的线没有替换仿真输入。
- (c) 使用[固定输入复算的完整温度轨迹](reference/mzm_temperature.csv)，包含第 7–10 层同一 MZM 探针的 **13,708** 个样本，未平移、未缩放。峰峰值 **0.868790470 K**，校准中点 **349.071113563 K**；纵轴刻度显示 349.1 K。最终版没有面板 (d)。参见[关键数值](reference/metrics.json)。

正式 PDF 可直接引用；从仓库根目录运行 `python fig17_experiment/scripts/redraw.py` 可用随附轨迹复绘。重新求解 (c) 使用 [HotSpot 源码和许可](solver/)、[最终配置](simulation/)和[固定求解输入](simulation/inputs/)，不使用 (a)(b) 绘图 CSV：

```bash
make -C fig17_experiment/solver -j4 SUPERLU=1 hotspot
python fig17_experiment/scripts/simulate.py
```

固定输入包含 `wafer_stack.lcf` 及其 `.flp`、`initial_mean.ptrace`、`spatial_basis.ptrace`、`workload.ptrace.gz`。需要 GCC、Make、SuperLU 与 BLAS 开发库，以及 Python 和 NumPy。Ubuntu 对应 `build-essential libsuperlu-dev libblas-dev`。SuperLU 若不在默认系统路径，参照[自定义库路径示例](../thermal_tools/simulation/README.md)。求解器使用 32×32 网格和归档的初始平均功耗、空间功率基与十层固定时序，散热器厚 0.70 mm、扩散板厚 0.50 mm，对流热阻 0.0005737 K/W。输出在 `outputs/simulation/`，并逐样本比较归档温度。
