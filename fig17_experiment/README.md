# Fig.17 — 逐算子功耗与 MZM 温度轨迹

[论文 PDF](figures/exp_powertrace_ae.pdf) · [预览](figures/exp_powertrace_ae.png) · [复绘环境](../thermal_tools/README.md)

- (a)(b) 使用逐算子功耗。模拟层按段时长加权，图中仅绘为 **187.816830386 W/chip** 的水平线；这条显示均值的线没有替换仿真输入。
- (c) 使用固定输入复算的第 7–10 层同一 MZM 探针的 **13,708** 个样本，未平移、未缩放。峰峰值 **0.868790470 K**，校准中点 **349.071113563 K**；纵轴刻度显示 349.1 K。最终版没有面板 (d)。参见[关键数值](reference/metrics.json)。

正式 PDF 可直接使用。若需由数据重绘，从作者处取得 `operator_power_v2.csv`、`mzm_temperature.csv`，放进同一目录后运行 `python fig17_experiment/scripts/redraw.py --data-dir /path/to/plot-traces`。上述完整轨迹不随公开仓库分发。重新求解 (c) 使用 [HotSpot 源码和许可](solver/)、[最终配置](simulation/)和作者留存的固定求解输入，不使用 (a)(b) 绘图 CSV。请从作者取得该工况的 `inputs/`，再指向其目录：

```bash
make -C fig17_experiment/solver -j4 SUPERLU=1 hotspot
python fig17_experiment/scripts/simulate.py --inputs /path/to/archived/inputs
```

固定输入需包含 `wafer_stack.lcf` 及其 `.flp`、`initial_mean.ptrace`、`spatial_basis.ptrace`、`workload.ptrace.gz`。公开目录附最终热边界配置及模拟入口；上述求解输入需另行取得。需要 GCC、Make、SuperLU 与 BLAS 开发库，以及 Python 和 NumPy。Ubuntu 对应 `build-essential libsuperlu-dev libblas-dev`。SuperLU 若不在默认系统路径，参照[自定义库路径示例](../thermal_tools/simulation/README.md)。求解器使用 32×32 网格和归档的初始平均功耗、空间功率基与十层固定时序，散热器厚 0.70 mm、扩散板厚 0.50 mm，对流热阻 0.0005737 K/W。输出在 `outputs/simulation/`，并逐样本比较归档温度。
