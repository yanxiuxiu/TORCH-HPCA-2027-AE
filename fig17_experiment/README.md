# Fig. 17 — Per-Operator Power & MZM Temperature Trace

[Paper PDF](figures/exp_powertrace_ae.pdf) · [Preview](figures/exp_powertrace_ae.png) · [Redraw Environment](../thermal_tools/README.md) · [Shared Solver](../thermal_tools/simulation/README.md)

## Overview

- **(a)–(b) Per-operator power trace**: Plotted from [`reference/operator_power_v2.csv`](reference/operator_power_v2.csv) (111 operator intervals). The analog layer is displayed as a horizontal duration-weighted average line at **187.816830386 W/chip** (visual summary only; simulation inputs are unmodified).
- **(c) MZM temperature trace**: Plotted from [`reference/mzm_temperature.csv`](reference/mzm_temperature.csv) without shift or scaling, containing **13,708** samples from layers 7–10 at the same MZM probe:
  - Peak-to-peak span: **0.868790470 K**
  - Calibrated midpoint: **349.071113563 K** (labeled `349.1 K` on the y-axis)
  - Summary metrics are archived in [`reference/metrics.json`](reference/metrics.json).

## Redraw & Replay

From the **repository root**:

```bash
# Redraw from archived reference traces (no HotSpot required)
python3 fig17_experiment/scripts/redraw.py

# Build the shared HotSpot solver and replay Fig. 17(c) from fixed inputs
make -C thermal_tools/simulation/solver -j4 SUPERLU=1 hotspot
python3 fig17_experiment/scripts/simulate.py
```

`simulate.py` uses the shared HotSpot binary (`thermal_tools/simulation/solver/hotspot`), the archived configuration in [`simulation/`](simulation/), and fixed inputs in [`simulation/inputs/`](simulation/inputs/) (`wafer_stack.lcf`, `.flp` floorplans, `initial_mean.ptrace`, `spatial_basis.ptrace`, `workload.ptrace.gz`).

- **Solver parameters**: 32×32 thermal grid, 0.70 mm heatsink, 0.50 mm spreader, convective resistance `0.0005737 K/W`.
- **Dependencies**: GCC, Make, SuperLU, BLAS (`build-essential libsuperlu-dev libblas-dev` on Ubuntu/Debian), Python 3.10+, and NumPy (oneMKL is **not** required for Fig. 17).
- **Output & verification**: Writes `outputs/simulation/mzm_temperature.csv` and verifies every sample against `reference/mzm_temperature.csv` (`atol=2e-5 K`).
