# Fig. 16 — Cooling Sensitivity

[Paper PDF](figures/exp_cooling_sensitivity_ae.pdf) · [Preview](figures/exp_cooling_sensitivity_ae.png) · [Redraw Environment](../thermal_tools/README.md) · [Shared Solver](../thermal_tools/simulation/README.md)

## Overview

Each `(Tile, Model, Batch, Layout)` operating point uses its own baseline convective thermal resistance `R0` (calibrated so `1R` achieves ~120 °C peak die temperature, matching Fig. 15(b)). When scaling convective resistance across cooling levels, power traces and all other package parameters remain fixed while the steady-state initial temperature is recomputed at the new resistance. Peak die temperatures at weaker cooling levels (`> 1R`) are allowed to exceed 120 °C. Each subplot uses an independent logarithmic y-axis.

- **Plotted cooling levels (7)**: `0.25R`, `0.5R`, `0.75R`, `1R`, `1.25R`, `1.5R`, `2R`.
- **Extended archived levels (3)**: `0.125R`, `4R`, `8R` are also stored in [`reference/points.json`](reference/points.json) (32 operating points × 10 levels = 320 points total) but excluded from the paper figure.
- **Equal-weighted mean endpoint increase (`2R` vs. `0.25R` across 8 operating points)**:
  - Homogeneous (`hom`): **+0.2678 K**
  - Hetero `2×2`: **+0.3018 K**
- [`reference/independent_axes.csv`](reference/independent_axes.csv): Y-axis limits and tick marks per subplot (`batch` uses the same relative timing-trace IDs `256` / `512` as Fig. 15).

## Redraw & Replay

From the **repository root**:

```bash
# Redraw from archived reference data (no HotSpot/oneMKL required)
python3 fig16_experiment/scripts/redraw.py

# Replay a single operating point using the shared HotSpot + PARDISO solver
python3 fig16_experiment/scripts/simulate.py --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
```

`--factor` accepts any of the 10 archived resistance multipliers (`0.125` through `8`), and `--batch` accepts paper labels `16` or `128`. The script recomputes peak temperature and MZM fluctuation at the archived resistance and verifies them against `reference/points.json`.
