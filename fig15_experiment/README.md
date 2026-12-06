# Fig. 15 — MZM Temperature Fluctuations

[Paper PDF](figures/exp_temp_fluctuations_Compressed_ae.pdf) · [Preview](figures/exp_temp_fluctuations_Compressed_ae.png) · [Redraw Environment](../thermal_tools/README.md) · [Shared Solver](../thermal_tools/simulation/README.md)

## Overview

All Fig. 15 cases use a **0.25 mm heat spreader** and a **256×256 thermal grid**. Labels `256×256` / `512×512` on the figure denote **Tile size** (not thermal grid resolution). Paper batch labels **`B=16` / `B=128`** map to relative timing-trace IDs **`batch=256` / `512`** in the JSON/CSV datasets.

- **(a) Fixed per-C-core compute**: Homogeneous (`hom`) and Hetero `2×2` reuse panel (b); `2×3` and `3×3` assign 9 W per M-core and switch each C-core between 7 W and 30 W with electrical GEMM activity (no separate communication power term).
- **(b) Fixed total compute**: 32 bars matching the `1R` baselines of Fig. 16. Uses native Code / Method 2 timing traces while holding optical and analog layers at their time-averaged power. Convective thermal resistance $R$ is calibrated per operating point so the 10-layer transient peak die temperature reaches ~120 °C starting from the matched steady-state temperature.
- **(c)–(d) Spatial peak-to-peak heatmaps**: Correspond to panel (b) for **OPT-175B, B=16, 512×512 Tile**. Peak-to-peak fluctuation over the final layer is computed at every MZM grid cell and maximized over the central 2×2 chiplets:
  - Homogeneous (`hom`): **3.0870 K** (displayed as **3.09 K**), max at 0-based `(row=118, col=137)`.
  - Hetero `2×2`: **0.3703 K** (displayed as **0.37 K**), max at 0-based `(row=96, col=74)`.

## Reference Data

- [`reference/bars.json`](reference/bars.json): 64 bars with calibrated convective resistance (K/W), peak temperature (°C), final-layer duration (ms), peak-to-peak MZM fluctuation (K), and hotspot coordinates.
- [`reference/map_hom.npz`](reference/map_hom.npz) and [`reference/map_2x2.npz`](reference/map_2x2.npz): Each contains `grid` (256×256 optical-layer peak-to-peak map in K), `roi` (1D indices of candidate MZM cells), and `idx` (maximum-fluctuation cell index).
- [`reference/geometry.json`](reference/geometry.json): Geometry overlay metadata for heatmaps.

## Redraw & Replay

From the **repository root**:

```bash
# Redraw from archived reference data (no HotSpot/oneMKL required)
python3 fig15_experiment/scripts/redraw.py

# Replay individual cases using the shared HotSpot + PARDISO solver
python3 fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout hom --map
python3 fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout 2x2 --map
python3 fig15_experiment/scripts/simulate.py --panel a --tile 256 --model GPT76B --batch 128 --layout 3x3
```

`simulate.py` supports both Tile sizes (`256`, `512`), both models (`GPT76B`, `OPT175B`), paper batch labels (`16`, `128`), and all four layouts (`hom`, `2x2`, `2x3`, `3x3`). It rebuilds the thermal RC network, recomputes steady-state initial temperature, transient peak temperature, and final-layer MZM peak-to-peak fluctuation using the archived calibrated resistance `R` (passing `--map` also recomputes the full 256×256 heatmap).
