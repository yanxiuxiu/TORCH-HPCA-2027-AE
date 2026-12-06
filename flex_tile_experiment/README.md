# Flexible Tile Power Breakdown & Energy Efficiency Simulator

This directory reproduces the optical power breakdown and normalized energy efficiency comparison between **TORCH Tile** and **Chips Array** across 8 matrix-multiplication workloads, together with an NVIDIA H100 power baseline.

## Running & Verifying

With Python 3.10+:

```bash
cd flex_tile_experiment
python3 -m pip install -r requirements.txt
python3 simulate.py --verify
```

Outputs are written to `results/` (without overwriting `reference/`):
- `results/flexible_tile.xlsx`: Values-only workbook (`A1:Q25`, no formulas or embedded charts) covering 8 matrix shapes (16 architecture columns) and H100 INT8/FP8 baselines.
- `results/power_breakdown.pdf`: Vector figure showing the 4-component optical power breakdown (DAC, ADC, MZM, PD&TIA) and normalized energy efficiency curve.
- `--verify` compares all 207 non-empty cells (162 numeric values) against `reference/flexible_tile.xlsx` within `rtol=1e-9, atol=1e-12`.

To run with custom parameters while keeping default outputs intact:

```bash
python3 simulate.py --config my_config.json --out-dir results-variant
```

## Reference Outputs

Pre-generated reference files for the default `config.json` are included in [`reference/flexible_tile.xlsx`](reference/flexible_tile.xlsx) and [`reference/power_breakdown.pdf`](reference/power_breakdown.pdf).

## Analytical Power Model

- **Per-chip optical power** is computed from device counts multiplied by per-device power (configured in mW, reported in W) for DAC, ADC, MZM, and PD&TIA.
- **Scaling modes**:
  - `full`: Uses full tile/array scale (`linear = tile_size / chip_size`, `area = linear^2` for TORCH Tile; `chip_count` across all 4 components for Chips Array).
  - `partial`: Scales by workload dimensions $M$ and $N$: TORCH Tile scales DAC and MZM linearly by $(M + N)/(2 \cdot \text{chip\_size})$ and ADC and PD&TIA by area $(M \cdot N)/\text{chip\_size}^2$; Chips Array scales all 4 components by area $(M \cdot N)/\text{chip\_size}^2$. For example, for `[128, 1024, 512]` with `chip_size = 128`, linear scale is `2.5` and area scale is `4`, yielding **576.2048 W** (TORCH Tile) vs. **851.1488 W** (Chips Array).
- **Package GEMM power** adds per-chip non-optical overhead (SRAM + NoC/UCIe/Vector power) multiplied by `chip_count` to total optical power. The breakdown plot shows the 4 optical components only.
- **Normalized energy efficiency** is defined as the maximum optical power across the first 7 workloads (14 columns) divided by the column's optical power; the 8th workload uses the same normalization reference.
- **H100 baseline** uses an independent `h100_count` parameter (default `16`) and per-GPU INT8/FP8 power in `config.json`.
