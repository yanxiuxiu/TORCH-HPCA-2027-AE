# TORCH — HPCA 2027 Artifact Evaluation

This repository provides the self-contained artifact package for the **TORCH** paper (HPCA 2027). It includes archived reference datasets, publication-ready vector figures, lightweight redraw & verification scripts, and full from-scratch simulation scripts covering:

1. **Photonic Noise & SNR Analysis** (`noise_experiment/`)
2. **Flexible Tile Power Breakdown & Normalized Energy Efficiency** (`flex_tile_experiment/`)
3. **3D Photonic-Electronic Thermal Evaluation — Fig. 15, Fig. 16, Fig. 17** (`fig15_experiment/`, `fig16_experiment/`, `fig17_experiment/`, `thermal_tools/`)

---

## Paper–Artifact Mapping

| Experiment | Paper Artifact / Figure | Directory | Quick / Redraw Command | Full Replay Command | Est. Runtime |
| --- | --- | --- | --- | --- | --- |
| Noise & SNR Analysis | `exp_NoiseAnalysis.pdf` (panels a–g) | `noise_experiment/` | `cd noise_experiment && python3 plot_noise.py --data-dir reference` | `make noise` | ~1–2 min |
| Flexible Tile Power Breakdown | `power_breakdown.pdf` & `flexible_tile.xlsx` | `flex_tile_experiment/` | `make flex-tile` | `make flex-tile` | < 5 s |
| MZM Temperature Fluctuations | **Fig. 15** (`exp_temp_fluctuations_Compressed_ae.pdf`) | `fig15_experiment/` | `python3 fig15_experiment/scripts/redraw.py` | `python3 fig15_experiment/scripts/simulate.py ...` | Redraw < 5 s; 1 case ~5–15 min |
| Cooling Sensitivity | **Fig. 16** (`exp_cooling_sensitivity_ae.pdf`) | `fig16_experiment/` | `python3 fig16_experiment/scripts/redraw.py` | `python3 fig16_experiment/scripts/simulate.py ...` | Redraw < 5 s; 1 point ~5–15 min |
| Operator Power & MZM Trace | **Fig. 17** (`exp_powertrace_ae.pdf`) | `fig17_experiment/` | `python3 fig17_experiment/scripts/redraw.py` | `python3 fig17_experiment/scripts/simulate.py` | Redraw < 5 s; full replay ~1–3 min |

All figures can be **redrawn and numerically verified from archived reference data** without compiling HotSpot or installing Intel oneMKL. Full physics-level thermal replay is also included using the shared HotSpot C solver under `thermal_tools/simulation/solver/`.

---

## Quick Start (Recommended: Docker)

A ready-to-use [`Dockerfile`](Dockerfile) (Ubuntu 24.04 with Python 3, Ghostscript, GCC, SuperLU, BLAS, and Intel oneMKL) is provided and pre-builds the shared HotSpot binaries (`hotspot` and `export`):

```bash
docker build -t torch-hpca27-ae .
docker run --rm torch-hpca27-ae make quick
```

To also run the sample physics-level thermal simulations (Fig. 17 full trace + representative Fig. 15/16 cases):

```bash
docker run --rm torch-hpca27-ae make thermal-sample
```

---

## Native Setup (Linux / WSL)

### 1. Kick-the-Tires & Lightweight Verification (`make quick`)

Requires **Python 3.10+** and **Ghostscript** (`sudo apt-get install ghostscript` on Ubuntu/Debian; Ghostscript is used by the thermal figure redraw pipeline):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make quick
```

`make quick` executes:
1. Full Monte Carlo recomputation, row-by-row tolerance verification (`rtol=1e-9, atol=1e-12`), and plotting for `noise_experiment/`.
2. Full power/efficiency recomputation, cell-by-cell reference workbook verification (`--verify`), and PDF plotting for `flex_tile_experiment/`.
3. Redrawing of Fig. 15, Fig. 16, and Fig. 17 from archived thermal reference data.
4. Automated cross-checks (`thermal_tools/verify.py`) verifying Fig. 15 heatmap extrema, Fig. 15(b)/Fig. 16 baseline consistency (32 operating points), Fig. 17 trace statistics (13,708 samples), and PDF text annotations.

### 2. Full Thermal Replay (Optional, Heavy Compute)

Requires GCC, Make, SuperLU, BLAS (`sudo apt-get install build-essential libsuperlu-dev libblas-dev`), and Intel oneMKL (`pip install mkl` or system `libmkl_rt.so`, overridable via `MKL_RT`):

```bash
make solver
make thermal-sample
```

Custom SuperLU/BLAS library paths can be passed to `make`:

```bash
make -C thermal_tools/simulation/solver SUPERLU=1 export \
  SLU_HEADER=/opt/solver/include \
  LIBS='-lm -L/opt/solver/lib -Wl,-rpath,/opt/solver/lib -lsuperlu -lblas'
```

---

## Experiment Details

### 1. Photonic Noise & SNR Analysis (`noise_experiment/`)

- **Reproduces**: [`exp_NoiseAnalysis.pdf`](noise_experiment/figures/exp_NoiseAnalysis.pdf) (combined panels a–g) and six standalone panels in `noise_experiment/figures/`.
- **Setup**:
  - **(a)** Vector device schematic (`noise_experiment/assets/noise_modeling.pdf`).
  - **(b)–(f)** 5 device-parameter sensitivity sweeps (8 wavelengths, 128 time steps, 1024-element dot products, 1000 trials, fixed seeds `20260613` / `20260614`; red reference line at $1/128$).
  - **(g)** Nominal TIA ($8\text{ pA}/\sqrt{\text{Hz}}$, $10\ \mu\text{W}$ unit optical power), DAC 1–8 bits, temporal accumulation $T \in \{16, 32, 64, 128, 256, 512\}$.
- **Reference data**: `noise_experiment/reference/sensitivity_final_results.csv` (725 rows), `noise_experiment/reference/snr_results_nominal_tia.csv` (48 rows).
- **Commands**:
  ```bash
  cd noise_experiment
  python3 reproduce.py                                              # Recompute + verify + plot
  python3 plot_noise.py --data-dir reference --output-dir outputs/reference_figures  # Redraw only
  ```

### 2. Flexible Tile Power Breakdown (`flex_tile_experiment/`)

- **Reproduces**: [`power_breakdown.pdf`](flex_tile_experiment/reference/power_breakdown.pdf) and [`flexible_tile.xlsx`](flex_tile_experiment/reference/flexible_tile.xlsx) (values-only `A1:Q25` workbook, 207 non-empty cells / 162 numeric values).
- **Model**: Compares **TORCH Tile** vs. **Chips Array** across 8 matrix shapes (`full` and `partial` scaling modes) plus a 16× NVIDIA H100 INT8/FP8 baseline configured in `flex_tile_experiment/config.json`.
  - For example, on `[128, 1024, 512]` (`chip_size=128`), linear scale is `2.5` and area scale is `4`, yielding **576.2048 W** (TORCH Tile) vs. **851.1488 W** (Chips Array).
- **Commands**:
  ```bash
  cd flex_tile_experiment
  python3 simulate.py --verify
  python3 simulate.py --config my_config.json --out-dir results-variant
  ```

### 3. Thermal Evaluation (`fig15_experiment/`, `fig16_experiment/`, `fig17_experiment/`, `thermal_tools/`)

Run all thermal commands from the **repository root**.

- **Batch Label Mapping (Fig. 15 & Fig. 16)**: Paper labels **`B=16`** and **`B=128`** correspond to relative timing-trace IDs **`batch=256`** and **`batch=512`** in the archived JSON/CSV datasets and `thermal_tools/simulation/timing/` filenames. CLI flags (`--batch 16` / `--batch 128`) accept paper labels directly.
- **Fig. 15 — MZM Temperature Fluctuations** ([`exp_temp_fluctuations_Compressed_ae.pdf`](fig15_experiment/figures/exp_temp_fluctuations_Compressed_ae.pdf)):
  - 0.25 mm spreader, 256×256 thermal grid, Tile sizes `256` / `512`, models `GPT76B` / `OPT175B`, layouts `hom`, `2x2`, `2x3`, `3x3` (64 bars in `fig15_experiment/reference/bars.json`).
  - Spatial heatmaps (`map_hom.npz`, `map_2x2.npz`) for OPT-175B, `B=16`, `512×512` Tile: max MZM swing **3.0870 K** (`hom`, row 118, col 137) vs. **0.3703 K** (`2x2`, row 96, col 74).
  - Example replay:
    ```bash
    python3 fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout hom --map
    python3 fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout 2x2 --map
    python3 fig15_experiment/scripts/simulate.py --panel a --tile 256 --model GPT76B --batch 128 --layout 3x3
    ```
- **Fig. 16 — Cooling Sensitivity** ([`exp_cooling_sensitivity_ae.pdf`](fig16_experiment/figures/exp_cooling_sensitivity_ae.pdf)):
  - 32 operating points × 10 resistance multipliers (`0.125R`–`8R`, 7 levels `0.25R`–`2R` plotted) anchored to the Fig. 15(b) `1R` (~120 °C) baselines (`fig16_experiment/reference/points.json`).
  - Equal-weighted mean endpoint increase (`2R` vs. `0.25R`): **+0.2678 K** (`hom`), **+0.3018 K** (`2x2`).
  - Example replay:
    ```bash
    python3 fig16_experiment/scripts/simulate.py --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
    ```
- **Fig. 17 — Per-Operator Power & MZM Temperature Trace** ([`exp_powertrace_ae.pdf`](fig17_experiment/figures/exp_powertrace_ae.pdf)):
  - 111 operator intervals (`analog_mean = 187.816830386 W/chip`) and 13,708 MZM probe samples across layers 7–10 (`ptp = 0.868790470 K`, midpoint `349.071113563 K`).
  - Uses the shared HotSpot binary (`thermal_tools/simulation/solver/hotspot`, 32×32 grid, 0.70 mm heatsink, 0.50 mm spreader, `R = 0.0005737 K/W`; does not require oneMKL):
    ```bash
    make -C thermal_tools/simulation/solver -j4 SUPERLU=1 hotspot
    python3 fig17_experiment/scripts/simulate.py
    ```
- **Redraw & Cross-Check**:
  ```bash
  make thermal-redraw
  python3 thermal_tools/verify.py
  ```
  Pass `--font-dir /path/to/fonts` if `Calibri` (`calibri.ttf`, `calibrib.ttf`) is installed; otherwise Matplotlib falls back automatically without affecting numerical results.

---

[![Reproduced noise-analysis figure](noise_experiment/figures/exp_NoiseAnalysis.png)](noise_experiment/figures/exp_NoiseAnalysis.png)

## License

This artifact is released under the [MIT License](LICENSE). The bundled HotSpot C solver under `thermal_tools/simulation/solver/` is redistributed under its original license ([`thermal_tools/simulation/solver/LICENSE`](thermal_tools/simulation/solver/LICENSE)).
