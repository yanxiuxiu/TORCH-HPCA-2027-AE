# TORCH — HPCA 2027 Artifact Evaluation

This repository provides the self-contained artifact package for the **TORCH** paper (HPCA 2027). It includes archived reference datasets, publication-ready vector figures, lightweight redraw & verification scripts, and full from-scratch simulation scripts covering:

1. **Photonic Noise & SNR Analysis** (`noise_experiment/`)
2. **Flexible Tile Power Breakdown & Normalized Energy Efficiency** (`flex_tile_experiment/`)
3. **3D Photonic-Electronic Thermal Evaluation — Fig. 15, Fig. 16, Fig. 17** (`fig15_experiment/`, `fig16_experiment/`, `fig17_experiment/`, `thermal_tools/`)

---

## Paper–Artifact Mapping

| Experiment | Paper Artifact / Figure | Directory | Quick / Redraw Command | Full Replay Command | Est. Runtime |
| --- | --- | --- | --- | --- | --- |
| Noise & SNR Analysis | `exp_NoiseAnalysis.pdf` (panels a–g) | [`noise_experiment/`](noise_experiment/README.md) | `cd noise_experiment && python3 plot_noise.py --data-dir reference` | `make noise` | ~1–2 min |
| Flexible Tile Power Breakdown | `power_breakdown.pdf` & `flexible_tile.xlsx` | [`flex_tile_experiment/`](flex_tile_experiment/README.md) | `make flex-tile` | `make flex-tile` | < 5 s |
| MZM Temperature Fluctuations | **Fig. 15** (`exp_temp_fluctuations_Compressed_ae.pdf`) | [`fig15_experiment/`](fig15_experiment/README.md) | `python3 fig15_experiment/scripts/redraw.py` | `python3 fig15_experiment/scripts/simulate.py ...` | Redraw < 5 s; 1 case ~5–15 min |
| Cooling Sensitivity | **Fig. 16** (`exp_cooling_sensitivity_ae.pdf`) | [`fig16_experiment/`](fig16_experiment/README.md) | `python3 fig16_experiment/scripts/redraw.py` | `python3 fig16_experiment/scripts/simulate.py ...` | Redraw < 5 s; 1 point ~5–15 min |
| Operator Power & MZM Trace | **Fig. 17** (`exp_powertrace_ae.pdf`) | [`fig17_experiment/`](fig17_experiment/README.md) | `python3 fig17_experiment/scripts/redraw.py` | `python3 fig17_experiment/scripts/simulate.py` | Redraw < 5 s; full replay ~1–3 min |

All figures can be **redrawn and numerically verified from archived reference data** without compiling HotSpot or installing Intel oneMKL. Full physics-level thermal replay is also included using the shared HotSpot C solver under [`thermal_tools/simulation/solver/`](thermal_tools/simulation/README.md).

---

## Quick Start (Recommended: Docker)

A ready-to-use `Dockerfile` (Ubuntu 24.04 with Python 3, Ghostscript, GCC, SuperLU, BLAS, and Intel oneMKL) is provided and pre-builds the shared HotSpot binaries (`hotspot` and `export`):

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

See [`thermal_tools/simulation/README.md`](thermal_tools/simulation/README.md) for custom library paths and per-case CLI options.

---

## Key Conventions & Notes

- **Batch Label Mapping (Fig. 15 & Fig. 16)**: Paper figures label workloads as **`B=16`** and **`B=128`**, which correspond to relative timing-trace IDs **`batch=256`** and **`batch=512`** in the archived JSON/CSV datasets and `thermal_tools/simulation/timing/` filenames. CLI flags (`--batch 16` / `--batch 128`) accept the paper labels directly.
- **Shared HotSpot Solver**: Both Fig. 15–16 (`export` target) and Fig. 17 (`hotspot` target) compile from a single shared HotSpot source tree in `thermal_tools/simulation/solver/`.
- **Fonts**: Plotting scripts prefer `Calibri` when installed and automatically fall back to Matplotlib's `DejaVu Sans` (or system sans-serif fonts) without affecting numerical results. No commercial fonts are bundled.

---

## Module Documentation

- [`noise_experiment/README.md`](noise_experiment/README.md) · [Figures Gallery](noise_experiment/figures/README.md) · [Combined PDF](noise_experiment/figures/exp_NoiseAnalysis.pdf)
- [`flex_tile_experiment/README.md`](flex_tile_experiment/README.md) · [Reference Workbook](flex_tile_experiment/reference/flexible_tile.xlsx) · [Vector PDF](flex_tile_experiment/reference/power_breakdown.pdf)
- [`fig15_experiment/README.md`](fig15_experiment/README.md) · [Fig. 15 PDF](fig15_experiment/figures/exp_temp_fluctuations_Compressed_ae.pdf)
- [`fig16_experiment/README.md`](fig16_experiment/README.md) · [Fig. 16 PDF](fig16_experiment/figures/exp_cooling_sensitivity_ae.pdf)
- [`fig17_experiment/README.md`](fig17_experiment/README.md) · [Fig. 17 PDF](fig17_experiment/figures/exp_powertrace_ae.pdf)
- [`thermal_tools/README.md`](thermal_tools/README.md) · [`thermal_tools/simulation/README.md`](thermal_tools/simulation/README.md)

[![Reproduced noise-analysis figure](noise_experiment/figures/exp_NoiseAnalysis.png)](noise_experiment/figures/exp_NoiseAnalysis.png)

---

## License

This artifact is released under the [MIT License](LICENSE). The bundled HotSpot C solver under `thermal_tools/simulation/solver/` is redistributed under its original license ([`thermal_tools/simulation/solver/LICENSE`](thermal_tools/simulation/solver/LICENSE)).
