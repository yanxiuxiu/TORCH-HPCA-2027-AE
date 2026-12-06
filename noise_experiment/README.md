# Noise Analysis — Artifact Evaluation

This standalone directory reproduces the paper's noise-analysis figure (`exp_NoiseAnalysis.pdf`):
- **(a)** Photonic device noise-modeling schematic.
- **(b)–(f)** Five device-parameter sensitivity sweeps.
- **(g)** Signal-to-noise ratio (SNR) under the nominal transimpedance amplifier (TIA) configuration.

Browse the pre-generated figures directly in [`figures/README.md`](figures/README.md) without running any code.

## Reproducing from Scratch

Run on Linux or WSL with Python 3.10+:

```bash
cd noise_experiment
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 reproduce.py
```

`reproduce.py` runs both Monte Carlo experiments with fixed random seeds, verifies every row of the generated CSVs against `reference/` (exact match on coordinates/parameters/order; `rtol=1e-9, atol=1e-12` on `relative_error` and SNR columns), and then renders all figures:

- `outputs/data/`: `sensitivity_final_results.csv` (725 rows) and `snr_results_nominal_tia.csv` (48 rows).
- `outputs/figures/`: Six standalone panels (`b_modulator_magnitude_error` through `g_overall_noise_model`) in both PDF and 300-dpi PNG.
- `outputs/figures/exp_NoiseAnalysis.pdf` and `.png`: Combined figure with vector schematic and vector curves.

### Redraw Only (Using Archived CSVs)

```bash
python3 plot_noise.py --data-dir reference --output-dir outputs/reference_figures
```

## Experimental Setup & Data Provenance

- **(a)** `assets/noise_modeling.pdf` contains the cropped vector device schematic; `plot_noise.py` places the `(a)` label in the combined figure (custom schematics can be passed via `--schematic`).
- **(b)–(f)** Uses 8 wavelengths, 128 time steps, 1024-element dot products, 1000 Monte Carlo trials, and fixed seed `20260613` (`20260614` for the independent WDM coupler stream). Panel (b) reports RMS relative error with mirrored non-negative noise standard deviation on the x-axis; panels (c)–(f) report mean absolute relative error under fixed perturbations. The red dashed reference line marks $1/128$.
- **(g)** Uses a nominal TIA input-referred current noise density of $8\text{ pA}/\sqrt{\text{Hz}}$ and $10\ \mu\text{W}$ unit optical power, sweeping DAC resolution from 1 to 8 bits and temporal accumulation length $T \in \{16, 32, 64, 128, 256, 512\}$. The plot shows total SNR; the CSV also logs input and readout SNR.

Plotting prefers `Calibri` if installed and falls back to Matplotlib's `DejaVu Sans`. Font substitution does not affect numerical data.
