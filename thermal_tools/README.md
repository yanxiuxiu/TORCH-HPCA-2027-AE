# Thermal Figure Redrawing & Verification

Run all commands from the **repository root**. Redrawing reads only archived reference datasets and does **not** require compiling HotSpot or installing Intel oneMKL.

```bash
python3 -m pip install -r thermal_tools/requirements.txt
python3 fig15_experiment/scripts/redraw.py
python3 fig16_experiment/scripts/redraw.py
python3 fig17_experiment/scripts/redraw.py
python3 thermal_tools/verify.py
```

## Requirements

- Python 3.10+ (`matplotlib`, `numpy`, `pypdf`)
- Ghostscript (`ghostscript` package on Ubuntu/Debian)

## Outputs & Custom Checks

- Each redraw script writes publication-named PDF and PNG files into its corresponding experiment's `outputs/` directory. Pre-rendered paper PDFs are already archived under each experiment's `figures/` directory.
- If `Calibri` (`calibri.ttf` and `calibrib.ttf`) is installed locally, pass `--font-dir /path/to/fonts`; otherwise available fallback fonts are used.
- To verify freshly redrawn PDFs alongside the archived ones, pass the same `--output /path/to/output` to all three redraw scripts and run:

```bash
python3 thermal_tools/verify.py --rendered /path/to/output
```

`verify.py` checks Fig. 15 heatmap extrema and ROI indices, Fig. 15(b)/Fig. 16 baseline consistency across all 32 operating points, Fig. 17 trace statistics, and required text labels in all PDFs.
