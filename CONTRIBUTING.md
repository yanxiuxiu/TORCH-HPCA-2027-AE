# Contributor & Agent Integration Guide (Temporary — Remove Before Final AE Release)

Follow this guide when integrating a new experiment module `<module>` into `TORCH-HPCA-2027-AE`.

## 1. Git Workflow

1. Pull the latest `main` branch and create a dedicated branch:
   ```bash
   git checkout -b feat/<module>
   ```
2. Keep changes scoped to your new module. **Do not modify** existing modules (`noise`, `flex_tile`, `thermal`) or `README.md` / `Makefile` / `Dockerfile` directly (leave top-level integration and final review to the repository maintainer).

## 2. Where to Place Files

Use the existing repository layout (`<module>` should be short, lowercase `snake_case`, e.g. `ablation`, `prefill`):

| Role | Path | Rules |
| --- | --- | --- |
| Simulation parameters | `configs/<module>.yaml` | Store all tunable/experiment parameters in YAML (do not add `.json` configs or hardcode parameters in code). |
| Source code | `src/<module>/` | Resolve repo root via `Path(__file__).resolve().parents[2]`. No hardcoded machine paths, no Chinese strings/logs/errors, and **no comments or docstrings** in Python files. |
| Third-party code (if any) | `third_party/<tool>/` | Only if bundling an external tool/simulator; include its original `LICENSE`. Do not commit compiled binaries. |
| Simulation inputs | `data/inputs/<module>/` | Minimal required inputs only. Use clean English filenames and column/field names consistent with paper parameters (no `_v2` or internal IDs). Compress large text traces with `.gz`. |
| Reference data (for verification/redraw) | `data/reference/<module>/` | Archived expected outputs used for automated verification or fast redrawing. |
| Pre-generated paper figures | `figures/<module>/` | Publication PDF (and optional PNG preview). Final figure filenames will be unified after camera-ready freeze. |
| Fixed entry script | `scripts/run_<module>.sh` | Executable (`chmod +x`, LF line endings), runnable from repo root, writes all outputs strictly under `outputs/<module>/`, and verifies results against `data/reference/<module>/`. |

**Do not create** sub-directory `README.md`, `.gitignore`, or `requirements.txt` files.

## 3. Dependencies

- **Python packages**: Append compatible version ranges (e.g., `pkg>=1.0,<2`) to the root `requirements.txt` without breaking existing packages.
- **System / C++ / CUDA / special dependencies**: Do not edit `Dockerfile` directly unless tested; instead list exact Ubuntu 24.04 `apt-get` packages and build commands in your PR/commit description so they can be merged cleanly into `Dockerfile`.

## 4. Script Template (`scripts/run_<module>.sh`)

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

cd "${ROOT_DIR}"
"${PYTHON}" src/<module>/run.py --config configs/<module>.yaml --out-dir outputs/<module>
```

## 5. Pre-Push Verification Checklist

Before pushing `feat/<module>`, verify all of the following on Linux / WSL:

- [ ] `bash scripts/run_<module>.sh` runs cleanly from the repository root, writes only under `outputs/<module>/`, and passes numerical verification against `data/reference/<module>/`.
- [ ] `bash scripts/run_quick.sh` still passes without regressions.
- [ ] No hardcoded absolute paths (`/home/...`, `/mnt/...`, `C:\...`) exist anywhere in `src/<module>/` or `configs/<module>.yaml`.
- [ ] `outputs/` and temporary build files are cleaned before committing (`git status` contains only intended source/config/data/figure files).
- [ ] Include in your commit/PR summary: (1) corresponding paper figure/table, (2) estimated runtime (quick vs. full), and (3) any extra system/Docker dependencies.

## 6. Final Paper & Release TODO

- [ ] **Update Section VII-C (Page 10, Fig. 14 ablation prose)** to match the recomputed `outputs/ablation/ablation_opt175b_ae.pdf`:
  - `1.82×` → **`1.83×`** (Naïve TORCH performance vs. DGX B200 4 TB/s)
  - `2.40×` → **`2.44×`** (+ FOCA performance)
  - `92%` → **`88.0%`** (THCA normalized MZM temperature fluctuation reduction on OPT-175B, B=16, 512×512 Tile: `3.09 K → 0.37 K`, ratio `0.12`)
  - `2.4× to 2.59×` → **`2.44× to 2.56×`** (+ DOCE performance)
- [ ] **Check Abstract (Page 1)** thermal reduction headline (`85%` vs. Section VII-D 8-config average `82.4%` / OPT-175B B=16 `88.0%`).
- [ ] **Replace Fig. 14 PDF** in the manuscript with `figures/ablation/ablation_opt175b_ae.pdf` (also exported to `PDF/exp_ablation_new.pdf`).
- [ ] **Camera-ready AE freeze**: unify figure filenames across `figures/` and `src/` to match final paper figure numbers, run full `docker build` + `docker run` verification, and delete this temporary `CONTRIBUTING.md`.
