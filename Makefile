PYTHON ?= python3
JOBS ?= 4

.PHONY: help quick redraw noise flex-tile thermal-redraw thermal-verify solver thermal-sample clean

help:
	@echo "TORCH HPCA 2027 Artifact Evaluation targets:"
	@echo "  make quick           - Kick-the-tires: run noise + flex-tile + thermal redraw + all verifications"
	@echo "  make redraw          - Redraw all figures from archived reference CSV/JSON/NPZ data"
	@echo "  make noise           - Recompute noise & SNR Monte Carlo data, verify, and plot"
	@echo "  make flex-tile       - Recompute flexible tile power breakdown, verify XLSX, and plot PDF"
	@echo "  make thermal-redraw  - Redraw Fig.15, Fig.16, and Fig.17 from archived reference data"
	@echo "  make thermal-verify  - Cross-check archived and redrawn thermal data & PDFs"
	@echo "  make solver          - Compile shared HotSpot binaries (hotspot + export) with SuperLU"
	@echo "  make thermal-sample  - Build solver and run Fig.17 full replay + sample Fig.15/16 cases"
	@echo "  make clean           - Clean solver build artifacts"

quick: noise flex-tile thermal-redraw thermal-verify
	@echo "All quick reproduction and verification checks PASSED."

redraw:
	cd noise_experiment && $(PYTHON) plot_noise.py --data-dir reference --output-dir outputs/reference_figures
	cd flex_tile_experiment && $(PYTHON) simulate.py --verify
	$(MAKE) thermal-redraw
	$(MAKE) thermal-verify

noise:
	cd noise_experiment && $(PYTHON) reproduce.py

flex-tile:
	cd flex_tile_experiment && $(PYTHON) simulate.py --verify

thermal-redraw:
	$(PYTHON) fig15_experiment/scripts/redraw.py
	$(PYTHON) fig16_experiment/scripts/redraw.py
	$(PYTHON) fig17_experiment/scripts/redraw.py

thermal-verify:
	$(PYTHON) thermal_tools/verify.py

solver:
	$(MAKE) -C thermal_tools/simulation/solver -j$(JOBS) SUPERLU=1 export

thermal-sample: solver
	$(PYTHON) fig17_experiment/scripts/simulate.py
	MKL_NUM_THREADS=$(JOBS) OMP_NUM_THREADS=$(JOBS) OPENBLAS_NUM_THREADS=$(JOBS) \
		$(PYTHON) fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout hom --map
	MKL_NUM_THREADS=$(JOBS) OMP_NUM_THREADS=$(JOBS) OPENBLAS_NUM_THREADS=$(JOBS) \
		$(PYTHON) fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout 2x2 --map
	MKL_NUM_THREADS=$(JOBS) OMP_NUM_THREADS=$(JOBS) OPENBLAS_NUM_THREADS=$(JOBS) \
		$(PYTHON) fig16_experiment/scripts/simulate.py --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2

clean:
	$(MAKE) -C thermal_tools/simulation/solver clean
