PYTHON ?= python3
JOBS ?= 4

.PHONY: help quick redraw noise flex-tile thermal-redraw thermal-verify solver thermal-sample clean

help:
	@echo "TORCH HPCA 2027 Artifact Evaluation targets:"
	@echo "  make quick           - Run noise + flex-tile + thermal redraw + all verifications"
	@echo "  make redraw          - Redraw all figures from archived data/"
	@echo "  make noise           - Recompute noise & SNR data, verify, and plot"
	@echo "  make flex-tile       - Recompute flexible tile power breakdown, verify XLSX, and plot PDF"
	@echo "  make thermal-redraw  - Redraw Fig.15, Fig.16, and Fig.17 from archived data/"
	@echo "  make thermal-verify  - Cross-check archived thermal datasets and PDFs"
	@echo "  make solver          - Compile shared HotSpot binaries (hotspot + export) with SuperLU"
	@echo "  make thermal-sample  - Build solver and run Fig.17 full replay + sample Fig.15/16 cases"
	@echo "  make clean           - Clean solver build artifacts and outputs/"

quick: noise flex-tile thermal-redraw thermal-verify
	@echo "All quick reproduction and verification checks PASSED."

redraw:
	$(PYTHON) src/noise/plot_noise.py --data-dir data/noise/reference --output-dir outputs/noise/figures
	$(PYTHON) src/flex_tile/simulate.py --verify
	$(MAKE) thermal-redraw
	$(MAKE) thermal-verify

noise:
	$(PYTHON) src/noise/reproduce.py

flex-tile:
	$(PYTHON) src/flex_tile/simulate.py --verify

thermal-redraw:
	$(PYTHON) src/thermal/plot_fig15_fig16.py 15
	$(PYTHON) src/thermal/plot_fig15_fig16.py 16
	$(PYTHON) src/thermal/plot_fig17.py

thermal-verify:
	$(PYTHON) src/thermal/verify.py

solver:
	$(MAKE) -C solver -j$(JOBS) SUPERLU=1 export

thermal-sample: solver
	$(PYTHON) src/thermal/simulate_fig17.py
	MKL_NUM_THREADS=$(JOBS) OMP_NUM_THREADS=$(JOBS) OPENBLAS_NUM_THREADS=$(JOBS) \
		$(PYTHON) src/thermal/replay.py 15 --tile 512 --model OPT175B --batch 16 --layout hom --map
	MKL_NUM_THREADS=$(JOBS) OMP_NUM_THREADS=$(JOBS) OPENBLAS_NUM_THREADS=$(JOBS) \
		$(PYTHON) src/thermal/replay.py 15 --tile 512 --model OPT175B --batch 16 --layout 2x2 --map
	MKL_NUM_THREADS=$(JOBS) OMP_NUM_THREADS=$(JOBS) OPENBLAS_NUM_THREADS=$(JOBS) \
		$(PYTHON) src/thermal/replay.py 16 --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2

clean:
	$(MAKE) -C solver clean
	rm -rf outputs
