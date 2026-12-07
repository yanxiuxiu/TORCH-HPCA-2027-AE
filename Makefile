PYTHON ?= python3
JOBS ?= 4

.PHONY: help quick redraw noise flex-tile thermal-redraw thermal-verify solver thermal-sample clean

help:
	@echo "TORCH HPCA 2027 Artifact Evaluation targets:"
	@echo "  make quick           - Run scripts/run_quick.sh (noise + flex-tile + thermal redraw + verify)"
	@echo "  make redraw          - Run scripts/redraw_all.sh (redraw all figures from data/reference/)"
	@echo "  make solver          - Run scripts/build_solver.sh (build third_party/hotspot binaries)"
	@echo "  make thermal-sample  - Run scripts/run_thermal_sample.sh (Fig.17 full + sample Fig.15/16)"
	@echo "  make clean           - Clean solver build artifacts and outputs/"

quick:
	PYTHON=$(PYTHON) bash scripts/run_quick.sh

redraw:
	PYTHON=$(PYTHON) bash scripts/redraw_all.sh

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
	JOBS=$(JOBS) bash scripts/build_solver.sh

thermal-sample:
	PYTHON=$(PYTHON) JOBS=$(JOBS) bash scripts/run_thermal_sample.sh

clean:
	$(MAKE) -C third_party/hotspot clean
	rm -rf outputs
