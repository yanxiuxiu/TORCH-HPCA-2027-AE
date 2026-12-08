PYTHON ?= python3
JOBS ?= 4

.PHONY: help quick redraw noise flex-tile power-breakdown prefill prefill-full communication communication-full memory memory-full accuracy table3-deps thermal-redraw thermal-verify solver thermal-sample ablation clean

help:
	@echo "TORCH HPCA 2027 Artifact Evaluation targets:"
	@echo "  make quick              - Run scripts/run_quick.sh (all lightweight experiments + verification)"
	@echo "  make redraw             - Run scripts/redraw_all.sh (redraw all figures from data/reference/)"
	@echo "  make power-breakdown    - Run scripts/run_power_breakdown.sh (architecture area & tile power breakdown)"
	@echo "  make prefill            - Run scripts/run_prefill.sh (fast redraw & verify)"
	@echo "  make prefill-full       - Run scripts/run_prefill.sh --full (recompute 60 baseline + 12 TORCH cases)"
	@echo "  make table3-deps        - Fetch and build ns-3.47 core + Ramulator 2.1.0 into outputs/deps/"
	@echo "  make communication      - Run Table III ns-3 communication validation (9 representative points, requires NS3_ROOT)"
	@echo "  make communication-full - Run Table III ns-3 validation (9 representative + 300 curve points, requires NS3_ROOT)"
	@echo "  make memory             - Run Table III analytical HBM validation"
	@echo "  make memory-full        - Run Table III full Ramulator + ns-3 HBM validation (uses outputs/deps/ by default)"
	@echo "  make accuracy           - Run scripts/run_accuracy.sh (Table V reference summary + dry-run plan)"
	@echo "  make solver             - Run scripts/build_solver.sh (build third_party/hotspot binaries)"
	@echo "  make thermal-sample     - Run scripts/run_thermal_sample.sh (sample thermal fluctuation & cooling cases)"
	@echo "  make ablation           - Run scripts/run_ablation.sh (derive ablation study from upstream outputs)"
	@echo "  make clean              - Clean solver build artifacts and outputs/"

quick:
	PYTHON=$(PYTHON) bash scripts/run_quick.sh

redraw:
	PYTHON=$(PYTHON) bash scripts/redraw_all.sh

noise:
	PYTHON=$(PYTHON) bash scripts/run_noise.sh

flex-tile:
	PYTHON=$(PYTHON) bash scripts/run_flex_tile.sh

power-breakdown:
	PYTHON=$(PYTHON) bash scripts/run_power_breakdown.sh

prefill:
	PYTHON=$(PYTHON) bash scripts/run_prefill.sh

prefill-full:
	PYTHON=$(PYTHON) bash scripts/run_prefill.sh --full

table3-deps:
	PYTHON=$(PYTHON) JOBS=$(JOBS) bash scripts/build_table3_deps.sh

communication:
	PYTHON=$(PYTHON) bash scripts/run_communication.sh

communication-full:
	PYTHON=$(PYTHON) bash scripts/run_communication.sh --full

memory:
	PYTHON=$(PYTHON) bash scripts/run_memory.sh

memory-full:
	PYTHON=$(PYTHON) bash scripts/run_memory.sh --full --ramulator-root outputs/deps/ramulator2 --ns3-root outputs/deps/ns-3.47

accuracy:
	PYTHON=$(PYTHON) bash scripts/run_accuracy.sh

thermal-redraw:
	$(PYTHON) src/thermal/plot_thermal.py fluctuations
	$(PYTHON) src/thermal/plot_thermal.py cooling

thermal-verify:
	$(PYTHON) src/thermal/verify.py

solver:
	JOBS=$(JOBS) bash scripts/build_solver.sh

thermal-sample:
	PYTHON=$(PYTHON) JOBS=$(JOBS) bash scripts/run_thermal_sample.sh

ablation:
	PYTHON=$(PYTHON) bash scripts/run_ablation.sh

clean:
	$(MAKE) -C third_party/hotspot clean
	rm -rf outputs
