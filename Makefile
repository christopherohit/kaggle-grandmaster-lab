.PHONY: audit build-ntl-audit build-ntl-nb push-ntl-dataset push-ntl-notebook build-santa-audit build-santa-nb push-santa-dataset push-santa-notebook build-qcc-audit build-qcc-nb push-qcc-dataset push-qcc-notebook build-ple-audit build-ple-nb push-ple-dataset push-ple-notebook

PYTHON ?= python3
NTL_POOL ?= data/ntl_open_pool.parquet
NTL_BUILD ?= build/ntl_dataset_v2
NTL_NB_BUILD ?= build/ntl_notebook_v2
SANTA_P0 ?= data/phase0_gate_results.json
SANTA_BENCH ?= data/improved_30.json
SANTA_BUILD ?= build/santa_dataset_v2
SANTA_NB_BUILD ?= build/santa_notebook_v2
QCC_INVSQRT_JSON ?= data/invsqrt_audit_summary.json
QCC_DFTHC_RECEIPTS ?= data/submission_C45_receipt.json data/submission_C44_receipt.json data/submission_C43_receipt.json data/submission_C42_receipt.json data/submission_C40_receipt.json data/submission_B95_C45_receipt.json
QCC_BUILD ?= build/qcc_dataset_v2
QCC_NB_BUILD ?= build/qcc_notebook_v2
PLE_DEV_YAML ?= data/dev_set.yaml
PLE_BUILD ?= build/ple_dataset_v2
PLE_NB_BUILD ?= build/ple_notebook_v2

audit:
	$(PYTHON) scripts/sanitize_check.py

build-ntl-audit:
	$(PYTHON) name-that-llm/build_open_pool_audit.py \
		--pool-parquet $(NTL_POOL) \
		--out-dir name-that-llm \
		--fig-out assets/ntl_open_pool_v22_audit.png

build-ntl-nb:
	$(PYTHON) name-that-llm/build_ntl_notebook.py \
		--out $(NTL_NB_BUILD)/name-that-llm-open-pool-audit-drop-in-oof-kit.ipynb
	cp name-that-llm/kernel-metadata.json $(NTL_NB_BUILD)/kernel-metadata.json

push-ntl-dataset: audit
	@test -d $(NTL_BUILD) || (echo "Stage all 5 CSVs + README.md in $(NTL_BUILD) first"; exit 1)
	$(PYTHON) name-that-llm/build_dataset_metadata.py --dataset-dir $(NTL_BUILD)
	kaggle datasets version -p $(NTL_BUILD) \
		-m "v2: add Open Pool v22 18-model audit and kimi-k3 reasoning strata CSVs" \
		--dir-mode zip

push-ntl-notebook: audit build-ntl-nb
	kaggle kernels push -p $(NTL_NB_BUILD)

build-santa-audit:
	$(PYTHON) santa-2026/build_phase0_benchmark_audit.py \
		--phase0-json $(SANTA_P0) \
		--bench-json $(SANTA_BENCH) \
		--out-dir santa-2026 \
		--fig-out assets/santa_2026_phase0_and_regwall.png

build-santa-nb:
	$(PYTHON) santa-2026/build_santa_notebook.py \
		--cpp santa-2026/santa_baseline.cpp \
		--out $(SANTA_NB_BUILD)/santa_2026_algebraic_anatomy_cpp_solver.ipynb
	cp santa-2026/kernel-metadata.json $(SANTA_NB_BUILD)/kernel-metadata.json

push-santa-dataset: audit
	@test -d $(SANTA_BUILD) || (echo "Stage all 4 CSVs + atlas_summary.json + README.md in $(SANTA_BUILD) first"; exit 1)
	$(PYTHON) santa-2026/build_dataset_metadata.py --dataset-dir $(SANTA_BUILD)
	kaggle datasets version -p $(SANTA_BUILD) \
		-m "v2: add Phase-0 T1-T5 H_rand audit and 30-puzzle 5-engine benchmark CSVs" \
		--dir-mode zip

push-santa-notebook: audit build-santa-nb
	kaggle kernels push -p $(SANTA_NB_BUILD)

build-qcc-audit:
	$(PYTHON) google-qcc/build_qcc_v2_audit.py \
		--invsqrt-json $(QCC_INVSQRT_JSON) \
		--dfthc-receipts $(QCC_DFTHC_RECEIPTS) \
		--out-dir google-qcc \
		--fig-out assets/qcc_invsqrt_and_dfthc_audit.png

build-qcc-nb:
	$(PYTHON) google-qcc/build_qcc_notebook4.py \
		--out $(QCC_NB_BUILD)/qcc_verifier_anatomy_eda.ipynb
	cp google-qcc/kernel-metadata.json $(QCC_NB_BUILD)/kernel-metadata.json

push-qcc-dataset: audit
	@test -d $(QCC_BUILD) || (echo "Stage all 6 CSVs + figures + atlas_summary.json + README.md in $(QCC_BUILD) first"; exit 1)
	$(PYTHON) google-qcc/build_dataset_metadata.py --dataset-dir $(QCC_BUILD)
	kaggle datasets version -p $(QCC_BUILD) \
		-m "v2: add 3.13M InvSqrt verifier-trap audit, DFTHC truncation cliffs & DQI k=0 R fix" \
		--dir-mode zip

push-qcc-notebook: audit build-qcc-nb
	kaggle kernels push -p $(QCC_NB_BUILD)

build-ple-audit:
	$(PYTHON) ple-gga/build_ple_gga_v2_audit.py \
		--dev-yaml $(PLE_DEV_YAML) \
		--v1-cat-csv ple-gga/ple_29_dev_task_catalogue.csv \
		--v1-lat-csv $(PLE_BUILD)/gga_latency_action_budget.csv \
		--out-dir ple-gga \
		--fig-out assets/ple_gga_traps_and_limits.png

build-ple-nb:
	$(PYTHON) ple-gga/build_notebook5.py \
		--out $(PLE_NB_BUILD)/ple_gga_harness_eda.ipynb
	cp ple-gga/kernel-metadata.json $(PLE_NB_BUILD)/kernel-metadata.json

push-ple-dataset: audit
	@test -d $(PLE_BUILD) || (echo "Stage all 5 CSVs + figures + atlas_summary.json + README.md in $(PLE_BUILD) first"; exit 1)
	$(PYTHON) ple-gga/build_dataset_metadata.py --dataset-dir $(PLE_BUILD)
	kaggle datasets version -p $(PLE_BUILD) \
		-m "v2: add 29-task dev_set.yaml traps, 8-model API matrix, artifact limits & 5.0Hz GGA fix" \
		--dir-mode zip

push-ple-notebook: audit build-ple-nb
	kaggle kernels push -p $(PLE_NB_BUILD)
