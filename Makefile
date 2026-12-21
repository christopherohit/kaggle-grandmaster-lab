.PHONY: audit build-ntl-audit build-ntl-nb push-ntl-dataset push-ntl-notebook

PYTHON ?= python3
NTL_POOL ?= data/ntl_open_pool.parquet
NTL_BUILD ?= build/ntl_dataset_v2
NTL_NB_BUILD ?= build/ntl_notebook_v2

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
