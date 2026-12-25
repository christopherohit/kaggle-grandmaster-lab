# Novartis Breast Cancer — Day-99 Domain-Shift & Quarantine Atlas (v1)

A **100% metadata-only, zero-patient-leakage** structural & diagnostic atlas for [**Novartis - Breast Cancer Progression Prediction**](https://www.kaggle.com/competitions/novartis-breastcancer).

- **Companion CPU Notebook (Zero-Dep Harrell's C-Index + Drop-In OOF Audit):** [Novartis | Zero-Dep C-Index, 60-Col Shift & Visit Kit](https://www.kaggle.com/code/hendrichscullen/novartis-day99-cindex-shift-visit-stress-kit)
- **Open-Source Mirror & Reproducible Scripts:** [christopherohit/kaggle-grandmaster-lab/novartis-breastcancer](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/novartis-breastcancer)

> **Zero Patient Leakage**: Contains **zero** patient IDs (`USUBJID`) and **zero** raw patient rows — strictly column-level quarantine statistics, table-level Day-99 longitudinal cadence health, visit-masking ablation scores, and 2-decimal LB rounding bootstrap intervals.

## What's Inside (5 CSVs + Summary JSON)
1. **`novartis_column_quarantine_matrix.csv`** (`293` rows × `17` cols): classifies every feature column across `train.csv` (`1,146` `STUDYTYPE=2` registry patients) vs. `test.csv` placeholder (`3` `STUDYTYPE=1` + `3` `STUDYTYPE=2`), flagging all **`60` train-zero columns** (`56 CMATC_*`, `3 SAEHLG_*`, `THERAPY5`) and the **`4` that activate exclusively on `STUDYTYPE=1`** (`SAEHLG_10`, `CMATC_2`, `CMATC_3`, `THERAPY5`).
2. **`novartis_longitudinal_cadence_audit.csv`** (`8` rows × `21` cols): verifies strict **Day-99 landmark compliance** (`0` violations across all `8` tables) plus patient coverage (`52.4%–97.7%`), visits/patient quantiles, and missingness.
3. **`novartis_longitudinal_col_health.csv`**: column-level null rates & ranges across all `8` tables, flagging **`ECG.QRSINTERV` & `ECG.PRINTERV` = `100%` null on `STUDYTYPE=1`** vs. `0%` on `STUDYTYPE=2`, plus `QTCFTIME` range (`330.2–952.9` ms).
4. **`novartis_visit_masking_ablation.csv`** (`9` rows × `7` cols): 5-fold Stratified CV LightGBM Harrell's C-index (pure-NumPy, no `lifelines`/`sksurv`) dropping `0% / 25% / 50% / 75%` of post-Day-0 visits (with vs. without visit counts).
5. **`novartis_cindex_2dec_tie_bootstrap.csv`** (`4` rows × `15` cols): 400-resample stratified Harrell's C-index bootstrap quantifying Public (`35%`, `~322` pts) vs. Private (`65%`, `~598` pts) sampling variance and 2-decimal LB tie widths.
6. **`atlas_summary.json`**: machine-readable summary and zero-leakage provenance flags.

## Provenance & Update Frequency
- Computed strictly from the official public `novartis-breastcancer` competition CSVs using reproducible Python scripts (`build_novartis_v1_atlas.py`, `build_novartis_notebook.py`).
- Updated if host schema clarifications or additional diagnostic ablations appear prior to the competition deadline (`2027-03-18`).
