#!/usr/bin/env python3
"""Write Kaggle Usability 10.00 dataset-metadata.json for Novartis Shift & Quarantine Atlas v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

META = {
    "title": "Novartis Day-99 Shift & Quarantine Atlas",
    "id": "hendrichscullen/novartis-day99-shift-quarantine-atlas",
    "subtitle": "Metadata-only 60-col shift audit, ECG traps, visit-masking & LB tie bootstrap",
    "description": (
        "# Novartis Breast Cancer — Day-99 Domain-Shift & Quarantine Atlas (v1)\n\n"
        "A **100% metadata-only, zero-patient-leakage** diagnostic atlas for "
        "[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer). "
        "Contains **zero raw patient IDs (`USUBJID`) and zero raw patient records** — only aggregate structural statistics, "
        "column quarantine tiers, longitudinal cadence health, visit-masking ablation results, and 2-decimal LB rounding bootstrap intervals.\n\n"
        "- **Companion CPU Notebook (Zero-Dep Harrell's C-Index + Drop-In OOF Auditor):** "
        "[Novartis | Zero-Dep C-Index, 60-Col Shift & Visit Kit](https://www.kaggle.com/code/hendrichscullen/novartis-day99-cindex-shift-visit-stress-kit)\n"
        "- **Open-Source Mirror & Reproducible Scripts:** "
        "[christopherohit/kaggle-grandmaster-lab/novartis-breastcancer](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/novartis-breastcancer)\n\n"
        "## Why This Atlas Helps\n"
        "1. **Exact 60-Column Train-Zero / `STUDYTYPE=1` Quarantine Matrix:** Catalogues all 293 feature columns across `train.csv` (`STUDYTYPE=2` only) "
        "vs. `test.csv` placeholder (`STUDYTYPE=1` and `STUDYTYPE=2`), flagging all 60 train-zero columns (`56 CMATC_*`, `3 SAEHLG_*`, `THERAPY5`) "
        "and the 4 that turn active exclusively on `STUDYTYPE=1`.\n"
        "2. **8-Table Longitudinal Cadence & `ECG` Missingness Traps:** Verifies strict Day-99 landmark compliance (`0` violations across all 8 tables) "
        "and flags `ECG.QRSINTERV` & `ECG.PRINTERV` = `100%` null on `STUDYTYPE=1` vs. `0%` on `STUDYTYPE=2`.\n"
        "3. **Visit-Masking Stress Test:** Measures 5-fold Stratified CV LightGBM Harrell's C-index as `0% / 25% / 50% / 75%` of post-Day-0 visits are dropped (with vs. without visit counts).\n"
        "4. **2-Decimal LB Tie-Width Bootstrap:** Quantifies Public (`35%`, ~322 pts) vs. Private (`65%`, ~598 pts) C-index sampling variance and 2-decimal rounding tie clusters.\n\n"
        "## Provenance & Update Frequency\n"
        "Derived solely from official public competition tables (`novartis-breastcancer`) using reproducible Python scripts with zero external clinical records. "
        "Updated if material competition schema clarifications or new diagnostics arise before the deadline."
    ),
    "licenses": [{"name": "CC-BY-4.0"}],
    "keywords": ["healthcare", "medicine", "tabular", "cancer", "exploratory data analysis"],
    "expectedUpdateFrequency": "never",
    "resources": [
        {
            "path": "novartis_column_quarantine_matrix.csv",
            "description": "All 293 feature columns classified into domain-shift quarantine tiers with train missingness, zero-fraction, and STUDYTYPE=1/2 placeholder activity counts.",
            "schema": {
                "fields": [
                    {"name": "column", "description": "Original feature column name from train.csv/test.csv", "type": "string"},
                    {"name": "prefix_group", "description": "Prefix group (CMATC, SAEHLG, SAESOC, THERAPY, ID_DOMAIN, CLINICAL_BASE)", "type": "string"},
                    {"name": "dtype", "description": "Pandas dtype in train.csv", "type": "string"},
                    {"name": "train_n_missing", "description": "Missing value count in train.csv (n=1,146)", "type": "integer"},
                    {"name": "train_pct_missing", "description": "Missing percentage in train.csv", "type": "number"},
                    {"name": "train_n_nonzero", "description": "Non-zero (or non-null for strings) count in train.csv", "type": "integer"},
                    {"name": "train_pct_zero_excl_na", "description": "Zero percentage among non-null numeric train values", "type": "number"},
                    {"name": "train_nunique_excl_na", "description": "Unique non-null values in train.csv", "type": "integer"},
                    {"name": "train_nunique_incl_na", "description": "Unique values including NaN in train.csv", "type": "integer"},
                    {"name": "train_mean", "description": "Mean of numeric column in train.csv", "type": "number"},
                    {"name": "train_std", "description": "Sample standard deviation of numeric column in train.csv", "type": "number"},
                    {"name": "test_s1_nonzero_cnt", "description": "Non-zero count among STUDYTYPE=1 placeholder test rows (n=3)", "type": "integer"},
                    {"name": "test_s2_nonzero_cnt", "description": "Non-zero count among STUDYTYPE=2 placeholder test rows (n=3)", "type": "integer"},
                    {"name": "test_s1_missing_cnt", "description": "Missing count among STUDYTYPE=1 placeholder test rows", "type": "integer"},
                    {"name": "test_s2_missing_cnt", "description": "Missing count among STUDYTYPE=2 placeholder test rows", "type": "integer"},
                    {"name": "quarantine_tier", "description": "Assigned domain-shift quarantine category", "type": "string"},
                    {"name": "note", "description": "Human-readable rationale for quarantine tier", "type": "string"},
                ]
            },
        },
        {
            "path": "novartis_longitudinal_cadence_audit.csv",
            "description": "Table-level Day-99 landmark compliance, patient coverage, and visits-per-patient quantiles across all 8 longitudinal/prior tables.",
            "schema": {
                "fields": [
                    {"name": "table", "description": "Longitudinal or prior table name", "type": "string"},
                    {"name": "train_rows", "description": "Row count in train table", "type": "integer"},
                    {"name": "train_n_cols", "description": "Column count in train table", "type": "integer"},
                    {"name": "train_unique_patients", "description": "Distinct patients appearing in train table", "type": "integer"},
                    {"name": "train_pct_patients_covered", "description": "Percentage of 1,146 train patients present in table", "type": "number"},
                    {"name": "train_visits_min", "description": "Minimum rows per covered train patient", "type": "integer"},
                    {"name": "train_visits_p10", "description": "10th percentile rows per covered train patient", "type": "number"},
                    {"name": "train_visits_p50", "description": "Median rows per covered train patient", "type": "number"},
                    {"name": "train_visits_p90", "description": "90th percentile rows per covered train patient", "type": "number"},
                    {"name": "train_visits_max", "description": "Maximum rows per covered train patient", "type": "integer"},
                    {"name": "train_overall_pct_null", "description": "Overall cell null percentage in train table", "type": "number"},
                    {"name": "train_day_min", "description": "Minimum day index observed across table day columns in train", "type": "number"},
                    {"name": "train_day_max", "description": "Maximum day index observed across table day columns in train", "type": "number"},
                    {"name": "train_day_gt99_violations", "description": "Count of train rows violating the Day-99 landmark cutoff", "type": "integer"},
                    {"name": "test_rows", "description": "Row count in placeholder test table", "type": "integer"},
                    {"name": "test_unique_patients", "description": "Distinct patients in placeholder test table", "type": "integer"},
                    {"name": "test_s1_rows", "description": "Placeholder test rows belonging to STUDYTYPE=1", "type": "integer"},
                    {"name": "test_s2_rows", "description": "Placeholder test rows belonging to STUDYTYPE=2", "type": "integer"},
                    {"name": "test_day_min", "description": "Minimum day index observed in placeholder test table", "type": "number"},
                    {"name": "test_day_max", "description": "Maximum day index observed in placeholder test table", "type": "number"},
                    {"name": "test_day_gt99_violations", "description": "Count of test rows violating the Day-99 landmark cutoff", "type": "integer"},
                ]
            },
        },
        {
            "path": "novartis_longitudinal_col_health.csv",
            "description": "Column-level null rates and ranges across all 8 longitudinal/prior tables, flagging STUDYTYPE=1 100%-missing traps (ECG.QRSINTERV, ECG.PRINTERV).",
            "schema": {
                "fields": [
                    {"name": "table", "description": "Table name", "type": "string"},
                    {"name": "column", "description": "Column name", "type": "string"},
                    {"name": "dtype", "description": "Pandas dtype", "type": "string"},
                    {"name": "is_day_col", "description": "Whether column records study day offset", "type": "boolean"},
                    {"name": "train_pct_null", "description": "Null percentage in train table", "type": "number"},
                    {"name": "train_nunique", "description": "Unique non-null values in train", "type": "integer"},
                    {"name": "train_min", "description": "Minimum numeric value in train", "type": "number"},
                    {"name": "train_p50", "description": "Median numeric value in train", "type": "number"},
                    {"name": "train_max", "description": "Maximum numeric value in train", "type": "number"},
                    {"name": "test_s1_rows", "description": "STUDYTYPE=1 placeholder row count in test table", "type": "integer"},
                    {"name": "test_s1_pct_null", "description": "Null percentage on STUDYTYPE=1 placeholder rows", "type": "number"},
                    {"name": "test_s2_rows", "description": "STUDYTYPE=2 placeholder row count in test table", "type": "integer"},
                    {"name": "test_s2_pct_null", "description": "Null percentage on STUDYTYPE=2 placeholder rows", "type": "number"},
                    {"name": "study1_missing_trap", "description": "True when STUDYTYPE=1 test rows are 100% null while train is <50% null", "type": "boolean"},
                ]
            },
        },
        {
            "path": "novartis_visit_masking_ablation.csv",
            "description": "5-fold Stratified CV LightGBM Harrell's C-index ablation under 0%, 25%, 50%, 75% dropped post-Day-0 visits (with vs. without visit-count features).",
            "schema": {
                "fields": [
                    {"name": "regime", "description": "Experiment regime label", "type": "string"},
                    {"name": "drop_post_day0_frac", "description": "Fraction of post-Day-0 longitudinal visits randomly dropped", "type": "number"},
                    {"name": "include_visit_counts", "description": "Whether per-table visit counts were included as features", "type": "boolean"},
                    {"name": "n_features", "description": "Total feature count fed into LightGBM", "type": "integer"},
                    {"name": "oof_harrell_c_index", "description": "5-fold OOF pure-NumPy Harrell's C-index", "type": "number"},
                    {"name": "delta_vs_base_only", "description": "Delta C-index vs baseline-table-only model", "type": "number"},
                    {"name": "delta_vs_full_with_counts", "description": "Delta C-index vs full unmasked with-counts model", "type": "number"},
                ]
            },
        },
        {
            "path": "novartis_cindex_2dec_tie_bootstrap.csv",
            "description": "400-resample stratified Harrell's C-index bootstrap quantifying Public (35%) vs Private (65%) sampling variance and 2-decimal LB tie widths.",
            "schema": {
                "fields": [
                    {"name": "split_regime", "description": "Simulated evaluation split scale", "type": "string"},
                    {"name": "n_study1", "description": "Simulated STUDYTYPE=1 patients", "type": "integer"},
                    {"name": "n_study2", "description": "Simulated STUDYTYPE=2 patients", "type": "integer"},
                    {"name": "n_total", "description": "Total simulated patients", "type": "integer"},
                    {"name": "n_boot", "description": "Number of bootstrap resamples", "type": "integer"},
                    {"name": "c_mean", "description": "Bootstrap mean stratified C-index", "type": "number"},
                    {"name": "c_sd", "description": "Bootstrap standard deviation", "type": "number"},
                    {"name": "c_p05", "description": "5th percentile C-index", "type": "number"},
                    {"name": "c_p50", "description": "Median C-index", "type": "number"},
                    {"name": "c_p95", "description": "95th percentile C-index", "type": "number"},
                    {"name": "ci90_width", "description": "Width of 90% bootstrap interval (p95 - p05)", "type": "number"},
                    {"name": "modal_2dec_bin", "description": "Most frequent 2-decimal rounded LB score bin", "type": "number"},
                    {"name": "pct_in_modal_2dec_bin", "description": "Percent of bootstrap draws landing in modal 2-decimal bin", "type": "number"},
                    {"name": "n_distinct_2dec_bins", "description": "Number of distinct 2-decimal bins spanned across resamples", "type": "integer"},
                    {"name": "note", "description": "Context note for split regime", "type": "string"},
                ]
            },
        },
        {
            "path": "atlas_summary.json",
            "description": "High-level machine-readable JSON summary of dataset audit findings and zero-patient-leakage flags.",
        },
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.dataset_dir / "dataset-metadata.json"
    out.write_text(json.dumps(META, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
