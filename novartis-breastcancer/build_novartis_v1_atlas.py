#!/usr/bin/env python3
"""Build metadata-only, zero-leakage Novartis Breast Cancer Shift & Quarantine Atlas (v1).

Reads official competition CSVs strictly read-only and outputs aggregate structural
metadata, column quarantine tiers, longitudinal cadence health, visit-masking ablation
metrics, and 2-decimal LB rounding uncertainty — ZERO raw patient IDs or patient rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


LONG_TABLES: list[tuple[str, list[str]]] = [
    ("VS", ["VSTESTDAY"]),
    ("ECOG", ["ECOGDAY"]),
    ("ECG", ["ECGDAY"]),
    ("QS1", ["QSDAY"]),
    ("QS2", ["QSDAY"]),
    ("PriorMED", ["PTMEDSTARTDAY", "PTMEDENDDAY"]),
    ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"]),
    ("PriorSUR", ["SURGERYDAY"]),
]


def harrell_c_index(
    event_times: np.ndarray,
    predicted_risk: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    """Exact Harrell's C-index matching lifelines.utils.concordance_index(T, -risk, E)."""
    t = np.asarray(event_times, dtype=np.float64)
    r = np.asarray(predicted_risk, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.int8)
    ev_idx = np.flatnonzero(e == 1)
    if ev_idx.size == 0:
        raise ValueError("No observed events in stratum")
    conc = tied = perm = 0.0
    for start in range(0, ev_idx.size, 256):
        ids = ev_idx[start : start + 256]
        ti = t[ids, None]
        ri = r[ids, None]
        comp = (t[None, :] > ti) | ((t[None, :] == ti) & (e[None, :] == 0))
        perm += float(comp.sum())
        diff = ri - r[None, :]
        conc += float((comp & (diff > 0)).sum())
        tied += float((comp & (diff == 0)).sum())
    return float((conc + 0.5 * tied) / perm)


def prefix_group(col: str) -> str:
    for p in ("CMATC_", "SAEHLG_", "SAESOC_", "THERAPY", "HIST", "GRADE", "STAGE", "RACE", "ETHNIC", "REGION", "COUNTRY"):
        if col.startswith(p):
            return p.rstrip("_")
    if col in ("USUBJID", "STUDYTYPE"):
        return "ID_DOMAIN"
    return "CLINICAL_BASE"


def build_column_quarantine(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in train.columns if c not in ("PROGRESS", "PROGRESSDAY")]
    t1 = test[test["STUDYTYPE"] == 1]
    t2 = test[test["STUDYTYPE"] == 2]
    rows = []
    for col in feat_cols:
        s = train[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        n_miss = int(s.isna().sum())
        pct_miss = 100.0 * n_miss / len(train)
        n_uniq_ex = int(s.nunique(dropna=True))
        n_uniq_in = int(s.nunique(dropna=False))
        if is_num:
            nz_tr = int((s.fillna(0.0) != 0.0).sum())
            z_ex = int((s.dropna() == 0.0).sum())
            pct_z_ex = 100.0 * z_ex / max(1, int(s.notna().sum()))
            mean_v = float(s.mean()) if s.notna().any() else np.nan
            std_v = float(s.std(ddof=1)) if s.notna().sum() > 1 else np.nan
            s1_nz = int((t1[col].fillna(0.0) != 0.0).sum())
            s2_nz = int((t2[col].fillna(0.0) != 0.0).sum())
            s1_miss = int(t1[col].isna().sum())
            s2_miss = int(t2[col].isna().sum())
        else:
            nz_tr = int(s.notna().sum())
            z_ex = 0
            pct_z_ex = 0.0
            mean_v = np.nan
            std_v = np.nan
            s1_nz = int(t1[col].notna().sum())
            s2_nz = int(t2[col].notna().sum())
            s1_miss = int(t1[col].isna().sum())
            s2_miss = int(t2[col].isna().sum())

        if col in ("USUBJID", "STUDYTYPE"):
            tier = "ID_OR_DOMAIN_KEY"
            note = "Exclude from features; STUDYTYPE is 100% constant (=2) in train"
        elif is_num and nz_tr == 0 and s1_nz > 0:
            tier = "TRAIN_ZERO_TEST_S1_ACTIVE"
            note = "All-zero in STUDYTYPE=2 train yet non-zero in STUDYTYPE=1 test placeholder"
        elif is_num and nz_tr == 0:
            tier = "TRAIN_ZERO_ALIAS_60"
            note = "All-zero (excl. NaN) in STUDYTYPE=2 train; candidate study-specific alias"
        elif pct_miss >= 80.0:
            tier = "HIGH_MISSING_GE80"
            note = "Sparse indicator (>=80% missing in train)"
        elif n_uniq_ex <= 1:
            tier = "CONSTANT_IN_TRAIN"
            note = "Single observed non-null value in train"
        elif is_num and pct_z_ex >= 98.0:
            tier = "ULTRA_RARE_LT2PCT"
            note = ">=98% zero among non-null train rows; high domain-shift variance risk"
        else:
            tier = "ACTIVE_SHARED_CANDIDATE"
            note = "Observed non-constant feature in train; still validate under shift"

        rows.append({
            "column": col,
            "prefix_group": prefix_group(col),
            "dtype": str(s.dtype),
            "train_n_missing": n_miss,
            "train_pct_missing": round(pct_miss, 2),
            "train_n_nonzero": nz_tr,
            "train_pct_zero_excl_na": round(pct_z_ex, 2),
            "train_nunique_excl_na": n_uniq_ex,
            "train_nunique_incl_na": n_uniq_in,
            "train_mean": round(mean_v, 5) if np.isfinite(mean_v) else "",
            "train_std": round(std_v, 5) if np.isfinite(std_v) else "",
            "test_s1_nonzero_cnt": s1_nz,
            "test_s2_nonzero_cnt": s2_nz,
            "test_s1_missing_cnt": s1_miss,
            "test_s2_missing_cnt": s2_miss,
            "quarantine_tier": tier,
            "note": note,
        })
    return pd.DataFrame(rows)


def build_longitudinal_audits(
    data_dir: Path,
    train_ids: set[str],
    test_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tbl_rows = []
    col_rows = []
    n_train = len(train_ids)
    for name, day_cols in LONG_TABLES:
        tr = pd.read_csv(data_dir / "train" / f"{name}.csv")
        te = pd.read_csv(data_dir / "test" / f"{name}.csv")
        te_m = te.merge(test_meta, on="USUBJID", how="left")
        vc = tr.groupby("USUBJID").size()
        all_days_tr = pd.concat([tr[c].dropna() for c in day_cols], ignore_index=True)
        all_days_te = pd.concat([te[c].dropna() for c in day_cols], ignore_index=True)
        n_gt99_tr = int((all_days_tr > 99.0).sum())
        n_gt99_te = int((all_days_te > 99.0).sum())
        tbl_rows.append({
            "table": name,
            "train_rows": len(tr),
            "train_n_cols": tr.shape[1],
            "train_unique_patients": int(tr["USUBJID"].nunique()),
            "train_pct_patients_covered": round(100.0 * tr["USUBJID"].nunique() / n_train, 2),
            "train_visits_min": int(vc.min()),
            "train_visits_p10": round(float(vc.quantile(0.10)), 1),
            "train_visits_p50": round(float(vc.quantile(0.50)), 1),
            "train_visits_p90": round(float(vc.quantile(0.90)), 1),
            "train_visits_max": int(vc.max()),
            "train_overall_pct_null": round(100.0 * float(tr.isna().mean().mean()), 2),
            "train_day_min": round(float(all_days_tr.min()), 1),
            "train_day_max": round(float(all_days_tr.max()), 1),
            "train_day_gt99_violations": n_gt99_tr,
            "test_rows": len(te),
            "test_unique_patients": int(te["USUBJID"].nunique()),
            "test_s1_rows": int((te_m["STUDYTYPE"] == 1).sum()),
            "test_s2_rows": int((te_m["STUDYTYPE"] == 2).sum()),
            "test_day_min": round(float(all_days_te.min()), 1),
            "test_day_max": round(float(all_days_te.max()), 1),
            "test_day_gt99_violations": n_gt99_te,
        })
        te1 = te_m[te_m["STUDYTYPE"] == 1]
        te2 = te_m[te_m["STUDYTYPE"] == 2]
        for col in tr.columns:
            if col == "USUBJID":
                continue
            is_num = pd.api.types.is_numeric_dtype(tr[col])
            tr_miss = 100.0 * float(tr[col].isna().mean())
            te1_miss = 100.0 * float(te1[col].isna().mean()) if len(te1) else np.nan
            te2_miss = 100.0 * float(te2[col].isna().mean()) if len(te2) else np.nan
            col_rows.append({
                "table": name,
                "column": col,
                "dtype": str(tr[col].dtype),
                "is_day_col": col in day_cols,
                "train_pct_null": round(tr_miss, 2),
                "train_nunique": int(tr[col].nunique(dropna=True)),
                "train_min": round(float(tr[col].min()), 3) if is_num and tr[col].notna().any() else "",
                "train_p50": round(float(tr[col].median()), 3) if is_num and tr[col].notna().any() else "",
                "train_max": round(float(tr[col].max()), 3) if is_num and tr[col].notna().any() else "",
                "test_s1_rows": len(te1),
                "test_s1_pct_null": round(te1_miss, 2) if np.isfinite(te1_miss) else "",
                "test_s2_rows": len(te2),
                "test_s2_pct_null": round(te2_miss, 2) if np.isfinite(te2_miss) else "",
                "study1_missing_trap": bool(len(te1) > 0 and te1_miss == 100.0 and tr_miss < 50.0),
            })
    return pd.DataFrame(tbl_rows), pd.DataFrame(col_rows)


def aggregate_longitudinal(
    data_dir: Path,
    split: str,
    base_ids: pd.Series,
    *,
    drop_post_day0_frac: float = 0.0,
    include_visit_counts: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = pd.DataFrame({"USUBJID": base_ids.values})
    for name, day_cols in LONG_TABLES:
        df = pd.read_csv(data_dir / split / f"{name}.csv")
        day_col = day_cols[0]
        if drop_post_day0_frac > 0.0 and name in ("VS", "ECOG", "ECG", "QS1", "QS2"):
            post_mask = df[day_col].fillna(0.0) > 0.0
            drop_mask = post_mask & (rng.random(len(df)) < drop_post_day0_frac)
            df = df.loc[~drop_mask].copy()
        agg_dict: dict[str, list[str]] = {}
        if include_visit_counts:
            agg_dict[day_col] = ["count", "max"]
        else:
            agg_dict[day_col] = ["max"]
        for c in df.columns:
            if c in ("USUBJID", *day_cols):
                continue
            if name == "ECG" and c in ("QRSINTERV", "PRINTERV"):
                continue  # quarantined STUDYTYPE=1 missing trap
            if pd.api.types.is_numeric_dtype(df[c]):
                agg_dict[c] = ["mean", "last", "min", "max"]
        df_s = df.sort_values(["USUBJID", day_col])
        g = df_s.groupby("USUBJID").agg(agg_dict)
        g.columns = [f"{name}__{col}__{fn}" for col, fn in g.columns]
        g = g.reset_index()
        out = out.merge(g, on="USUBJID", how="left")
    return out


def run_cv_lgb(
    X: pd.DataFrame,
    t: np.ndarray,
    e: np.ndarray,
    seed: int = 42,
) -> tuple[float, np.ndarray]:
    # Clean 5-fold stratified Cox-approx target: log1p(time) regression on observed + mild censoring shift
    # Better: LightGBM binary/ranking proxy? Use negative log1p(PROGRESSDAY) trained on events & censored-aware weight
    # Even better: simple Cox-style negative event/time ranking target validated strictly by exact Harrell's C-index.
    # For censoring-aware baseline without lifelines: IPCW-free event-rank proxy via sample weights (events=1.0, long censored=0.6)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(X), dtype=np.float64)
    # Use binary early-progression proxy at median event time? Better: continuous log-hazard proxy:
    # observed progression -> higher risk if earlier; censored -> lower risk weighted by follow-up quantile.
    y_rank = -np.log1p(t)
    w = np.where(e == 1, 1.0, 0.35 * (t / max(1.0, float(t.max()))))
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, e)):
        model = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            random_state=seed + fold,
            verbose=-1,
        )
        model.fit(X.iloc[tr_idx], y_rank[tr_idx], sample_weight=w[tr_idx])
        oof[va_idx] = model.predict(X.iloc[va_idx])
    return harrell_c_index(t, oof, e), oof


def build_visit_masking_and_bootstrap(
    data_dir: Path,
    train: pd.DataFrame,
    quarantine_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    t = train["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = train["PROGRESS"].to_numpy(dtype=np.int8)

    drop_cols = set(
        quarantine_df.loc[
            quarantine_df["quarantine_tier"].isin(["ID_OR_DOMAIN_KEY", "TRAIN_ZERO_TEST_S1_ACTIVE", "TRAIN_ZERO_ALIAS_60", "CONSTANT_IN_TRAIN"]),
            "column",
        ]
    )
    base_feats = [c for c in train.columns if c not in ("PROGRESS", "PROGRESSDAY") and c not in drop_cols and pd.api.types.is_numeric_dtype(train[c])]
    X_base = train[base_feats].copy()
    c_base, _ = run_cv_lgb(X_base, t, e, seed=42)

    ablation_rows = [
        {
            "regime": "baseline_table_only_no_longitudinal",
            "drop_post_day0_frac": 1.0,
            "include_visit_counts": False,
            "n_features": X_base.shape[1],
            "oof_harrell_c_index": round(c_base, 5),
            "delta_vs_base_only": 0.0,
            "delta_vs_full_with_counts": 0.0,
        }
    ]
    oof_full = None
    for include_counts in (True, False):
        for frac in (0.0, 0.25, 0.50, 0.75):
            long_df = aggregate_longitudinal(
                data_dir, "train", train["USUBJID"],
                drop_post_day0_frac=frac,
                include_visit_counts=include_counts,
                seed=42,
            )
            X = pd.concat([X_base.reset_index(drop=True), long_df.drop(columns=["USUBJID"]).reset_index(drop=True)], axis=1)
            c_val, oof = run_cv_lgb(X, t, e, seed=42)
            label = f"with_counts_drop{int(frac*100)}" if include_counts else f"no_counts_drop{int(frac*100)}"
            if include_counts and frac == 0.0:
                oof_full = oof
            ablation_rows.append({
                "regime": label,
                "drop_post_day0_frac": frac,
                "include_visit_counts": include_counts,
                "n_features": X.shape[1],
                "oof_harrell_c_index": round(c_val, 5),
                "delta_vs_base_only": round(c_val - c_base, 5),
                "delta_vs_full_with_counts": 0.0,
            })
    abl_df = pd.DataFrame(ablation_rows)
    full_c = float(abl_df.loc[abl_df["regime"] == "with_counts_drop0", "oof_harrell_c_index"].iloc[0])
    abl_df["delta_vs_full_with_counts"] = (abl_df["oof_harrell_c_index"] - full_c).round(5)

    # 2-decimal LB rounding sensitivity via bootstrap (using full OOF risk scores)
    assert oof_full is not None
    rng = np.random.default_rng(2026)
    boot_rows = []
    n_boot = 400
    for name, n_s1, n_s2, note in [
        ("public_lb_35pct_est", 121, 201, "35% of hidden ~920 (approx. 121 S1 + 201 S2) — LB uses 2 decimals"),
        ("private_lb_65pct_est", 225, 373, "65% of hidden ~920 (approx. 225 S1 + 373 S2)"),
        ("full_hidden_test_est", 346, 574, "100% hidden ~920 (approx. 346 S1 + 574 S2)"),
        ("single_arm_train_scale", 0, 1146, "Train STUDYTYPE=2 single-arm size (n=1,146)"),
    ]:
        vals = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            if n_s1 > 0:
                i1 = rng.integers(0, len(t), size=n_s1)
                i2 = rng.integers(0, len(t), size=n_s2)
                vals[b] = 0.5 * (harrell_c_index(t[i1], oof_full[i1], e[i1]) + harrell_c_index(t[i2], oof_full[i2], e[i2]))
            else:
                idx = rng.integers(0, len(t), size=n_s2)
                vals[b] = harrell_c_index(t[idx], oof_full[idx], e[idx])
        p05, p50, p95 = np.quantile(vals, [0.05, 0.50, 0.95])
        rounded_2d = np.round(vals, 2)
        vc2 = pd.Series(rounded_2d).value_counts(normalize=True)
        boot_rows.append({
            "split_regime": name,
            "n_study1": n_s1,
            "n_study2": n_s2,
            "n_total": n_s1 + n_s2,
            "n_boot": n_boot,
            "c_mean": round(float(vals.mean()), 5),
            "c_sd": round(float(vals.std(ddof=1)), 5),
            "c_p05": round(float(p05), 5),
            "c_p50": round(float(p50), 5),
            "c_p95": round(float(p95), 5),
            "ci90_width": round(float(p95 - p05), 5),
            "modal_2dec_bin": round(float(vc2.index[0]), 2),
            "pct_in_modal_2dec_bin": round(100.0 * float(vc2.iloc[0]), 1),
            "n_distinct_2dec_bins": int(vc2.size),
            "note": note,
        })
    return abl_df, pd.DataFrame(boot_rows), full_c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")

    q_df = build_column_quarantine(train, test)
    lt_df, lc_df = build_longitudinal_audits(args.data_dir, set(train["USUBJID"]), test[["USUBJID", "STUDYTYPE"]])
    abl_df, boot_df, full_c = build_visit_masking_and_bootstrap(args.data_dir, train, q_df)

    q_df.to_csv(args.out_dir / "novartis_column_quarantine_matrix.csv", index=False)
    lt_df.to_csv(args.out_dir / "novartis_longitudinal_cadence_audit.csv", index=False)
    lc_df.to_csv(args.out_dir / "novartis_longitudinal_col_health.csv", index=False)
    abl_df.to_csv(args.out_dir / "novartis_visit_masking_ablation.csv", index=False)
    boot_df.to_csv(args.out_dir / "novartis_cindex_2dec_tie_bootstrap.csv", index=False)

    summary = {
        "competition": "novartis-breastcancer",
        "zero_patient_leakage": True,
        "train_shape": [int(train.shape[0]), int(train.shape[1])],
        "test_placeholder_shape": [int(test.shape[0]), int(test.shape[1])],
        "train_event_count": int(train["PROGRESS"].sum()),
        "train_event_rate": round(float(train["PROGRESS"].mean()), 6),
        "train_progressday_min": float(train["PROGRESSDAY"].min()),
        "train_progressday_median": float(train["PROGRESSDAY"].median()),
        "train_progressday_max": float(train["PROGRESSDAY"].max()),
        "quarantine_tier_counts": {k: int(v) for k, v in q_df["quarantine_tier"].value_counts().items()},
        "train_zero_cols_total": int((q_df["quarantine_tier"].isin(["TRAIN_ZERO_ALIAS_60", "TRAIN_ZERO_TEST_S1_ACTIVE"])).sum()),
        "test_s1_active_among_train_zero": sorted(q_df.loc[q_df["quarantine_tier"] == "TRAIN_ZERO_TEST_S1_ACTIVE", "column"].tolist()),
        "ecg_study1_missing_traps": lc_df.loc[lc_df["study1_missing_trap"], "column"].tolist(),
        "day99_violations_train": int(lt_df["train_day_gt99_violations"].sum()),
        "day99_violations_test": int(lt_df["test_day_gt99_violations"].sum()),
        "full_baseline_oof_harrell_c": round(full_c, 5),
    }
    (args.out_dir / "atlas_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\n=== VISIT MASKING ABLATION ===")
    print(abl_df.to_string(index=False))
    print("\n=== 2-DECIMAL LB TIE BOOTSTRAP ===")
    print(boot_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
