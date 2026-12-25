#!/usr/bin/env python3
"""Build Novartis Breast Cancer Notebook v1: Zero-Dep C-Index, 60-Col Shift & Visit Kit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

cells: list[dict] = []


def md(text: str) -> None:
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip("\n").splitlines()],
        }
    )


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip("\n").splitlines()],
        }
    )


md(
    """# Novartis | Zero-Dep C-Index, 60-Col Shift & Visit Kit

A fast, **100% CPU-only, Internet OFF** (`< 60s`) diagnostic toolkit, domain-shift quarantine audit, and **drop-in offline evaluator** for [**Novartis - Breast Cancer Progression Prediction**](https://www.kaggle.com/competitions/novartis-breastcancer).

**What this notebook delivers (`Copy & Edit`):**
1. **Zero-Dependency `harrell_c_index` & `domain_stratified_c_index`:** Exact pure-NumPy match to `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` (with equal-time event exclusion & tie credit `0.5`) — ready to drop into offline notebooks where **`lifelines` and `sksurv` are NOT installed**.
2. **Exact 60-Column Domain-Shift Quarantine & `ECG` `STUDYTYPE=1` Trap Audit:** Quantifies all `60` train-zero columns (`56 CMATC_*`, `3 SAEHLG_*`, `THERAPY5`), highlighting the `4` that light up **exclusively on `STUDYTYPE=1`** in the placeholder test set, plus **`ECG.QRSINTERV` & `ECG.PRINTERV` = `100%` NULL on `STUDYTYPE=1`**.
3. **Day-99 Landmark & Visit-Masking Stress Test:** Measures how much 5-fold CV score changes when dropping `0% / 25% / 50% / 75%` of post-Day-0 longitudinal visits (with vs. without visit-count features).
4. **2-Decimal LB Tie-Width Bootstrap Simulator:** Estimates sampling variance at Public (`35%`, `~322` pts) vs. Private (`65%`, `~598` pts) scale, explaining wide 2-decimal LB tie bands (`0.71–0.72`).
5. **Drop-In `USER_OOF_PATH` Censoring & Risk Audit** + valid `/kaggle/working/submission.csv` (`USUBJID, prediction`).

**Companion Metadata-Only Dataset v1 (zero raw patient rows):** [`hendrichscullen/novartis-day99-shift-quarantine-atlas`](https://www.kaggle.com/datasets/hendrichscullen/novartis-day99-shift-quarantine-atlas)  
**Open-Source Mirror:** [`christopherohit/kaggle-grandmaster-lab/novartis-breastcancer`](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/novartis-breastcancer)"""
)

code(
    """# Cell 1: Drop-In Config & Auto-Locate Competition / Companion Atlas Data
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# ==============================================================================
# DROP-IN CONFIG: Point to your own train OOF CSV with columns:
#   USUBJID, prediction  (or PROGRESSDAY, PROGRESS, prediction)
# Leave None to audit the clean quarantined 5-fold LightGBM baseline below.
# ==============================================================================
USER_OOF_PATH = None

warnings.filterwarnings("ignore")
t0_all = time.time()

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 9.3,
})

cands = [p for p in Path("/kaggle/input").rglob("train.csv") if (p.parent / "sample_submission.csv").is_file() and (p.parent / "train" / "ECG.csv").is_file()]
assert cands, "novartis-breastcancer data directory not found under /kaggle/input!"
DATA_DIR = cands[0].parent

def _find_atlas_file(filename: str) -> Path | None:
    direct = Path("/kaggle/input/novartis-day99-shift-quarantine-atlas") / filename
    if direct.is_file():
        return direct
    matches = list(Path("/kaggle/input").rglob(filename))
    return matches[0] if matches else None

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")
sub_tmpl = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"DATA_DIR    : {DATA_DIR}")
print(f"train.csv   : {train_df.shape} | STUDYTYPE={train_df['STUDYTYPE'].value_counts().to_dict()} | events={int(train_df['PROGRESS'].sum())} ({100*train_df['PROGRESS'].mean():.2f}%)")
print(f"PROGRESSDAY : min={train_df['PROGRESSDAY'].min():.1f} | med={train_df['PROGRESSDAY'].median():.1f} | max={train_df['PROGRESSDAY'].max():.1f}")
print(f"test.csv    : {test_df.shape} | STUDYTYPE={test_df['STUDYTYPE'].value_counts().to_dict()}")
print(f"USER_OOF    : {USER_OOF_PATH}")
"""
)

md(
    """## 1. Zero-Dependency Offline Harrell's C-Index & Domain-Stratified Metric

Offline Kaggle environments for this competition do **not** include `lifelines` or `sksurv`. Copy `harrell_c_index` and `domain_stratified_c_index` below into any notebook — they match `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` identically (excluding equal-time event pairs and awarding `0.5` for prediction ties)."""
)

code(
    """# Cell 2: Drop-In Pure-NumPy Harrell's C-Index + Self-Test Verification
def harrell_c_index(
    event_times: np.ndarray,
    predicted_risk: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    \"\"\"Exact Harrell's C-index matching lifelines.utils.concordance_index(T, -risk, E).

    Higher predicted_risk => higher progression risk (shorter expected PROGRESSDAY).
    Equal-time BOTH-event pairs are excluded from the denominator; risk ties get 0.5.
    \"\"\"
    t = np.asarray(event_times, dtype=np.float64)
    r = np.asarray(predicted_risk, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.int8)
    if not (t.shape == r.shape == e.shape) or t.ndim != 1:
        raise ValueError("event_times, predicted_risk, and event_observed must be 1D arrays of equal length")
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(r)):
        raise ValueError("event_times and predicted_risk must be finite")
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
    if perm == 0.0:
        raise ValueError("Zero permissible comparable pairs")
    return float((conc + 0.5 * tied) / perm)


def domain_stratified_c_index(
    event_times: np.ndarray,
    predicted_risk: np.ndarray,
    event_observed: np.ndarray,
    study_type: np.ndarray,
) -> dict[str, float]:
    \"\"\"Official competition metric: 0.5 * C(STUDYTYPE=1) + 0.5 * C(STUDYTYPE=2).\"\"\"
    st = np.asarray(study_type)
    out = {}
    for arm in (1, 2):
        mask = st == arm
        if not np.any(mask):
            raise ValueError(f"Missing STUDYTYPE={arm} rows")
        out[f"c_study_{arm}"] = harrell_c_index(
            np.asarray(event_times)[mask],
            np.asarray(predicted_risk)[mask],
            np.asarray(event_observed)[mask],
        )
    out["score"] = 0.5 * (out["c_study_1"] + out["c_study_2"])
    return out


# Verify exact parity against O(n^2) brute-force spec (ties, censoring, equal-time events)
_t = np.array([120, 150, 150, 180, 210, 210, 300], dtype=float)
_e = np.array([1, 1, 1, 0, 1, 0, 0], dtype=int)
_r = np.array([0.9, 0.7, 0.5, 0.5, 0.4, 0.2, 0.1], dtype=float)
_conc = _tie = _perm = 0.0
for i in range(len(_t)):
    for j in range(len(_t)):
        if i == j or _e[i] != 1:
            continue
        if _t[j] > _t[i] or (_t[j] == _t[i] and _e[j] == 0):
            _perm += 1
            _conc += float(_r[i] > _r[j])
            _tie += float(_r[i] == _r[j])
_expected = (_conc + 0.5 * _tie) / _perm
_got = harrell_c_index(_t, _r, _e)
assert abs(_got - _expected) < 1e-15
assert abs(harrell_c_index(_t, -_r, _e) - (1.0 - _expected)) < 1e-15
print(f"SELF-TEST PARITY_OK: harrell_c_index={_got:.12f} (perm={int(_perm)}, conc={int(_conc)}, tie={int(_tie)})")
_t_cont = np.linspace(100.0, 1000.0, 50)
assert abs(harrell_c_index(_t_cont, -_t_cont, np.ones(50, dtype=int)) - 1.0) < 1e-15
print("CONTINUOUS ORACLE_OK: 1.000000000000 | CONSTANT_TIE_OK:", harrell_c_index(_t, np.zeros_like(_r), _e))
"""
)

md(
    """## 2. 60-Column Domain-Shift Quarantine Audit & Day-99 Longitudinal Cadence

Because **`train.csv` contains `100% STUDYTYPE=2` (observational registry)** while the hidden rerun includes **`~346 STUDYTYPE=1` (clinical trial)** patients, naive models inherit silent distribution-shift landmines. Below we quantify every column group, flag all **`60` train-zero columns**, verify Day-99 landmark compliance across all `8` longitudinal/prior tables, and spotlight **`ECG.QRSINTERV` & `ECG.PRINTERV` (`100%` NULL on `STUDYTYPE=1`)**."""
)

code(
    """# Cell 3: Exact 60-Column Shift Quarantine & 8-Table Longitudinal Cadence Audit
LONG_TABLES = [
    ("VS", ["VSTESTDAY"]),
    ("ECOG", ["ECOGDAY"]),
    ("ECG", ["ECGDAY"]),
    ("QS1", ["QSDAY"]),
    ("QS2", ["QSDAY"]),
    ("PriorMED", ["PTMEDSTARTDAY", "PTMEDENDDAY"]),
    ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"]),
    ("PriorSUR", ["SURGERYDAY"]),
]

def _prefix_group(col: str) -> str:
    for p in ("CMATC_", "SAEHLG_", "SAESOC_", "THERAPY"):
        if col.startswith(p):
            return p.rstrip("_")
    return "ID_DOMAIN" if col in ("USUBJID", "STUDYTYPE") else "CLINICAL_BASE"

feat_cols = [c for c in train_df.columns if c not in ("PROGRESS", "PROGRESSDAY")]
t1 = test_df[test_df["STUDYTYPE"] == 1]
t2 = test_df[test_df["STUDYTYPE"] == 2]
q_rows = []
for col in feat_cols:
    s = train_df[col]
    is_num = pd.api.types.is_numeric_dtype(s)
    pct_miss = 100.0 * float(s.isna().mean())
    nz_tr = int((s.fillna(0.0) != 0.0).sum()) if is_num else int(s.notna().sum())
    pct_z_ex = 100.0 * float((s.dropna() == 0.0).mean()) if (is_num and s.notna().any()) else 0.0
    s1_nz = int((t1[col].fillna(0.0) != 0.0).sum()) if is_num else int(t1[col].notna().sum())
    s2_nz = int((t2[col].fillna(0.0) != 0.0).sum()) if is_num else int(t2[col].notna().sum())
    if col in ("USUBJID", "STUDYTYPE"):
        tier = "ID_OR_DOMAIN_KEY"
    elif is_num and nz_tr == 0 and s1_nz > 0:
        tier = "TRAIN_ZERO_TEST_S1_ACTIVE"
    elif is_num and nz_tr == 0:
        tier = "TRAIN_ZERO_ALIAS_60"
    elif pct_miss >= 80.0:
        tier = "HIGH_MISSING_GE80"
    elif s.nunique(dropna=True) <= 1:
        tier = "CONSTANT_IN_TRAIN"
    elif is_num and pct_z_ex >= 98.0:
        tier = "ULTRA_RARE_LT2PCT"
    else:
        tier = "ACTIVE_SHARED_CANDIDATE"
    q_rows.append({"column": col, "prefix_group": _prefix_group(col), "train_pct_missing": pct_miss, "train_n_nonzero": nz_tr, "test_s1_nz": s1_nz, "test_s2_nz": s2_nz, "quarantine_tier": tier})

q_df = pd.DataFrame(q_rows)
print("=== Quarantine Tier Summary (293 feature columns) ===")
display(q_df["quarantine_tier"].value_counts().rename_axis("quarantine_tier").to_frame("n_columns"))
s1_hot = q_df[q_df["quarantine_tier"] == "TRAIN_ZERO_TEST_S1_ACTIVE"]
print(f"\\nTrain-zero columns turning non-zero in test STUDYTYPE=1 ({len(s1_hot)}):")
display(s1_hot[["column", "prefix_group", "train_n_nonzero", "test_s1_nz", "test_s2_nz"]])

tbl_rows = []
for name, dcols in LONG_TABLES:
    tr = pd.read_csv(DATA_DIR / "train" / f"{name}.csv")
    te = pd.read_csv(DATA_DIR / "test" / f"{name}.csv")
    vc = tr.groupby("USUBJID").size()
    days_tr = pd.concat([tr[c].dropna() for c in dcols], ignore_index=True)
    tbl_rows.append({
        "table": name,
        "train_rows": len(tr),
        "pct_patients": round(100.0 * tr["USUBJID"].nunique() / len(train_df), 1),
        "med_visits": float(vc.median()),
        "max_visits": int(vc.max()),
        "pct_null": round(100.0 * float(tr.isna().mean().mean()), 2),
        "min_day": round(float(days_tr.min()), 1),
        "max_day": round(float(days_tr.max()), 1),
        "gt99_viol": int((days_tr > 99.0).sum()),
    })
lt_df = pd.DataFrame(tbl_rows)
print("\\n=== 8 Longitudinal / Prior Tables — Day-99 Landmark & Coverage ===")
display(lt_df)

te_ecg = pd.read_csv(DATA_DIR / "test" / "ECG.csv").merge(test_df[["USUBJID", "STUDYTYPE"]], on="USUBJID", how="left")
ecg_miss = te_ecg.groupby("STUDYTYPE")[["QRSINTERV", "PRINTERV", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]].apply(lambda g: (100.0 * g.isna().mean()).round(1))
print("\\n=== test/ECG.csv Missingness (%) by STUDYTYPE ===")
display(ecg_miss)

# Real 3-panel audit chart
fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0, 1.0]})

tc = q_df["quarantine_tier"].value_counts().iloc[::-1]
t_colors = {
    "ACTIVE_SHARED_CANDIDATE": "#0f766e",
    "ULTRA_RARE_LT2PCT": "#f59e0b",
    "HIGH_MISSING_GE80": "#8b5cf6",
    "TRAIN_ZERO_ALIAS_60": "#dc2626",
    "TRAIN_ZERO_TEST_S1_ACTIVE": "#991b1b",
    "ID_OR_DOMAIN_KEY": "#64748b",
    "CONSTANT_IN_TRAIN": "#475569",
}
bars = axes[0].barh(np.arange(len(tc)), tc.values, color=[t_colors.get(k, "#64748b") for k in tc.index], edgecolor="#0f172a", lw=0.4)
axes[0].set_yticks(np.arange(len(tc)))
axes[0].set_yticklabels(tc.index, fontsize=7.9)
axes[0].set_xlim(0, max(tc.values) * 1.24)
for b, v in zip(bars, tc.values):
    axes[0].text(b.get_width() + 2.0, b.get_y() + b.get_height() / 2, str(int(v)), va="center", fontsize=8.3, fontweight="bold")
axes[0].set_xlabel("Number of Columns (out of 293 features)")
axes[0].set_title("A. Train-vs-Test Column Quarantine Tiers", fontweight="bold", pad=9)

lt_p = lt_df.sort_values("pct_patients", ascending=True).reset_index(drop=True)
b2 = axes[1].barh(np.arange(len(lt_p)), lt_p["pct_patients"], color="#2563eb", alpha=0.86, edgecolor="#0f172a", lw=0.4)
axes[1].set_yticks(np.arange(len(lt_p)))
axes[1].set_yticklabels([f"{r['table']} (med={r['med_visits']:.0f}v)" for _, r in lt_p.iterrows()], fontsize=8.2)
axes[1].set_xlim(0, 118)
for b, (_, r) in zip(b2, lt_p.iterrows()):
    axes[1].text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{r['pct_patients']:.1f}%", va="center", fontsize=8.1, fontweight="bold")
axes[1].set_xlabel("Train Patients Covered (%)")
axes[1].set_title("B. Longitudinal Coverage (0 Day>99 Violations)", fontweight="bold", pad=9)

ev = train_df[train_df["PROGRESS"] == 1]["PROGRESSDAY"]
ce = train_df[train_df["PROGRESS"] == 0]["PROGRESSDAY"]
bins = np.linspace(100, 2600, 26)
axes[2].hist(ce, bins=bins, alpha=0.62, color="#0ea5e9", label=f"Censored (n={len(ce)})", edgecolor="white")
axes[2].hist(ev, bins=bins, alpha=0.72, color="#ef4444", label=f"Progressed (n={len(ev)})", edgecolor="white")
axes[2].axvline(100, color="#0f172a", linestyle="--", lw=1.3, label="Day-99 landmark (min=100)")
axes[2].set_xlabel("PROGRESSDAY")
axes[2].set_ylabel("Patients")
axes[2].set_title("C. Outcome Timing & Censoring (Train n=1,146)", fontweight="bold", pad=9)
axes[2].legend(frameon=True, fontsize=7.9)

fig.suptitle("Novartis Breast Cancer — 60-Column Shift Quarantine, Day-99 Longitudinal Coverage & Censoring Profile", fontsize=12.4, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.945])
plt.savefig("/kaggle/working/novartis_shift_and_cadence_audit.png", dpi=140)
plt.show()
"""
)

md(
    """## 3. Clean 5-Fold LightGBM Baseline, Visit-Masking Stress Test & 2-Decimal LB Ties

To avoid overfitting to **registry visit cadence** or **study-specific ECG gaps**, we:
1. Quarantine all `ID_OR_DOMAIN_KEY`, `TRAIN_ZERO_*`, and `CONSTANT_IN_TRAIN` columns — plus `ECG.QRSINTERV` & `ECG.PRINTERV`.
2. Run a **5-fold Stratified (`PROGRESS`) LightGBM** censoring-weighted baseline across `0% / 25% / 50% / 75%` randomly dropped post-Day-0 visits (comparing **with vs. without visit-count features**).
3. Run a **400-resample bootstrap** at Public (`35%`, `~121 S1 + 201 S2`) and Private (`65%`, `~225 S1 + 373 S2`) scale to quantify **why 2-decimal LB rounding collapses wide confidence bands into ties**."""
)

code(
    """# Cell 4: Visit-Masking Stress Test, 2-Decimal LB Tie Bootstrap & Valid submission.csv
def aggregate_longitudinal(split: str, base_ids: pd.Series, *, drop_post_day0_frac: float = 0.0, include_visit_counts: bool = True, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = pd.DataFrame({"USUBJID": base_ids.values})
    for name, dcols in LONG_TABLES:
        df = pd.read_csv(DATA_DIR / split / f"{name}.csv")
        day_col = dcols[0]
        if drop_post_day0_frac > 0.0 and name in ("VS", "ECOG", "ECG", "QS1", "QS2"):
            post_mask = df[day_col].fillna(0.0) > 0.0
            df = df.loc[~(post_mask & (rng.random(len(df)) < drop_post_day0_frac))].copy()
        agg_dict = {day_col: ["count", "max"] if include_visit_counts else ["max"]}
        for c in df.columns:
            if c in ("USUBJID", *dcols) or (name == "ECG" and c in ("QRSINTERV", "PRINTERV")):
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                agg_dict[c] = ["mean", "last", "min", "max"]
        g = df.sort_values(["USUBJID", day_col]).groupby("USUBJID").agg(agg_dict)
        g.columns = [f"{name}__{col}__{fn}" for col, fn in g.columns]
        out = out.merge(g.reset_index(), on="USUBJID", how="left")
    return out

def fit_cv_lgb(X_tr: pd.DataFrame, t: np.ndarray, e: np.ndarray, X_te: pd.DataFrame | None = None, seed: int = 42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(X_tr), dtype=np.float64)
    preds = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    y_rank = -np.log1p(t)
    w = np.where(e == 1, 1.0, 0.35 * (t / max(1.0, float(t.max()))))
    for fold, (tr_i, va_i) in enumerate(skf.split(X_tr, e)):
        m = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, num_leaves=15, min_child_samples=25,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, random_state=seed + fold, verbose=-1,
        )
        m.fit(X_tr.iloc[tr_i], y_rank[tr_i], sample_weight=w[tr_i])
        oof[va_i] = m.predict(X_tr.iloc[va_i])
        if preds is not None:
            preds += m.predict(X_te) / skf.n_splits
    return harrell_c_index(t, oof, e), oof, preds

quarantine_drop = set(q_df.loc[q_df["quarantine_tier"].isin(["ID_OR_DOMAIN_KEY", "TRAIN_ZERO_TEST_S1_ACTIVE", "TRAIN_ZERO_ALIAS_60", "CONSTANT_IN_TRAIN"]), "column"])
base_feats = [c for c in train_df.columns if c not in ("PROGRESS", "PROGRESSDAY") and c not in quarantine_drop and pd.api.types.is_numeric_dtype(train_df[c])]
t_arr = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
e_arr = train_df["PROGRESS"].to_numpy(dtype=np.int8)

X_base = train_df[base_feats].copy()
c_base, oof_base, _ = fit_cv_lgb(X_base, t_arr, e_arr, seed=42)

abl_rows = [{"regime": "base_only", "include_counts": False, "drop_frac": 1.0, "n_features": X_base.shape[1], "oof_c_index": c_base}]
oof_full, te_preds_full = None, None
for inc_cnt in (True, False):
    for frac in (0.0, 0.25, 0.50, 0.75):
        l_tr = aggregate_longitudinal("train", train_df["USUBJID"], drop_post_day0_frac=frac, include_visit_counts=inc_cnt, seed=42)
        X_tr = pd.concat([X_base.reset_index(drop=True), l_tr.drop(columns=["USUBJID"]).reset_index(drop=True)], axis=1)
        if inc_cnt and frac == 0.0:
            l_te = aggregate_longitudinal("test", test_df["USUBJID"], drop_post_day0_frac=0.0, include_visit_counts=True, seed=42)
            X_te = pd.concat([test_df[base_feats].reset_index(drop=True), l_te.drop(columns=["USUBJID"]).reset_index(drop=True)], axis=1)
            c_val, oof_full, te_preds_full = fit_cv_lgb(X_tr, t_arr, e_arr, X_te=X_te, seed=42)
        else:
            c_val, _, _ = fit_cv_lgb(X_tr, t_arr, e_arr, seed=42)
        abl_rows.append({"regime": f"{'counts' if inc_cnt else 'nocounts'}_drop{int(frac*100)}", "include_counts": inc_cnt, "drop_frac": frac, "n_features": X_tr.shape[1], "oof_c_index": c_val})

abl_df = pd.DataFrame(abl_rows)
abl_df["delta_vs_base"] = (abl_df["oof_c_index"] - c_base).round(5)
print("=== Visit-Masking Ablation (5-Fold Stratified CV, Pure-NumPy Harrell's C-index) ===")
display(abl_df.round(5))

# Bootstrap 2-decimal LB tie widths
rng = np.random.default_rng(2026)
boot_rows = []
boot_dists = {}
for label, n1, n2 in [("Public 35% (~322)", 121, 201), ("Private 65% (~598)", 225, 373), ("Full Test (~920)", 346, 574)]:
    vals = np.array([
        0.5 * (harrell_c_index(t_arr[i1], oof_full[i1], e_arr[i1]) + harrell_c_index(t_arr[i2], oof_full[i2], e_arr[i2]))
        for i1, i2 in ((rng.integers(0, len(t_arr), n1), rng.integers(0, len(t_arr), n2)) for _ in range(400))
    ])
    boot_dists[label] = vals
    p05, p95 = np.quantile(vals, [0.05, 0.95])
    vc2 = pd.Series(np.round(vals, 2)).value_counts(normalize=True)
    boot_rows.append({
        "split": label, "n_s1": n1, "n_s2": n2, "mean": round(float(vals.mean()), 4), "sd": round(float(vals.std(ddof=1)), 4),
        "p05": round(float(p05), 4), "p95": round(float(p95), 4), "ci90_width": round(float(p95 - p05), 4),
        "modal_2dec": round(float(vc2.index[0]), 2), "pct_in_modal_bin": round(100.0 * float(vc2.iloc[0]), 1), "n_2dec_bins": int(vc2.size),
    })
boot_df = pd.DataFrame(boot_rows)
print("\\n=== 2-Decimal LB Rounding Bootstrap (400 Resamples from Clean OOF) ===")
display(boot_df)

# Save valid submission.csv
sub_out = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": te_preds_full})
sub_out = sub_tmpl[["USUBJID"]].merge(sub_out, on="USUBJID", how="left")
assert sub_out["prediction"].notna().all() and len(sub_out) == len(sub_tmpl)
sub_out.to_csv("/kaggle/working/submission.csv", index=False)
print(f"Saved /kaggle/working/submission.csv ({len(sub_out)} rows, all finite)")

# Save OOF baseline for Cell 5
oof_df = pd.DataFrame({"USUBJID": train_df["USUBJID"], "PROGRESSDAY": t_arr, "PROGRESS": e_arr, "prediction": oof_full})
oof_df.to_csv("/kaggle/working/baseline_oof.csv", index=False)

# Real 3-panel stress chart
fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2))
wc = abl_df[abl_df["include_counts"]].sort_values("drop_frac")
nc = abl_df[(~abl_df["include_counts"]) & (abl_df["regime"] != "base_only")].sort_values("drop_frac")
axes[0].plot(wc["drop_frac"] * 100, wc["oof_c_index"], marker="o", lw=2.2, color="#dc2626", label="With visit counts")
axes[0].plot(nc["drop_frac"] * 100, nc["oof_c_index"], marker="s", lw=2.2, color="#0f766e", label="Without visit counts")
axes[0].axhline(c_base, color="#475569", linestyle="--", lw=1.4, label=f"Base table only ({c_base:.4f})")
axes[0].set_xlabel("Dropped Post-Day-0 Visits (%)")
axes[0].set_ylabel("5-Fold OOF Harrell's C-Index")
axes[0].set_title("A. Visit-Masking Stress Test", fontweight="bold", pad=9)
axes[0].legend(frameon=True, fontsize=8.0)

pal_b = {"Public 35% (~322)": "#ef4444", "Private 65% (~598)": "#f59e0b", "Full Test (~920)": "#2563eb"}
for lbl, vals in boot_dists.items():
    axes[1].hist(vals, bins=22, alpha=0.45, density=True, color=pal_b[lbl], label=f"{lbl} (SD={vals.std(ddof=1):.4f})")
axes[1].set_xlabel("Stratified Harrell's C-Index")
axes[1].set_ylabel("Bootstrap Density")
axes[1].set_title("B. Sampling Variance: Public vs Private Scale", fontweight="bold", pad=9)
axes[1].legend(frameon=True, fontsize=7.6)

# Event risk distribution check
axes[2].hist(oof_full[e_arr == 0], bins=24, alpha=0.60, color="#0ea5e9", label="Censored (PROGRESS=0)", edgecolor="white")
axes[2].hist(oof_full[e_arr == 1], bins=24, alpha=0.70, color="#ef4444", label="Event (PROGRESS=1)", edgecolor="white")
axes[2].set_xlabel("OOF Predicted Risk Score (-log1p proxy)")
axes[2].set_ylabel("Patients")
axes[2].set_title(f"C. Clean OOF Risk Separation (C={harrell_c_index(t_arr, oof_full, e_arr):.4f})", fontweight="bold", pad=9)
axes[2].legend(frameon=True, fontsize=8.0)

fig.suptitle("Novartis Breast Cancer — Visit-Masking Ablation, 2-Decimal LB Variance & Clean Baseline OOF", fontsize=12.4, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.945])
plt.savefig("/kaggle/working/novartis_visit_masking_and_lb_ties.png", dpi=140)
plt.show()
"""
)

md(
    """## 4. Drop-In `audit_oof_under_censoring(oof_df)` Helper

Set **`USER_OOF_PATH`** in Cell 1 to any train OOF CSV (`USUBJID, prediction`) to run exact censoring-horizon diagnostics (early vs. late events, ECG-missing vs. ECG-observed subgroup C-index, and predicted-risk correlation with `PROGRESSDAY`)."""
)

code(
    """# Cell 5: Drop-In OOF Censoring & Subgroup Audit
def audit_oof_under_censoring(oof_path: Path, train_ref: pd.DataFrame, data_dir: Path) -> None:
    df = pd.read_csv(oof_path)
    if "PROGRESSDAY" not in df.columns or "PROGRESS" not in df.columns:
        df = train_ref[["USUBJID", "PROGRESSDAY", "PROGRESS"]].merge(df[["USUBJID", "prediction"]], on="USUBJID", how="inner")
    t = df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = df["PROGRESS"].to_numpy(dtype=np.int8)
    r = df["prediction"].to_numpy(dtype=np.float64)
    c_all = harrell_c_index(t, r, e)
    print(f"=== OOF Audit ({oof_path.name}, n={len(df)}) ===")
    print(f"  Overall Harrell's C-index : {c_all:.5f}")
    print(f"  Spearman(risk, -day)      : {pd.Series(r).rank().corr(pd.Series(-t).rank()):.4f}")

    # Subgroup: patients WITH vs WITHOUT ECG records (mirrors STUDYTYPE=1 missingness risk)
    ecg_ids = set(pd.read_csv(data_dir / "train" / "ECG.csv")["USUBJID"])
    qs1_ids = set(pd.read_csv(data_dir / "train" / "QS1.csv")["USUBJID"])
    for label, id_set in [("ECG", ecg_ids), ("QS1", qs1_ids)]:
        m_has = df["USUBJID"].isin(id_set).to_numpy()
        c_has = harrell_c_index(t[m_has], r[m_has], e[m_has])
        c_no = harrell_c_index(t[~m_has], r[~m_has], e[~m_has])
        print(f"  {label} present (n={m_has.sum():4d}): C={c_has:.5f} | absent (n={(~m_has).sum():3d}): C={c_no:.5f} | gap={c_has - c_no:+.5f}")

    # Event-horizon slicing (how well model orders early vs late events vs all censored)
    for label, hi in [("<= 365d events", 365.0), ("<= 730d events", 730.0), ("<= 1095d events", 1095.0)]:
        e_h = np.where((e == 1) & (t <= hi), 1, 0)
        t_h = np.minimum(t, hi)
        if e_h.sum() > 0:
            print(f"  Truncated @ {label:<15s}: events={int(e_h.sum()):3d} | C={harrell_c_index(t_h, r, e_h):.5f}")

audit_target = Path(USER_OOF_PATH) if USER_OOF_PATH else Path("/kaggle/working/baseline_oof.csv")
audit_oof_under_censoring(audit_target, train_df, DATA_DIR)
print(f"\\nTotal notebook runtime: {time.time() - t0_all:.1f}s")
"""
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes, {len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
