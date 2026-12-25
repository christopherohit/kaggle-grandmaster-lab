#!/usr/bin/env python3
"""Build Santa 2026 Notebook v3: Phase-0 H_rand, 48-Reg Wall, Verifier & Public 123.8k Cross-Check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_ap = argparse.ArgumentParser(description="Build Santa 2026 companion notebook v3.")
_ap.add_argument("--cpp", type=Path, default=Path(__file__).resolve().parent / "santa_baseline.cpp")
_ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "santa_2026_algebraic_anatomy_cpp_solver.ipynb")
_args = _ap.parse_args()
cpp_src = _args.cpp.read_text(encoding="utf-8")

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
    """# Santa 2026 | 5 C++20 Solvers (0 Gain) & Verifier

A fast, **100% CPU-only** (`< 1 min`, zero GPU queue wait, Internet OFF) diagnostic, negative-result postmortem, and **drop-in strict spec verifier + 48-register liveness profiler** for **Santa 2026 — The Elf Calculator**.

**What this notebook delivers (`Copy & Edit`):**
1. **Above-the-Fold Negative-Result Audit (Dataset v2):** Documents why **5 small-cone CPU C++20 engines stalled at `7,196 → 7,196` (`saved = 0` on `0/30` hard/medium puzzles)**, why **`27/30` lock directly at the `48`-register ceiling**, and why **Phase-0 `T1–T5` tests** show the 60-bit half behaves like pseudorandom **`H_rand`** (no planted-divisor / LLL / continued-fraction shortcut).
2. **Compiled C++20 (`g++ -O3 -std=c++20`) Multi-Family Baseline:** Runs all `1,000` scored puzzles in `< 2s`, cutting `sample_submission.csv` from **`1,490,379` → `320,224` (`4.65×` shorter)** and outputting `/kaggle/working/submission.csv`.
3. **Drop-In `verify_and_profile_submission(sub_df, puzzles_df)`:** Set **`USER_SUBMISSION_PATH`** in Cell 1 to **any** competitor `submission.csv` to validate all `1,000` programs (`registers`, `value_limit`, exact division, `<= 4,096` ops, all targets hit) AND profile SSA `peak_live_regs`, shared-hub counts (`out_deg >= 2`), and per-puzzle register headroom!
4. **Read-Only Empirical Cross-Check vs. Public `123,798`-op `best.csv` (New in v3):** Correlates our zero-leakage Atlas (`scored_puzzles_atlas.csv`) against [`ghazarosbarseghyan91/santa-2026-program-pool`](https://www.kaggle.com/datasets/ghazarosbarseghyan91/santa-2026-program-pool) strictly via JSON op-counting (`json.loads` only — **zero** program execution), exposing where the score actually lives (`independent` = `34.8%` of ops from `22.8%` of puzzles, `r_naf = +0.996`) and the `vlim_headroom_bits = 0` penalty (`156.06` mean ops).

**Companion Dataset v2 (Usability `10.00 / 10`, zero solver programs):** [`hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas`](https://www.kaggle.com/datasets/hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas)  
**Open-Source Mirror:** [`christopherohit/kaggle-grandmaster-lab/santa-2026`](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/santa-2026)"""
)

code(
    """# Cell 1: Config (Drop-In Your Own submission.csv Here!) & Auto-Locate Data
import csv
import json
import math
import subprocess
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# DROP-IN CONFIG: Point to your own Santa 2026 submission.csv to run strict
# spec verification + 48-register SSA liveness & shared-hub profiling.
# Leave None to verify & profile the compiled C++20 baseline generated below.
# ==============================================================================
USER_SUBMISSION_PATH = None

warnings.filterwarnings("ignore")
t0_all = time.time()

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 9.5,
})

cands = list(Path("/kaggle/input").rglob("puzzles.csv"))
assert cands, "santa-2026 puzzles.csv not found under /kaggle/input!"
DATA_DIR = cands[0].parent

def _find_dataset_file(filename: str) -> Path | None:
    direct = Path("/kaggle/input/santa-2026-1000-puzzle-algebraic-complexity-atlas") / filename
    if direct.is_file():
        return direct
    matches = list(Path("/kaggle/input").rglob(filename))
    return matches[0] if matches else None

print(f"DATA_DIR             : {DATA_DIR}")
print(f"USER_SUBMISSION_PATH : {USER_SUBMISSION_PATH}")
"""
)

code(
    """# Cell 2: Above-the-Fold Phase-0 T1-T5 H_rand Audit & 30-Puzzle 48-Register Wall Postmortem
p_phase0 = _find_dataset_file("santa_2026_phase0_t1_t5_audit.csv")
p_bench = _find_dataset_file("santa_2026_30puzzle_engine_benchmark.csv")

if p_phase0 and p_bench:
    phase0_df = pd.read_csv(p_phase0)
    bench_df = pd.read_csv(p_bench)
    tot_before = int(bench_df["baseline_ops"].sum())
    tot_after = int(bench_df["after_5engines_ops"].sum())
    tot_saved = int(bench_df["verified_saved_ops"].sum())
    n_wall = int(bench_df["hits_48reg_wall"].sum())
    hard_p0 = phase0_df[phase0_df["max_bits"] >= 60]

    print("=== Santa 2026 Negative-Result Summary (Zero Solver Programs Leaked) ===")
    print(f"  30-puzzle 5-engine benchmark : {tot_before:,} -> {tot_after:,} ops (saved = {tot_saved})")
    print(f"  Puzzles locked at 48-reg wall: {n_wall} / {len(bench_df)}")
    print(f"  27 hard 60-bit Phase-0 audit : T2 hits < 2^36 = {int(hard_p0['t2_hits_4t_lt_2p36'].sum())}, T4 CF hits < 2^32 = {int(hard_p0['t4_cf_cnt_lt_2p32'].sum())}")

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), gridspec_kw={"width_ratios": [1.18, 1.0]})
    bd = bench_df.sort_values(["baseline_peak_live_regs", "baseline_ops"], ascending=[True, True]).reset_index(drop=True)
    y_pos = np.arange(len(bd))
    axes[0].scatter(bd["baseline_peak_live_regs"], y_pos, color="#dc2626", s=46, label="Baseline peak live regs", zorder=4)
    axes[0].scatter(bd["repacked_peak_live_regs"], y_pos, color="#0f766e", s=34, marker="D", label="Repacked peak live regs (0-op)", zorder=5)
    for idx, row in bd.iterrows():
        if row["baseline_peak_live_regs"] != row["repacked_peak_live_regs"]:
            axes[0].plot([row["repacked_peak_live_regs"], row["baseline_peak_live_regs"]], [idx, idx], color="#0f766e", lw=1.8, zorder=3)
    axes[0].axvline(48, color="#7f1d1d", linestyle="--", lw=1.4, label="48-register ceiling")
    axes[0].set_xlim(30, 51)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r['id']} ({int(r['baseline_ops'])})" for _, r in bd.iterrows()], fontsize=7.0)
    axes[0].set_xlabel("Peak Live Registers")
    axes[0].set_title(f"A. 30-Puzzle 5-Engine Benchmark: {tot_before:,} → {tot_after:,} Ops (saved = {tot_saved})", fontweight="bold", pad=10)
    axes[0].text(
        31.0, 24.0,
        f"{n_wall}/30 puzzles locked at\\n48-register ceiling\\n(0-op relief on 3 medium)",
        fontsize=8.3, fontweight="bold", color="#7f1d1d",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "alpha": 0.95},
    )
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.0)

    pd_s = phase0_df.sort_values("max_bits").reset_index(drop=True)
    hard_m = pd_s["max_bits"] >= 60
    axes[1].scatter(pd_s.loc[hard_m, "t2_exp_min_4t_log2"], pd_s.loc[hard_m, "t2_min_4t_log2"], color="#2563eb", s=58, edgecolor="#0f172a", lw=0.5, label=f"60-bit hard ({int(hard_m.sum())})", zorder=4)
    axes[1].scatter(pd_s.loc[~hard_m, "t2_exp_min_4t_log2"], pd_s.loc[~hard_m, "t2_min_4t_log2"], color="#f59e0b", s=66, marker="^", edgecolor="#78350f", lw=0.6, label=f"<60-bit medium ({int((~hard_m).sum())})", zorder=5)
    lo = min(float(pd_s["t2_exp_min_4t_log2"].min()), float(pd_s["t2_min_4t_log2"].min())) - 1.5
    hi = max(float(pd_s["t2_exp_min_4t_log2"].max()), float(pd_s["t2_min_4t_log2"].max())) + 1.5
    axes[1].plot([lo, hi], [lo, hi], color="#475569", linestyle="--", lw=1.2, label="y = x (H_rand expectation)")
    axes[1].set_xlim(lo, hi); axes[1].set_ylim(lo, hi)
    axes[1].set_xlabel("Expected Random H_rand min log2(4-Target MITM)")
    axes[1].set_ylabel("Observed min log2(4-Target MITM)")
    axes[1].set_title("B. Phase-0 T2 Test vs. Random H_rand Expectation", fontweight="bold", pad=10)
    axes[1].text(
        lo + 0.6, hi - 3.6,
        "27 hard 60-bit puzzles:\\n• 0 hits < 2^36 (T2 MITM)\\n• cf_cnt < 2^32 = 0 (T4 CF)\\n• T3 z = −0.849 / +0.584\\n→ Consistent with H_rand",
        fontsize=8.2, fontweight="bold", color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#eff6ff", "edgecolor": "#2563eb", "alpha": 0.95},
    )
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.suptitle("Santa 2026 — Phase-0 T1–T5 Statistical Audit (H_rand) & 48-Register Wall Postmortem", fontsize=12.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig("/kaggle/working/santa_2026_phase0_and_regwall.png", dpi=140)
    plt.show()

    print("\\nTable 1 — 30-Puzzle Benchmark Cohort Summary:")
    display(bench_df.groupby("cohort").agg(
        puzzles=("id", "count"),
        baseline_ops=("baseline_ops", "sum"),
        after_ops=("after_5engines_ops", "sum"),
        saved=("verified_saved_ops", "sum"),
        at_48_wall=("hits_48reg_wall", "sum"),
        mean_headroom_gained=("reg_headroom_gained", "mean"),
    ).round(2))
    print("\\nTable 2 — Medium Cited Puzzles (0-Op Register Headroom Recovery):")
    display(bench_df[bench_df["cohort"] == "medium_cited"].reset_index(drop=True))
    print("\\nTable 3 — Phase-0 T1-T5 Summary by Cohort (60-bit hard vs <60-bit medium):")
    phase0_tbl = phase0_df.assign(cohort=np.where(phase0_df["max_bits"] >= 60, "hard_60b", "medium"))
    display(phase0_tbl.groupby("cohort")[["t2_min_4t_log2", "t2_exp_min_4t_log2", "t2_hits_4t_lt_2p36", "t4_cf_cnt_lt_2p32", "t4_gcd_max_bits", "t5_overall_ops_per_target"]].agg(["count", "mean", "sum"]).round(3))
else:
    print("NOTE: Attach hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas (v2) to display the Phase-0 & 48-reg wall audit.")
"""
)

md(
    """## 1. Exact 64-Bit Algebraic Anatomy & Compiled C++20 Multi-Family Baseline

Next we run Miller-Rabin + Pollard-Rho factorization across all `200` practice + `1,000` scored puzzles, train a 5-fold CV family & lower-bound classifier, and compile a self-contained **C++20 (`g++ -O3`)** baseline solver (`< 2s` for all `1,000 / 1,000` verified puzzles, `4.65×` shorter than `sample_submission.csv`)."""
)

code(
    """# Cell 3: Algebraic Anatomy (1,200 Puzzles), 5-Fold CV Family Predictor & C++20 Baseline Solver
def is_prime(n: int) -> bool:
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p: return True
        if n % p == 0: return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def pollard_rho(n: int) -> int:
    if n % 2 == 0: return 2
    if n % 3 == 0: return 3
    for c in range(1, 20):
        x, y, d = 2, 2, 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            if d == n: break
        if 1 < d < n: return d
    return n

def factorize(n: int):
    if n <= 1: return []
    out = []
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        while n % p == 0:
            out.append(p); n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1: continue
        if is_prime(m): out.append(m); continue
        d = pollard_rho(m)
        if d == m: out.append(m)
        else: stack.append(d); stack.append(m // d)
    out.sort()
    return out

def wnaf_weight(n: int) -> int:
    w = 0
    while n > 0:
        if n & 1:
            n -= (2 - (n & 3)); w += 1
        n >>= 1
    return w

def analyze_puzzle(row, split_name):
    starts = json.loads(row["starting_values"])
    targets = sorted(json.loads(row["targets"]))
    vlim = int(row["value_limit"])
    regs = int(row["registers"])
    n_t = len(targets)
    bits = [t.bit_length() for t in targets]
    nafs = [wnaf_weight(t) for t in targets]
    factors_list = [factorize(t) for t in targets]
    n_smooth_1m = sum(1 for fs in factors_list if fs and fs[-1] <= 1_000_000)
    big_pfs = Counter()
    for fs in factors_list:
        for p in set(fs):
            if p > 100: big_pfs[p] += 1
    frac_share_pf = sum(1 for fs in factors_list if any(big_pfs[p] >= 2 for p in set(fs))) / max(1, n_t)
    pair_cnt = max(1, n_t * (n_t - 1) // 2)
    gcd_gt1e4 = sdiff_1e6 = 0
    adj_bits = []
    for i in range(n_t):
        ti = targets[i]
        if i + 1 < n_t:
            adj_bits.append((targets[i + 1] - ti).bit_length() if targets[i + 1] > ti else 0)
        for j in range(i + 1, n_t):
            tj = targets[j]
            if math.gcd(ti, tj) > 10_000: gcd_gt1e4 += 1
            if tj - ti <= 1_000_000: sdiff_1e6 += 1
    return {
        "id": row["id"], "split": split_name, "n_starts": len(starts), "n_targets": n_t,
        "registers": regs, "vlim_bits": vlim.bit_length(), "max_start": max(starts),
        "min_target_bits": min(bits), "mean_target_bits": sum(bits) / n_t, "max_target_bits": max(bits),
        "mean_naf_weight": sum(nafs) / n_t, "frac_smooth_1m": n_smooth_1m / n_t,
        "mean_n_prime_factors": sum(len(fs) for fs in factors_list) / n_t,
        "mean_max_pf_bits": sum((fs[-1].bit_length() if fs else 0) for fs in factors_list) / n_t,
        "frac_targets_sharing_big_pf": frac_share_pf,
        "frac_pairs_gcd_gt1e4": gcd_gt1e4 / pair_cnt,
        "small_diff_1e6_pairs": sdiff_1e6,
        "min_adj_diff_bits": min(adj_bits) if adj_bits else 0,
        "median_adj_diff_bits": sorted(adj_bits)[len(adj_bits) // 2] if adj_bits else 0,
        "true_family": row.get("family", ""),
        "true_lower_bound": int(row["lower_bound"]) if row.get("lower_bound") else -1,
    }

t0 = time.time()
prac_raw = list(csv.DictReader(open(DATA_DIR / "practice_puzzles.csv")))
scored_raw = list(csv.DictReader(open(DATA_DIR / "puzzles.csv")))
prac_df = pd.DataFrame([analyze_puzzle(r, "practice") for r in prac_raw])
scored_df = pd.DataFrame([analyze_puzzle(r, "scored") for r in scored_raw])
print(f"Factorized 200 practice + 1,000 scored puzzles in {time.time() - t0:.1f}s")

from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict

feat_cols = [
    "n_starts", "n_targets", "vlim_bits", "max_start", "min_target_bits", "mean_target_bits",
    "max_target_bits", "mean_naf_weight", "frac_smooth_1m", "mean_n_prime_factors",
    "mean_max_pf_bits", "frac_targets_sharing_big_pf", "frac_pairs_gcd_gt1e4",
    "small_diff_1e6_pairs", "min_adj_diff_bits", "median_adj_diff_bits",
]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestClassifier(n_estimators=400, max_depth=10, random_state=42, n_jobs=-1)
fam_acc = accuracy_score(prac_df["true_family"], cross_val_predict(rf, prac_df[feat_cols], prac_df["true_family"], cv=skf))
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)
lb_mae = mean_absolute_error(prac_df["true_lower_bound"], cross_val_predict(gbr, prac_df[feat_cols], prac_df["true_lower_bound"], cv=skf))
print(f"5-Fold CV (200 practice): Family Acc = {fam_acc * 100:.1f}% | Lower-Bound MAE = {lb_mae:.2f} steps")

rf.fit(prac_df[feat_cols], prac_df["true_family"])
gbr.fit(prac_df[feat_cols], prac_df["true_lower_bound"])
scored_df["pred_family"] = rf.predict(scored_df[feat_cols])
scored_df["est_lower_bound"] = np.clip(np.round(gbr.predict(scored_df[feat_cols]), 1), 1.0, None)

# Compile & run fast C++20 baseline solver
cpp_code = r'''""" + cpp_src + """'''
Path("/tmp/santa_baseline.cpp").write_text(cpp_code, encoding="utf-8")
subprocess.check_call(["g++", "-O3", "-std=c++20", "/tmp/santa_baseline.cpp", "-o", "/tmp/santa_baseline"])
t1 = time.time()
res = subprocess.run(["/tmp/santa_baseline", str(DATA_DIR / "puzzles.csv"), "/kaggle/working/submission.csv"], capture_output=True, text=True, check=True)
print(res.stdout.strip())
print(f"C++20 solve finished in {time.time() - t1:.2f}s")

PAL = {"multiplicative": "#2563eb", "shared": "#10b981", "mixed": "#f59e0b", "independent": "#ef4444", "tiny": "#8b5cf6"}
fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
for fam, col in PAL.items():
    sub = prac_df[prac_df["true_family"] == fam]
    axes[0].scatter(sub["frac_smooth_1m"], sub["min_adj_diff_bits"], label=f"{fam} ({len(sub)})", color=col, alpha=0.82, s=40, edgecolor="white", lw=0.4)
axes[0].set_title("A. Practice Puzzles (Ground Truth)", fontweight="bold")
axes[0].set_xlabel("Fraction 10^6-Smooth Targets"); axes[0].set_ylabel("Min Adjacent Gap (bits)")
axes[0].legend(frameon=True, fontsize=8.0)

for fam, col in PAL.items():
    sub = scored_df[scored_df["pred_family"] == fam]
    axes[1].scatter(sub["frac_smooth_1m"], sub["min_adj_diff_bits"], label=f"{fam} ({len(sub)})", color=col, alpha=0.55, s=24)
axes[1].set_title(f"B. 1,000 Scored Puzzles (CV = {fam_acc * 100:.1f}%)", fontweight="bold")
axes[1].set_xlabel("Fraction 10^6-Smooth Targets"); axes[1].set_ylabel("Min Adjacent Gap (bits)")
axes[1].legend(frameon=True, fontsize=8.0)

order = ["tiny", "multiplicative", "shared", "mixed", "independent"]
bp = axes[2].boxplot([scored_df[scored_df["pred_family"] == f]["max_target_bits"].values for f in order], patch_artist=True, labels=order, showfliers=False)
for patch, f in zip(bp["boxes"], order):
    patch.set_facecolor(PAL[f]); patch.set_alpha(0.75)
axes[2].set_title("C. Max Target Bits by Family", fontweight="bold")
axes[2].set_ylabel("Max Target Bit-Length"); axes[2].tick_params(axis="x", rotation=20)
plt.suptitle("Santa 2026 — Algebraic Anatomy of All 1,200 Puzzles", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("/kaggle/working/santa_2026_algebraic_anatomy.png", dpi=130)
plt.show()
"""
)

md(
    """## 2. Drop-In Strict Spec Verifier & 48-Register SSA Liveness Profiler

Drop any `submission.csv` path into **`USER_SUBMISSION_PATH`** (Cell 1) to run exact verification (`registers`, `value_limit`, exact division, `<= 4,096` ops, all targets hit) AND measure **SSA `peak_live_regs`**, **`distinct_regs_used`**, and **shared hubs (`out_deg >= 2`)** across all `1,000` puzzles — highlighting exactly which puzzles hit the `48`-register ceiling!"""
)

code(
    """# Cell 4: Reusable Strict Spec Verifier & SSA Liveness / Shared-Hub Profiler
def verify_and_profile_submission(sub_df: pd.DataFrame, puzzles_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    \"\"\"Strictly verify Santa 2026 submission programs and profile SSA register pressure & shared hubs.\"\"\"
    puz_map = {str(r["id"]): r for _, r in puzzles_df.iterrows()}
    rows = []
    valid_cnt = 0
    total_ops = 0

    for _, srow in sub_df.iterrows():
        pid = str(srow["id"])
        if pid not in puz_map:
            rows.append({"id": pid, "valid": False, "error": "unknown_puzzle_id", "ops": -1, "ops_per_target": np.nan, "peak_live_regs": -1, "distinct_regs_used": -1, "n_shared_hubs": -1, "hits_reg_ceiling": False})
            continue
        prow = puz_map[pid]
        starts = [int(x) for x in json.loads(prow["starting_values"])]
        targets = [int(x) for x in json.loads(prow["targets"])]
        vlim = int(prow["value_limit"])
        nreg = int(prow["registers"])
        try:
            prog = json.loads(srow["program"]) if isinstance(srow["program"], str) else list(srow["program"])
        except Exception as exc:
            rows.append({"id": pid, "valid": False, "error": f"bad_json:{exc}", "ops": -1, "ops_per_target": np.nan, "peak_live_regs": -1, "distinct_regs_used": -1, "n_shared_hubs": -1, "hits_reg_ceiling": False})
            continue

        if len(prog) > 4096:
            rows.append({"id": pid, "valid": False, "error": "too_long", "ops": len(prog), "ops_per_target": np.nan, "peak_live_regs": -1, "distinct_regs_used": -1, "n_shared_hubs": -1, "hits_reg_ceiling": False})
            continue

        regs = [0] * nreg
        owners = [-1] * nreg
        need = set(targets)
        for i, val in enumerate(starts):
            if i >= nreg:
                break
            regs[i] = val
            owners[i] = i
            need.discard(val)

        used_regs = set(range(min(len(starts), nreg)))
        uses_count = defaultdict(int)
        last_use = {}
        err = ""
        n_starts = len(starts)
        step_inputs = []

        for s, ins in enumerate(prog):
            if not isinstance(ins, (list, tuple)) or len(ins) != 4:
                err = f"bad_ins_shape@{s}"; break
            op, a, b, dst = ins[0], int(ins[1]), int(ins[2]), int(ins[3])
            if not (0 <= a < nreg and 0 <= b < nreg and 0 <= dst < nreg):
                err = f"bad_reg@{s}"; break
            va, vb = regs[a], regs[b]
            if op == "+":
                val = va + vb
            elif op == "-":
                val = va - vb
            elif op == "*":
                val = va * vb
            elif op == "/":
                if vb == 0 or (va % vb) != 0:
                    err = f"bad_div@{s}"; break
                val = va // vb
            else:
                err = f"bad_op@{s}"; break
            if val < -vlim or val > vlim:
                err = f"overflow@{s}"; break

            oa, ob = owners[a], owners[b]
            step_inputs.append((oa, ob))
            if oa >= 0:
                uses_count[oa] += 1
                last_use[oa] = s
            if ob >= 0 and ob != oa:
                uses_count[ob] += 1
                last_use[ob] = s

            regs[dst] = val
            owners[dst] = n_starts + s
            used_regs.add(a); used_regs.add(b); used_regs.add(dst)
            need.discard(val)

        if not err and need:
            err = f"missing_targets({len(need)})"

        if err:
            rows.append({"id": pid, "valid": False, "error": err, "ops": len(prog), "ops_per_target": round(len(prog) / max(1, len(targets)), 3), "peak_live_regs": -1, "distinct_regs_used": len(used_regs), "n_shared_hubs": -1, "hits_reg_ceiling": False})
            continue

        # Exact SSA liveness along schedule
        alive = {i for i in range(n_starts) if i in last_use}
        peak_live = len(alive)
        for s in range(len(prog)):
            oa, ob = step_inputs[s]
            nid = n_starts + s
            alive.add(nid)
            if len(alive) > peak_live:
                peak_live = len(alive)
            if oa >= 0 and last_use.get(oa, -1) == s:
                alive.discard(oa)
            if ob >= 0 and last_use.get(ob, -1) == s:
                alive.discard(ob)
            if nid not in last_use:
                alive.discard(nid)

        n_hubs = sum(1 for nid in range(n_starts, n_starts + len(prog)) if uses_count.get(nid, 0) >= 2)
        valid_cnt += 1
        total_ops += len(prog)
        rows.append({
            "id": pid,
            "valid": True,
            "error": "",
            "ops": len(prog),
            "ops_per_target": round(len(prog) / max(1, len(targets)), 3),
            "peak_live_regs": peak_live,
            "distinct_regs_used": len(used_regs),
            "n_shared_hubs": n_hubs,
            "hits_reg_ceiling": bool(peak_live >= nreg),
        })

    prof_df = pd.DataFrame(rows)
    summary = {
        "n_puzzles": int(len(prof_df)),
        "valid_count": int(valid_cnt),
        "total_ops": int(total_ops),
        "mean_peak_live_regs": round(float(prof_df.loc[prof_df["valid"], "peak_live_regs"].mean()), 2) if valid_cnt else -1.0,
        "max_peak_live_regs": int(prof_df.loc[prof_df["valid"], "peak_live_regs"].max()) if valid_cnt else -1,
        "puzzles_at_ceiling": int(prof_df.loc[prof_df["valid"], "hits_reg_ceiling"].sum()) if valid_cnt else 0,
        "mean_shared_hubs": round(float(prof_df.loc[prof_df["valid"], "n_shared_hubs"].mean()), 2) if valid_cnt else -1.0,
    }
    return prof_df, summary

target_sub_path = Path(USER_SUBMISSION_PATH) if USER_SUBMISSION_PATH else Path("/kaggle/working/submission.csv")
sub_to_check = pd.read_csv(target_sub_path)
puzzles_df = pd.read_csv(DATA_DIR / "puzzles.csv")
samp_df = pd.read_csv(DATA_DIR / "sample_submission.csv")
sample_total = sum(len(json.loads(p)) for p in samp_df["program"])

t_v = time.time()
prof_df, prof_summary = verify_and_profile_submission(sub_to_check, puzzles_df)
merged = prof_df.merge(scored_df[["id", "pred_family", "est_lower_bound", "max_target_bits"]], on="id", how="left")
merged.to_csv("/kaggle/working/submission_liveness_profile.csv", index=False)

print(f"=== Strict Spec Verifier & Liveness Profile ({target_sub_path.name}) in {time.time() - t_v:.2f}s ===")
print(f"  Valid       : {prof_summary['valid_count']} / {prof_summary['n_puzzles']}")
print(f"  Total ops   : {prof_summary['total_ops']:,} vs sample {sample_total:,} ({sample_total / max(1, prof_summary['total_ops']):.2f}x reduction)")
print(f"  Peak live   : mean={prof_summary['mean_peak_live_regs']} | max={prof_summary['max_peak_live_regs']} | at_ceiling={prof_summary['puzzles_at_ceiling']}")
print(f"  Shared hubs : mean={prof_summary['mean_shared_hubs']} (out_deg >= 2)")

print("\\nPer-Family Headroom & Register Pressure:")
display(merged[merged["valid"]].groupby("pred_family").agg(
    puzzles=("id", "count"),
    total_ops=("ops", "sum"),
    mean_ops=("ops", "mean"),
    mean_est_lb=("est_lower_bound", "mean"),
    mean_peak_live=("peak_live_regs", "mean"),
    mean_shared_hubs=("n_shared_hubs", "mean"),
).round(2).sort_values("total_ops", ascending=False))

print("\\nTop-15 Highest Register-Pressure Puzzles:")
display(merged[merged["valid"]].sort_values(["peak_live_regs", "ops"], ascending=[False, False]).head(15)[
    ["id", "pred_family", "max_target_bits", "ops", "ops_per_target", "peak_live_regs", "distinct_regs_used", "n_shared_hubs", "hits_reg_ceiling"]
].reset_index(drop=True))
print(f"Saved /kaggle/working/submission_liveness_profile.csv | Total runtime: {time.time() - t0_all:.1f}s")
"""
)

md(
    """## 3. Read-Only Empirical Cross-Check vs. Public `santa-2026-program-pool` (`best.csv`)

Here we cross-check our zero-leakage structural Atlas (`scored_puzzles_atlas.csv`) against the public [`ghazarosbarseghyan91/santa-2026-program-pool`](https://www.kaggle.com/datasets/ghazarosbarseghyan91/santa-2026-program-pool) `best.csv` (`123,798` total ops — full credit to `ghazarosbarseghyan91`).

> **Safety & Provenance:** Strictly **read-only** — `best.csv` programs are parsed solely as JSON arrays via `json.loads` to count instruction length and operator frequencies (`+`, `-`, `*`, `/`). **Zero** external program text is ever executed."""
)

code(
    """# Cell 5: Read-Only Statistical Cross-Check vs Public santa-2026-program-pool/best.csv
def _find_pool_best_csv() -> Path | None:
    direct = Path("/kaggle/input/santa-2026-program-pool/best.csv")
    if direct.is_file():
        return direct
    matches = sorted(Path("/kaggle/input").rglob("best.csv"))
    for m in matches:
        if "program-pool" in str(m).lower():
            return m
    return matches[0] if matches else None

p_best = _find_pool_best_csv()
p_atlas = _find_dataset_file("scored_puzzles_atlas.csv")

if p_best and p_atlas:
    best_df = pd.read_csv(p_best)
    atlas_df = pd.read_csv(p_atlas)
    op_counts = Counter()
    best_rows = []
    for _, r in best_df.iterrows():
        prog = json.loads(r["program"])
        for ins in prog:
            op_counts[ins[0]] += 1
        best_rows.append({"id": str(r["id"]), "best_ops": len(prog)})
    bstats = pd.DataFrame(best_rows)
    xc = atlas_df.merge(bstats, on="id", how="inner")
    assert len(xc) > 0, "No overlapping puzzle IDs between Atlas and best.csv!"

    tot_best = int(xc["best_ops"].sum())
    print("=== Read-Only Cross-Check: Atlas v2 vs Public best.csv (JSON-Only, Zero Execution) ===")
    print(f"  Pool file      : {p_best}")
    print(f"  Matched puzzles: {len(xc):,} | Total best_ops: {tot_best:,}")
    print(f"  best_ops stats : mean={xc['best_ops'].mean():.3f} | sd={xc['best_ops'].std(ddof=1):.3f} | med={xc['best_ops'].median():.1f} | min={xc['best_ops'].min()} | max={xc['best_ops'].max()}")
    print(f"  Quantiles      : p10={xc['best_ops'].quantile(0.10):.0f} | p25={xc['best_ops'].quantile(0.25):.0f} | p75={xc['best_ops'].quantile(0.75):.0f} | p90={xc['best_ops'].quantile(0.90):.0f}")
    op_str = " | ".join(f"'{k}': {op_counts[k]:,} ({100.0 * op_counts[k] / max(1, tot_best):.1f}%)" for k in ("+", "-", "*", "/"))
    print(f"  Op breakdown   : {op_str}")

    # Pure pandas/numpy Pearson & Spearman correlations across numeric Atlas columns
    corr_rows = []
    for col in xc.columns:
        if col in ("id", "best_ops", "split", "true_family", "true_design_tier", "true_lower_bound"):
            continue
        if not pd.api.types.is_numeric_dtype(xc[col]):
            continue
        s = xc[col].astype(float)
        if s.nunique(dropna=True) < 2:
            continue
        r_p = float(s.corr(xc["best_ops"], method="pearson"))
        r_s = float(s.rank().corr(xc["best_ops"].rank(), method="pearson"))
        corr_rows.append({"feature": col, "pearson_r": r_p, "spearman_rho": r_s, "abs_rho": abs(r_s)})
    corr_df = pd.DataFrame(corr_rows).sort_values("abs_rho", ascending=False).reset_index(drop=True)
    print("\\nTop-12 Atlas Predictors of Real best_ops (sorted by |Spearman rho|):")
    display(corr_df.head(12)[["feature", "pearson_r", "spearman_rho"]].round(4))

    print("\\nBounds & Baselines vs best_ops:")
    bound_rows = []
    for col in ("est_lower_bound", "doubling_lower_bound", "est_indep_naf_steps", "sample_sub_steps"):
        if col not in xc.columns:
            continue
        bsum = float(xc[col].sum())
        n_lt = int((xc["best_ops"] < xc[col]).sum())
        n_eq = int((xc["best_ops"] == xc[col]).sum())
        n_gt = int((xc["best_ops"] > xc[col]).sum())
        bound_rows.append({
            "reference": col,
            "sum_ref": round(bsum, 1),
            "total_ratio_best_div_ref": round(tot_best / max(1e-9, bsum), 4),
            "n_best_lt": n_lt,
            "n_best_eq": n_eq,
            "n_best_gt": n_gt,
        })
    display(pd.DataFrame(bound_rows))

    fam_rows = []
    for fam, g in xc.groupby("pred_family"):
        fam_sum = int(g["best_ops"].sum())
        est_mean = float(g["est_lower_bound"].mean())
        r_naf = float(g["est_indep_naf_steps"].corr(g["best_ops"])) if g["est_indep_naf_steps"].nunique() > 1 else np.nan
        fam_rows.append({
            "pred_family": fam,
            "n_puzzles": len(g),
            "pct_puzzles": round(100.0 * len(g) / len(xc), 1),
            "sum_ops": fam_sum,
            "pct_total_ops": round(100.0 * fam_sum / tot_best, 1),
            "mean_ops": round(float(g["best_ops"].mean()), 2),
            "med_ops": float(g["best_ops"].median()),
            "ratio_vs_est_lb": round(float(g["best_ops"].mean()) / max(1e-9, est_mean), 2),
            "r_naf": round(r_naf, 3),
        })
    fam_tbl = pd.DataFrame(fam_rows).sort_values("sum_ops", ascending=False).reset_index(drop=True)
    print("\\nBreakdown by pred_family:")
    display(fam_tbl)

    hl_tbl = xc.groupby("vlim_headroom_bits").agg(
        n_puzzles=("id", "count"),
        sum_ops=("best_ops", "sum"),
        mean_ops=("best_ops", "mean"),
        med_ops=("best_ops", "median"),
        mean_est_lb=("est_lower_bound", "mean"),
    ).reset_index()
    hl_tbl["pct_total_ops"] = (100.0 * hl_tbl["sum_ops"] / tot_best).round(1)
    hl_tbl["ratio_vs_est_lb"] = (hl_tbl["mean_ops"] / hl_tbl["mean_est_lb"]).round(2)
    hl_tbl["mean_ops"] = hl_tbl["mean_ops"].round(2)
    hl_tbl["mean_est_lb"] = hl_tbl["mean_est_lb"].round(2)
    print("\\nBreakdown by vlim_headroom_bits:")
    display(hl_tbl)

    xc["ratio_vs_est_lb"] = xc["best_ops"] / xc["est_lower_bound"].clip(lower=1e-9)
    print("\\nTop-10 Hardest Puzzles (by best_ops):")
    display(xc.sort_values("best_ops", ascending=False).head(10)[
        ["id", "best_ops", "est_lower_bound", "ratio_vs_est_lb", "pred_family", "n_targets", "n_starts", "max_target_bits", "reg_pressure_ratio"]
    ].round({"ratio_vs_est_lb": 2, "reg_pressure_ratio": 4}).reset_index(drop=True))

    print("\\nTop-5 Ratio (best_ops / est_lower_bound):")
    display(xc.sort_values("ratio_vs_est_lb", ascending=False).head(5)[
        ["id", "best_ops", "est_lower_bound", "ratio_vs_est_lb", "pred_family", "n_targets", "max_target_bits", "vlim_headroom_bits"]
    ].round({"ratio_vs_est_lb": 2}).reset_index(drop=True))

    # Real 3-panel visualization
    PAL = {"multiplicative": "#2563eb", "shared": "#10b981", "mixed": "#f59e0b", "independent": "#ef4444", "tiny": "#8b5cf6"}
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), gridspec_kw={"width_ratios": [1.12, 0.95, 1.05]})

    for fam in ["tiny", "multiplicative", "shared", "mixed", "independent"]:
        sub = xc[xc["pred_family"] == fam]
        if sub.empty:
            continue
        r_f = float(sub["est_indep_naf_steps"].corr(sub["best_ops"])) if len(sub) > 2 else np.nan
        lbl = f"{fam} (n={len(sub)}, r={r_f:.3f})" if np.isfinite(r_f) else f"{fam} (n={len(sub)})"
        axes[0].scatter(sub["est_indep_naf_steps"], sub["best_ops"], color=PAL[fam], alpha=0.68, s=26, edgecolor="white", lw=0.3, label=lbl)
    r_all_naf = float(xc["est_indep_naf_steps"].corr(xc["best_ops"]))
    rho_all_naf = float(xc["est_indep_naf_steps"].rank().corr(xc["best_ops"].rank()))
    axes[0].set_title(f"A. best_ops vs NAF Estimate (r={r_all_naf:.3f}, ρ={rho_all_naf:.3f})", fontweight="bold", pad=9)
    axes[0].set_xlabel("Atlas est_indep_naf_steps")
    axes[0].set_ylabel("Public best.csv ops")
    axes[0].legend(frameon=True, fontsize=7.6, loc="lower right")

    fplot = fam_tbl.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(fplot))
    bars = axes[1].barh(y, fplot["pct_total_ops"], color=[PAL[f] for f in fplot["pred_family"]], alpha=0.88, edgecolor="#0f172a", lw=0.45)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"{r['pred_family']}\\n({int(r['n_puzzles'])} puz)" for _, r in fplot.iterrows()], fontsize=8.4)
    axes[1].set_xlim(0, max(44.0, float(fplot["pct_total_ops"].max()) * 1.32))
    for bar, (_, r) in zip(bars, fplot.iterrows()):
        axes[1].text(bar.get_width() + 0.7, bar.get_y() + bar.get_height() / 2,
                     f"{r['pct_total_ops']:.1f}% ({int(r['sum_ops']):,} ops)\\nmean={r['mean_ops']:.1f} · {r['ratio_vs_est_lb']:.2f}× LB",
                     va="center", fontsize=7.6, fontweight="bold", color="#1e293b")
    axes[1].set_xlabel(f"Share of Total {tot_best:,} Ops (%)")
    axes[1].set_title("B. Total Score Share by Predicted Family", fontweight="bold", pad=9)

    hl_colors = {0: "#dc2626", 1: "#0f766e", 2: "#2563eb"}
    for hb in sorted(xc["vlim_headroom_bits"].unique()):
        sub = xc[xc["vlim_headroom_bits"] == hb]
        axes[2].scatter(sub["frac_smooth_1m"], sub["best_ops"], color=hl_colors.get(int(hb), "#64748b"),
                        alpha=0.62, s=24, edgecolor="white", lw=0.25,
                        label=f"headroom={int(hb)}b (n={len(sub)}, mean={sub['best_ops'].mean():.1f})")
    rho_sm = float(xc["frac_smooth_1m"].rank().corr(xc["best_ops"].rank()))
    axes[2].set_title(f"C. Smoothness & vlim Headroom (ρ={rho_sm:.3f})", fontweight="bold", pad=9)
    axes[2].set_xlabel("Fraction 10^6-Smooth Targets (frac_smooth_1m)")
    axes[2].set_ylabel("Public best.csv ops")
    axes[2].legend(frameon=True, fontsize=7.6, loc="upper right")

    fig.suptitle(f"Santa 2026 — Atlas v2 vs Public santa-2026-program-pool/best.csv ({tot_best:,} ops, JSON-only read-only)", fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    plt.savefig("/kaggle/working/santa_2026_atlas_vs_best123k.png", dpi=140)
    plt.show()

    xc[["id", "pred_family", "best_ops", "est_lower_bound", "doubling_lower_bound", "est_indep_naf_steps", "sample_sub_steps", "frac_smooth_1m", "vlim_headroom_bits", "reg_pressure_ratio", "ratio_vs_est_lb"]].to_csv(
        "/kaggle/working/santa_2026_atlas_vs_best_ops_summary.csv", index=False
    )
    print("Saved /kaggle/working/santa_2026_atlas_vs_best123k.png & /kaggle/working/santa_2026_atlas_vs_best_ops_summary.csv")
else:
    print("NOTE: Attach both hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas and ghazarosbarseghyan91/santa-2026-program-pool to run the read-only cross-check.")

print(f"Total notebook runtime: {time.time() - t0_all:.1f}s")
"""
)


def main() -> int:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out = _args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes, {len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
