#!/usr/bin/env python3
"""Generate Public Notebook #4 (v4): QCC Verifier Trap — 3.13M Audit, Top-2 Gate Margins & Cost Checker (CPU, Internet OFF)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parent / "qcc_verifier_anatomy_eda.ipynb"


def make_cells() -> list[dict]:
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
        """# QCC Verifier Trap: 3.13M Audit & Drop-In Cost Checker (CPU)

**Forkable, zero-leakage diagnostic kit** for the [Google Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) competition.

### Why Random Sanity Checks Fail on QCC (3 Verifier Traps)
1. **InvSqrt sampling false positives (`3,133,452`-input audit):** `b1385_at_23906` passed **`2,048 / 2,048`** random shots yet failed **`228 / 3,133,452`** (`0.00728%`) rare `q34==1` carry-overflow inputs (first at `x = 4,617`). `b474_at_9545` and `ccz_10663` passed **`10,240 / 10,240`** uniform random shots yet failed **`125`** and **`39`** addresses inside `[0x300000..0x3000ff]`.
2. **DFTHC-SOS (`FeMoCo76o113e`) truncation cliffs:** Compact rank-9 `C=44` keeps **`99.76%`** spectral trace yet still **fails** the strict `0.02 Ha` gate (`error_2 = 0.020780`), and `B'=95, C=45` with `7-bit` angle quantization blows up to `error_1 = 1.475933`, `error_2 = 0.319955 Ha`.
3. **DQI Clopper–Pearson floor (`k = 0`):** Even with **zero failed shots** out of `102,400` at `delta = 2^-128`, `eps_plus(0) = 0.000866058730` gives **`R(0) = 1.191260`**, and the first failed shot (`k = 0 -> 1`) adds **`+0.459%`** to total DQI cost.

### Quick Start (`Copy & Edit`)
- Edit `USER_COSTS`, `USER_DFTHC_METRICS`, or `USER_DQI_SPEC` in **Cell 1** to score your own candidate against exact official verifier formulas, hard gates, and **normalized worst-case gate utilization (`worst_gate_utilization`)**.
- Download **`/kaggle/working/invsqrt_corner_test_vectors.csv`** (deterministic boundary + carry-overflow stress suite) and **`/kaggle/working/dfthc_gate_utilization_summary.csv`** (per-gate `% of limit` margins).

> **v4 Update** *(follow-up suggestion by `Mina Gayid` on [discussion #771910](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/771910#3577420))*: **`worst_gate_utilization()`** now reports **both the #1 binding gate and the #2 second-worst gate** (`second_worst_gate`, `second_worst_pct_of_limit`, `gap_to_second_pp`) — distinguishing real headroom improvements from simply shifting the bottleneck (e.g., `sample_C45_pass`: `#1 E_gap = 98.7%`, `#2 error_2 = 93.2%`, gap `5.5 pp`; `C=44`: `#1 error_2 = 103.9%`, `#2 error_1 = 99.9%`, gap `4.0 pp`).

| Setting | Value |
| --- | --- |
| Hardware | CPU only (`< 30s`) |
| Internet | OFF |
| Competition attach | `google-verifiable-quantum-circuit-compilation` |
| Dataset attach | `google-qcc-verifier-atlas-salt-ledger` (v2, `Usability 10.00 / 10`) |

**Fair play:** Zero `.kmb` / `.npz` payloads, zero private leaderboard `--salt` values, and zero submittable circuits are included."""
    )

    code(
        """# === Cell 1: Drop-In User Config & Dataset v2 Loader ===
# Fill any of these after clicking "Copy & Edit" to check your own candidate:
USER_COSTS = None  # e.g. {"invsqrt": 2076774.23, "dqi": 24439463583672.93, "dfthcsos": 3355599588.32}
USER_DFTHC_METRICS = None  # e.g. {"error_1": 0.0032, "error_2": 0.0186, "Lambda": 288.69, "E_gap": 3.9658, "T_total": 11608, "Q_total": 694}
USER_DQI_SPEC = None  # e.g. {"Q": 2000, "T": 100000, "k_fails": 0, "num_shots": 102400}

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#0f172a",
    "text.color": "#0f172a",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

# Locate Dataset v2 on Kaggle or local working directory
candidates = list(Path("/kaggle/input").glob("**/qcc_invsqrt_3m_audit.csv"))
if candidates:
    ATLAS = candidates[0].parent
else:
    ATLAS = Path(".").resolve()

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".").resolve()

paths = {
    "baselines": ATLAS / "task_reference_baselines.csv",
    "invsqrt": ATLAS / "invsqrt_precision_frontier.csv",
    "dqi": ATLAS / "dqi_clopper_pearson_sensitivity.csv",
    "dfthc": ATLAS / "dfthc_lambda_eff_surface.csv",
    "invsqrt_audit": ATLAS / "qcc_invsqrt_3m_audit.csv",
    "dfthc_cliff": ATLAS / "qcc_dfthc_truncation_cliff.csv",
}
for name, p in paths.items():
    assert p.is_file(), f"Missing dataset file {name}: {p}"

baselines = pd.read_csv(paths["baselines"])
invsqrt_df = pd.read_csv(paths["invsqrt"])
dqi_df = pd.read_csv(paths["dqi"])
dfthc_df = pd.read_csv(paths["dfthc"])
invsqrt_audit_df = pd.read_csv(paths["invsqrt_audit"])
dfthc_cliff_df = pd.read_csv(paths["dfthc_cliff"])

REF = dict(
    zip(
        baselines[baselines["task_id"].isin(["invsqrt", "dqi", "dfthcsos"])]["task_id"],
        baselines[baselines["task_id"].isin(["invsqrt", "dqi", "dfthcsos"])]["reference_verified_cost"].astype(float),
    )
)

print("ATLAS_DIR:", ATLAS)
print("OUT_DIR:", OUT_DIR)
print("Loaded row counts:", {
    "baselines": len(baselines),
    "invsqrt_frontier": len(invsqrt_df),
    "dqi_sensitivity": len(dqi_df),
    "dfthc_surface": len(dfthc_df),
    "invsqrt_3m_audit": len(invsqrt_audit_df),
    "dfthc_truncation_cliff": len(dfthc_cliff_df),
})
display(baselines[["task_id", "score_formula", "reference_verified_cost", "default_num_shots", "verifier_entrypoint"]])
"""
    )

    md(
        """## 1. Above-the-Fold Audit: Truncation Cliffs & Sampling False-Positive Traps

Rebuilds the dual-panel audit directly from `qcc_dfthc_truncation_cliff.csv` and `qcc_invsqrt_3m_audit.csv` and saves **`qcc_invsqrt_and_dfthc_audit.png`** to `/kaggle/working/`."""
    )

    code(
        """DFTHC_ERR_GATE = 0.02

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]}
)
fig.patch.set_facecolor("white")

# Panel A: DFTHC-SOS Truncation Cliffs vs 0.02 Hard Gate
labels = []
for _, r in dfthc_cliff_df.iterrows():
    pid = str(r["probe_id"])
    if pid == "sample_C45_pass":
        labels.append("Sample\\n[65,60,45]\\nPASS")
    elif "B95" in pid:
        labels.append("R=9, B'=95\\nC=45 (7-bit)\\nFAIL")
    else:
        labels.append(f"R=9, B=127\\nC={int(r['C'])} (7-bit)\\nFAIL")

err1 = dfthc_cliff_df["error_1"].to_numpy(dtype=float)
err2 = dfthc_cliff_df["error_2"].to_numpy(dtype=float)
x = np.arange(len(dfthc_cliff_df))
w = 0.36

ax1.bar(x - w / 2, err1, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7, label="error_1 (1-body, Ha)", zorder=3)
ax1.bar(x + w / 2, err2, width=w, color="#f97316", edgecolor="#9a3412", linewidth=0.7, label="error_2 (2-body, Ha)", zorder=3)
ax1.axhline(DFTHC_ERR_GATE, color="#dc2626", linestyle="--", linewidth=1.9, zorder=4, label="Hard Gate: 0.02 Ha (strict)")
ax1.set_yscale("log")
ax1.set_ylim(0.0014, 4.4)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.6)
ax1.set_ylabel("Reconstruction Error (Ha, log scale)")
ax1.set_title("A. DFTHC-SOS (FeMoCo76o113e) Truncation Cliffs vs 0.02 Gate", fontsize=11.5, fontweight="bold", pad=10)

for i in range(len(dfthc_cliff_df)):
    ax1.text(x[i] - w / 2, err1[i] * 1.15, f"{err1[i]:.3f}" if err1[i] >= 0.01 else f"{err1[i]:.4f}",
             ha="center", va="bottom", fontsize=6.8, color="#1e3a8a", fontweight="bold")
    ax1.text(x[i] + w / 2, err2[i] * 1.15, f"{err2[i]:.3f}",
             ha="center", va="bottom", fontsize=6.8, color="#9a3412", fontweight="bold")

ax1.axvspan(-0.48, 0.48, color="#dcfce7", alpha=0.55, zorder=0)
ax1.text(0, 0.00168, "STRICT PASS", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#166534",
         bbox={"boxstyle": "round,pad=0.22", "facecolor": "#bbf7d0", "edgecolor": "#16a34a", "lw": 0.8})

c44_trace = float(dfthc_cliff_df.iloc[1]["trace_kept_mean"]) * 100.0
ax1.annotate(
    f"C=44 keeps {c44_trace:.2f}% trace\\nyet FAILS err2 ({err2[1]:.4f} > 0.02)",
    xy=(1 + w / 2, err2[1]),
    xytext=(1.7, 0.145),
    fontsize=7.9,
    color="#7c2d12",
    ha="center",
    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ffedd5", "edgecolor": "#ea580c", "lw": 0.8},
    arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.1, "connectionstyle": "arc3,rad=0.12"},
    zorder=5,
)
ax1.annotate(
    "7-bit quant cliff\\n(1.476 / 0.320 Ha)",
    xy=(5 - w / 2, err1[5]),
    xytext=(3.75, 1.55),
    fontsize=7.9,
    color="#7f1d1d",
    ha="center",
    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#fee2e2", "edgecolor": "#dc2626", "lw": 0.8},
    arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    zorder=5,
)
ax1.legend(loc="upper left", fontsize=8.3, framealpha=0.92)
ax1.grid(axis="x", visible=False)

# Panel B: InvSqrt 3,133,452-Input False-Positive Verifier Traps
b1385_row = invsqrt_audit_df[invsqrt_audit_df["audit_id"] == "fp_trap_b1385_carry_overflow"].iloc[0]
b474_row = invsqrt_audit_df[invsqrt_audit_df["audit_id"] == "fp_trap_b474_ccz_boundary"].iloc[0]
b1385_n = int(float(b1385_row["observed_value"]))
outcome_str = str(b474_row["exhaustive_3133452_outcome"])
b474_n = int(outcome_str.split("FAIL ")[1].split(" (b474)")[0])
ccz_n = int(outcome_str.split("+ ")[1].split(" (ccz)")[0])

trap_labels = [
    "ccz_10663\\n(boundary window)",
    "b474_at_9545\\n(boundary window)",
    "b1385_at_23906\\n(q34==1 carry bug)",
]
random_caught = np.array([0.0, 0.0, 0.0])
full_caught = np.array([float(ccz_n), float(b474_n), float(b1385_n)])
y = np.arange(len(trap_labels))
h = 0.34

ax2.barh(y + h / 2, random_caught, height=h, color="#22c55e", edgecolor="#15803d",
         label="Uniform random shots (2k–10.2k): 0 caught", zorder=3)
ax2.barh(y - h / 2, full_caught, height=h, color="#dc2626", edgecolor="#7f1d1d",
         label="Exhaustive 3,133,452-input audit: FAIL", zorder=3)

for i, fc in enumerate(full_caught):
    shot_txt = "0 / 2,048 (FALSE PASS)" if i == 2 else "0 / 10,240 (FALSE PASS)"
    ax2.text(5.5, y[i] + h / 2, shot_txt, va="center", ha="left", fontsize=8.0, color="#166534", fontweight="bold")
    detail = f"{int(fc)} fails (first x=4,617)" if i == 2 else f"{int(fc)} fails in [0x300000..0x3000ff]"
    ax2.text(fc + 5.5, y[i] - h / 2, detail, va="center", ha="left", fontsize=8.0, color="#991b1b", fontweight="bold")

ax2.set_yticks(y)
ax2.set_yticklabels(trap_labels, fontsize=9.0)
ax2.set_xlim(0, 415)
ax2.set_ylim(-1.45, 2.75)
ax2.set_xlabel("Failing Input Addresses Detected (of 3,133,452)")
ax2.set_title("B. InvSqrt Random-Sampling False Positives vs Full 3.13M Audit", fontsize=11.5, fontweight="bold", pad=10)
ax2.grid(axis="y", visible=False)
ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.92)

tightness_summary = (
    "7 Exhaustive Tightness Audits (all 3,133,452 inputs, 0 valid 0-T edits):\\n"
    "• Qubit 36→35: 6,776 peak ops, 0 F2 deps (~+400 T vs 47.2 break-even)\\n"
    "• Region 6 exact DP: 7.0625 T/shot optimal (2.30M states)\\n"
    "• Rotations LP: 33/33 tight (drop rot16 fails at x=1,493,566)\\n"
    "• MBUC carry loop: 9.25 CCX Bellman optimal | 5-cycle: 14 CSWAPs tight\\n"
    "• 5 HMR blocks: ANF deg 4–6 | Full sweep: LB delta = 0.0"
)
ax2.text(
    0.5, 0.025, tightness_summary, transform=ax2.transAxes,
    ha="center", va="bottom", fontsize=7.15, color="#1e293b", linespacing=1.32,
    bbox={"boxstyle": "round,pad=0.34", "facecolor": "#eff6ff", "edgecolor": "#3b82f6", "lw": 0.9},
    zorder=5,
)

fig.suptitle("Google QCC Verifier Audit v2 — Truncation Cliffs & Sampling False-Positive Traps",
             fontsize=13.5, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
hero_png = OUT_DIR / "qcc_invsqrt_and_dfthc_audit.png"
fig.savefig(hero_png, dpi=150, facecolor="white")
plt.show()
print("Saved hero figure:", hero_png, f"({hero_png.stat().st_size:,} bytes)")

display(dfthc_cliff_df[["probe_id", "R", "B", "C", "brot", "passes_official_gates", "error_1", "error_2", "lambda_eff", "trace_kept_mean", "dominant_failure"]])
display(invsqrt_audit_df[["audit_id", "category", "op_range", "observed_value", "random_sample_outcome", "exhaustive_3133452_outcome", "verdict"]])
"""
    )

    md(
        """## 2. Drop-In QCC Verifier Gate, Geometric-Mean Cost & Boundary Vector Checker

Exact pure-Python/NumPy implementations matching the official verifiers (zero `scipy` underflow at `delta = 2^-128`):
- `clopper_pearson_upper_bound(k, n=102400, log2_delta=-128.0)` — matches `verify_submission_dqi.py:139-171`.
- `check_dfthc_gates(...)` — checks `error_1 < 0.02`, `error_2 < 0.02`, `Lambda > 49.0`, `E_gap > 3.914898`, and `0 < E_gap < 2*Lambda`, and attaches **`worst_gate_utilization`** (`binding_gate`, `% of limit`, relative margin).
- `worst_gate_utilization(...)` *(v3 + v4)* — collapses all DFTHC (and optional DQI `eps_plus < 1/16`) hard gates into the **#1 binding gate AND #2 second-worst gate** (`< 100%` = PASS, `>= 100%` = FAIL).
- `check_qcc_gates_and_score(...)` — computes exact 3-task geometric-mean improvement factor + unified worst-case gate margin across DFTHC and DQI.
- `build_invsqrt_corner_test_vectors(...)` — exports deterministic boundary & carry-overflow stress addresses to `/kaggle/working/invsqrt_corner_test_vectors.csv` (includes `x=484`, `x=4,617`, `x=1,493,566`, every `2^k ± {0,1,2}`, and the entire `[0x300000..0x3000ff]` window)."""
    )

    code(
        """def repetition_overhead(eps: float) -> float:
    \"\"\"Official DQI repetition factor R(eps) = ln(2) / -ln(0.5 + 2*sqrt(eps)).\"\"\"
    if not 0.0 <= eps < 1.0 / 16.0:
        raise ValueError(f"Effective error rate eps must be in [0, 1/16), got {eps}")
    if eps == 0.0:
        return 1.0
    return math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps))


def clopper_pearson_upper_bound(k: int, n: int = 102400, log2_delta: float = -128.0) -> float:
    \"\"\"One-sided Clopper-Pearson upper bound eps_plus (no scipy underflow at 2^-128).\"\"\"
    if n <= 0 or not (0 <= k <= n) or not (math.isfinite(log2_delta) and log2_delta <= 0.0):
        raise ValueError(f"Invalid inputs: k={k}, n={n}, log2_delta={log2_delta}")
    if k == n or log2_delta == 0.0:
        return 1.0 if k == n else k / n
    log_delta = log2_delta * math.log(2.0)
    if k == 0:
        return -math.expm1(log_delta / n)
    j = np.arange(k + 1, dtype=np.float64)
    log_comb = np.r_[0.0, np.cumsum(np.log(n - j[1:] + 1.0) - np.log(j[1:]))]

    def log_tail(p: float) -> float:
        terms = log_comb + j * math.log(p) + (n - j) * math.log1p(-p)
        m = float(terms.max())
        return m + math.log(float(np.exp(terms - m).sum()))

    lo = k / n if log_tail(k / n) >= log_delta else 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if log_tail(mid) > log_delta:
            lo = mid
        else:
            hi = mid
    return hi


def worst_gate_utilization(
    dfthc_metrics: dict,
    dqi_eps_plus: float | None = None,
) -> dict:
    \"\"\"Normalize every hard gate into utilization = value/limit (upper) or floor/value (lower).

    Interpretation: < 1.0 (< 100%) PASSES that gate; >= 1.0 (>= 100%) FAILS it.
    Margin = (1.0 - utilization) * 100% gives the remaining headroom to the binding gate.
    \"\"\"
    e1 = float(dfthc_metrics["error_1"])
    e2 = float(dfthc_metrics["error_2"])
    lam = float(dfthc_metrics["Lambda"])
    eg = float(dfthc_metrics["E_gap"])

    utils: dict[str, float] = {
        "error_1_lt_0.02": e1 / 0.02,
        "error_2_lt_0.02": e2 / 0.02,
        "Lambda_gt_49": (49.0 / lam) if lam > 0.0 else float("inf"),
        "E_gap_gt_3.914898": (3.914898 / eg) if eg > 0.0 else float("inf"),
        "gap_in_domain": (eg / (2.0 * lam)) if (lam > 0.0 and eg > 0.0) else float("inf"),
    }
    if dqi_eps_plus is not None:
        utils["dqi_eps_lt_0.0625"] = float(dqi_eps_plus) / (1.0 / 16.0)

    ranked = sorted(utils.items(), key=lambda kv: kv[1], reverse=True)
    worst_gate, worst_u = ranked[0]
    second_gate, second_u = ranked[1] if len(ranked) > 1 else ("none", 0.0)
    margin_pct = 100.0 * (1.0 - worst_u)
    second_margin_pct = 100.0 * (1.0 - second_u)
    gap_to_second_pp = 100.0 * (worst_u - second_u)
    status = "PASS" if worst_u < 1.0 else "FAIL"
    return {
        "status": status,
        "gate_utilizations": utils,
        "worst_gate": worst_gate,
        "worst_utilization": float(worst_u),
        "worst_pct_of_limit": float(worst_u * 100.0),
        "worst_margin_pct": float(margin_pct),
        "second_worst_gate": second_gate,
        "second_worst_pct_of_limit": float(second_u * 100.0),
        "second_worst_margin_pct": float(second_margin_pct),
        "gap_to_second_pp": float(gap_to_second_pp),
        "summary": (
            f"{status} | #1: {worst_gate} at {worst_u * 100.0:.1f}% (margin {margin_pct:+.1f}%) | "
            f"#2: {second_gate} at {second_u * 100.0:.1f}% (gap {gap_to_second_pp:.1f} pp)"
        ),
    }


def check_dfthc_gates(
    error_1: float,
    error_2: float,
    Lambda: float,
    E_gap: float,
    T_total: float | None = None,
    Q_total: float | None = None,
) -> dict:
    in_domain = 0.0 < E_gap < 2.0 * Lambda
    lambda_eff = math.sqrt(E_gap * (2.0 * Lambda - E_gap)) if in_domain else float("nan")
    checks = {
        "error_1_lt_0.02": error_1 < 0.02,
        "error_2_lt_0.02": error_2 < 0.02,
        "Lambda_gt_49": Lambda > 49.0,
        "E_gap_gt_3.914898": E_gap > 3.914898,
        "gap_in_domain": in_domain,
    }
    wgu = worst_gate_utilization({"error_1": error_1, "error_2": error_2, "Lambda": Lambda, "E_gap": E_gap})
    passes = all(checks.values())
    chem_cost = (lambda_eff * T_total * Q_total) if (passes and T_total is not None and Q_total is not None) else None
    return {
        "passes": passes,
        "checks": checks,
        "lambda_eff": lambda_eff,
        "chem_cost": chem_cost,
        "worst_gate_utilization": wgu,
    }


def check_qcc_gates_and_score(
    dfthc_metrics: dict,
    invsqrt_cost: float,
    dqi_q: int,
    dqi_t: float,
    dqi_k_fails: int,
    dqi_shots: int = 102400,
    log2_delta: float = -128.0,
) -> dict:
    dft = check_dfthc_gates(**dfthc_metrics)
    eps_plus = clopper_pearson_upper_bound(dqi_k_fails, dqi_shots, log2_delta=log2_delta)
    dqi_pass = eps_plus < 1.0 / 16.0
    rep_factor = repetition_overhead(eps_plus) if dqi_pass else float("nan")
    dqi_cost = (rep_factor * (dqi_q ** 2) * dqi_t) if dqi_pass else None
    all_pass = bool(dft["passes"] and dqi_pass and dft["chem_cost"] is not None and invsqrt_cost > 0)
    geom_lb = (
        ((REF["invsqrt"] / invsqrt_cost) * (REF["dqi"] / dqi_cost) * (REF["dfthcsos"] / dft["chem_cost"])) ** (1.0 / 3.0)
        if all_pass
        else 0.0
    )
    wgu_all = worst_gate_utilization(dfthc_metrics, dqi_eps_plus=eps_plus)
    return {
        "all_pass": all_pass,
        "dfthc": dft,
        "dqi_eps_plus": eps_plus,
        "dqi_R": rep_factor,
        "dqi_cost": dqi_cost,
        "geom_lb": geom_lb,
        "worst_gate_utilization": wgu_all,
    }


def build_invsqrt_corner_test_vectors(max_x: int = 3_133_452, beta: float = 1.0, precision_bits: int = 24) -> pd.DataFrame:
    \"\"\"Deterministic boundary & carry-overflow stress suite for Benchmark I (invsqrt).\"\"\"
    addr_tags: dict[int, set[str]] = {}

    def add(val: int, tag: str) -> None:
        if 1 <= val <= max_x:
            addr_tags.setdefault(int(val), set()).add(tag)

    for p in range(0, int(math.log2(max_x)) + 2):
        base = 1 << p
        for off in (-2, -1, 0, 1, 2):
            add(base + off, "pow2_boundary")

    for val in (1, 2, 3, 4, 484, 4617, 1_493_566, max_x):
        tag = "known_trap_or_worst_margin" if val in (484, 4617, 1_493_566) else "domain_extreme"
        add(val, tag)
        for off in (-1, 1):
            add(val + off, "trap_neighbor")

    # Full boundary window [0x300000..0x3000ff] (22-bit register edge above max_x=0x2fd00c)
    # that caught 125 (b474) + 39 (ccz) nonzero hits in the deferred Clifford sweep
    for val in range(0x300000, 0x300100):
        addr_tags.setdefault(int(val), set()).add("boundary_window_0x300000_0x3000ff")

    # High-density low-x regime + log-spaced domain anchors to reach ~1,024 unique addresses
    for val in range(1, 257):
        add(val, "low_x_dense")
    for val in np.unique(np.round(np.logspace(0, math.log10(max_x), 512)).astype(int)):
        add(int(val), "log_spaced_anchor")

    scale = 2.0 ** (-precision_bits)
    rows = []
    for xv in sorted(addr_tags):
        sx = math.sqrt(float(xv))
        tgt = (beta / sx) % 1.0
        if tgt > 0.5:
            tgt -= 1.0
        tol = scale * beta / sx
        rows.append({
            "x": xv,
            "hex_x": f"0x{xv:06x}",
            "in_benchmark_domain": int(1 <= xv <= max_x),
            "target_phase_turns": tgt,
            "tolerance_turns": tol,
            "categories": "|".join(sorted(addr_tags[xv])),
        })
    return pd.DataFrame(rows)


# --- Self-Verification Against Dataset v2 ---
dfthc_matches = 0
max_leff_err = 0.0
for _, r in dfthc_cliff_df.iterrows():
    res = check_dfthc_gates(
        error_1=float(r["error_1"]),
        error_2=float(r["error_2"]),
        Lambda=float(r["Lambda"]),
        E_gap=float(r["E_gap_ha"]),
        T_total=float(r["T_total"]),
        Q_total=float(r["Q_total"]),
    )
    if int(res["passes"]) == int(r["passes_official_gates"]):
        dfthc_matches += 1
    max_leff_err = max(max_leff_err, abs(res["lambda_eff"] - float(r["lambda_eff"])))
assert dfthc_matches == len(dfthc_cliff_df), f"DFTHC parity mismatch: {dfthc_matches}/{len(dfthc_cliff_df)}"
assert max_leff_err < 1e-5, f"lambda_eff mismatch: {max_leff_err}"

max_cp_err = 0.0
max_r_err = 0.0
for kv in (0, 1, 10, 100):
    row = dqi_df[dqi_df["k_failures"] == kv].iloc[0]
    ep = clopper_pearson_upper_bound(kv, int(row["num_shots"]), float(row["log2_delta"]))
    rf = repetition_overhead(ep)
    max_cp_err = max(max_cp_err, abs(ep - float(row["eps_plus_clopper_pearson"])))
    max_r_err = max(max_r_err, abs(rf - float(row["repetition_factor_R"])))
assert max_cp_err < 1e-12 and max_r_err < 1e-12

r0 = repetition_overhead(clopper_pearson_upper_bound(0, 102400, -128.0))
r1 = repetition_overhead(clopper_pearson_upper_bound(1, 102400, -128.0))
corner_df = build_invsqrt_corner_test_vectors()
corner_csv = OUT_DIR / "invsqrt_corner_test_vectors.csv"
corner_df.to_csv(corner_csv, index=False)

corner_set = set(corner_df["x"].tolist())
assert {484, 4617, 1_493_566}.issubset(corner_set)
assert set(range(0x300000, 0x300100)).issubset(corner_set)

print(f"DFTHC gate parity: {dfthc_matches}/{len(dfthc_cliff_df)} | max |d(lambda_eff)| = {max_leff_err:.3e}")
print(f"DQI Clopper-Pearson parity: max |d(eps+)| = {max_cp_err:.3e} | max |d(R)| = {max_r_err:.3e}")
print(f"DQI exact k=0 floor R(0) = {r0:.9f} | k=1 R(1) = {r1:.9f} | k0->k1 inflation = +{(r1 / r0 - 1.0) * 100.0:.3f}%")
n_in_dom = int(corner_df["in_benchmark_domain"].sum())
n_edge = len(corner_df) - n_in_dom
print(f"Saved {corner_csv} ({len(corner_df)} vectors: {n_in_dom} in-domain + {n_edge} 22-bit edge [0x300000..0x3000ff])")

# Build & export normalized worst-case gate utilization table (v3 — Mina Gayid suggestion)
wgu_rows = []
for _, r in dfthc_cliff_df.iterrows():
    wgu = worst_gate_utilization({
        "error_1": float(r["error_1"]),
        "error_2": float(r["error_2"]),
        "Lambda": float(r["Lambda"]),
        "E_gap": float(r["E_gap_ha"]),
    })
    gu = wgu["gate_utilizations"]
    wgu_rows.append({
        "probe_id": str(r["probe_id"]),
        "status": wgu["status"],
        "passes_official_gates": int(r["passes_official_gates"]),
        "error_1_pct": round(gu["error_1_lt_0.02"] * 100.0, 2),
        "error_2_pct": round(gu["error_2_lt_0.02"] * 100.0, 2),
        "E_gap_pct": round(gu["E_gap_gt_3.914898"] * 100.0, 2),
        "Lambda_pct": round(gu["Lambda_gt_49"] * 100.0, 2),
        "gap_domain_pct": round(gu["gap_in_domain"] * 100.0, 2),
        "worst_gate": wgu["worst_gate"],
        "worst_pct_of_limit": round(wgu["worst_pct_of_limit"], 2),
        "worst_margin_pct": round(wgu["worst_margin_pct"], 2),
        "second_worst_gate": wgu["second_worst_gate"],
        "second_worst_pct_of_limit": round(wgu["second_worst_pct_of_limit"], 2),
        "second_worst_margin_pct": round(wgu["second_worst_margin_pct"], 2),
        "gap_to_second_pp": round(wgu["gap_to_second_pp"], 2),
        "summary": wgu["summary"],
    })
wgu_df = pd.DataFrame(wgu_rows)
wgu_csv = OUT_DIR / "dfthc_gate_utilization_summary.csv"
wgu_df.to_csv(wgu_csv, index=False)
print(f"Saved {wgu_csv} ({len(wgu_df)} probes)")
for _, wr in wgu_df.iterrows():
    print(f"  {wr['probe_id']:26s} -> {wr['summary']}")
assert wgu_df.loc[wgu_df["probe_id"] == "sample_C45_pass", "worst_gate"].iloc[0] == "E_gap_gt_3.914898"
assert wgu_df.loc[wgu_df["probe_id"] == "sample_C45_pass", "second_worst_gate"].iloc[0] == "error_2_lt_0.02"
assert wgu_df.loc[wgu_df["probe_id"] == "compact_R9_B127_C44_fail", "worst_gate"].iloc[0] == "error_2_lt_0.02"
assert wgu_df.loc[wgu_df["probe_id"] == "compact_R9_B127_C44_fail", "second_worst_gate"].iloc[0] == "error_1_lt_0.02"
assert wgu_df.loc[wgu_df["probe_id"] == "compact_R9_B95_C45_fail", "worst_gate"].iloc[0] == "error_1_lt_0.02"
display(wgu_df[["probe_id", "status", "worst_gate", "worst_pct_of_limit", "second_worst_gate", "second_worst_pct_of_limit", "gap_to_second_pp"]])

# Evaluate user-supplied metrics if edited in Cell 1
if USER_DFTHC_METRICS is not None and USER_COSTS is not None and USER_DQI_SPEC is not None:
    user_rep = check_qcc_gates_and_score(
        USER_DFTHC_METRICS,
        float(USER_COSTS["invsqrt"]),
        int(USER_DQI_SPEC["Q"]),
        float(USER_DQI_SPEC["T"]),
        int(USER_DQI_SPEC["k_fails"]),
        int(USER_DQI_SPEC.get("num_shots", 102400)),
    )
    print("USER_CHECK:", user_rep)
    print("USER_WORST_GATE:", user_rep["worst_gate_utilization"]["summary"])
elif USER_COSTS is not None:
    geom = math.prod(REF[t] / float(USER_COSTS[t]) for t in REF) ** (1.0 / 3.0)
    print(f"USER_GEOM_LB (costs only, gates not checked): {geom:.6f}")
else:
    print("Sample submission reference geom LB:", round(math.prod(REF[t] / REF[t] for t in REF) ** (1.0 / 3.0), 6))
"""
    )

    md(
        """### 2.1 Worst-Case Normalized Gate Utilization (`% of Limit` Across All 5 DFTHC Gates)

A single summary number (`worst_pct_of_limit`) reveals hidden fragility that raw averages (`99.76%` retained trace) or single-gate checks miss: **`sample_C45_pass`** actually sits closest to **`E_gap > 3.914898` (`98.7%`, `+1.3%` margin)** rather than `error_2` (`93.2%`), while **`C=44`** hits **`error_1 = 99.9%`** right as `error_2` crosses **`103.9%`**."""
    )

    code(
        """# Real 2-panel normalized gate-margin chart (v3)
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.4, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})
fig.patch.set_facecolor("white")

# Left: Per-gate % of limit for the 5 probes near the 100% pass/fail frontier
near = wgu_df[wgu_df["probe_id"] != "compact_R9_B95_C45_fail"].copy().reset_index(drop=True)
short_lbls = [
    "Sample C=45 (PASS)" if p == "sample_C45_pass" else f"R=9, B=127, C={p.split('_C')[1].split('_')[0]} (FAIL)"
    for p in near["probe_id"]
]
y = np.arange(len(near))
bh = 0.23
ax_l.barh(y + bh, near["error_1_pct"], height=bh, color="#2563eb", edgecolor="#1e3a8a", lw=0.45, label="error_1 / 0.02")
ax_l.barh(y, near["error_2_pct"], height=bh, color="#f97316", edgecolor="#9a3412", lw=0.45, label="error_2 / 0.02")
ax_l.barh(y - bh, near["E_gap_pct"], height=bh, color="#0f766e", edgecolor="#115e59", lw=0.45, label="3.914898 / E_gap")
ax_l.axvline(100.0, color="#dc2626", ls="--", lw=1.8, label="100% limit (PASS < 100%)")
# Put labels cleanly inside bars when they sit near 90-100% so zero text crosses the red 100% line!
for i, r in near.iterrows():
    for off, col_name, txt_col in [(bh, "error_1_pct", "#1e3a8a"), (0.0, "error_2_pct", "#9a3412"), (-bh, "E_gap_pct", "#115e59")]:
        val = float(r[col_name])
        if 80.0 <= val <= 100.5:
            ax_l.text(val - 2.0, i + off, f"{val:.1f}%", va="center", ha="right", fontsize=6.9, color="white", fontweight="bold")
        else:
            ax_l.text(val + 1.8, i + off, f"{val:.1f}%", va="center", ha="left", fontsize=7.0, color=txt_col, fontweight="bold")
ax_l.set_yticks(y)
ax_l.set_yticklabels(short_lbls, fontsize=8.6)
ax_l.set_xlim(0, 175)
ax_l.set_xlabel("Gate Utilization (% of Official Limit)")
ax_l.set_title("A. Normalized Gate Utilization Near the 100% Boundary", fontsize=11.0, fontweight="bold", pad=9)
ax_l.legend(loc="lower right", fontsize=7.7, framealpha=0.92)
ax_l.grid(axis="y", visible=False)

# Right: All 6 probes — #1 worst-case binding gate + #2 second-worst gate
all_w = wgu_df.iloc[::-1].reset_index(drop=True)
all_lbls = [
    "Sample C=45" if p == "sample_C45_pass" else ("R=9, B'=95, C=45" if "B95" in p else f"R=9, B=127, C={p.split('_C')[1].split('_')[0]}")
    for p in all_w["probe_id"]
]
disp_vals = np.minimum(all_w["worst_pct_of_limit"].to_numpy(dtype=float), 160.0)
colors_w = ["#16a34a" if s == "PASS" else "#dc2626" for s in all_w["status"]]
yr = np.arange(len(all_w))
bars_r = ax_r.barh(yr, disp_vals, height=0.58, color=colors_w, alpha=0.86, edgecolor="#0f172a", lw=0.45)
ax_r.axvline(100.0, color="#7f1d1d", ls="--", lw=1.8, label="100% gate limit")
gate_short = {"E_gap_gt_3.914898": "E_gap", "error_2_lt_0.02": "err2", "error_1_lt_0.02": "err1"}
for i, (_, r) in enumerate(all_w.iterrows()):
    g1 = gate_short.get(r["worst_gate"], r["worst_gate"])
    g2 = gate_short.get(r["second_worst_gate"], r["second_worst_gate"])
    if r["worst_pct_of_limit"] > 160.0:
        ax_r.text(162.5, i, f"#1 {r['worst_pct_of_limit']:,.0f}% ({g1}, clipped)\\n#2 {r['second_worst_pct_of_limit']:,.0f}% ({g2})", va="center", fontsize=6.9, color="#7f1d1d", fontweight="bold")
    elif r["worst_pct_of_limit"] <= 100.0:
        ax_r.text(102.5, i, f"#1 {r['worst_pct_of_limit']:.1f}% ({g1}) · #2 {r['second_worst_pct_of_limit']:.1f}% ({g2})", va="center", fontsize=7.0, color="#14532d", fontweight="bold")
    else:
        ax_r.text(disp_vals[i] + 2.4, i, f"#1 {r['worst_pct_of_limit']:.1f}% ({g1}) · #2 {r['second_worst_pct_of_limit']:.1f}% ({g2})", va="center", fontsize=7.0, color="#0f172a", fontweight="bold")
ax_r.set_yticks(yr)
ax_r.set_yticklabels(all_lbls, fontsize=8.6)
ax_r.set_xlim(0, 295)
ax_r.set_xlabel("Worst-Case Gate Utilization (% of Limit; B'=95 clipped at 160%)")
ax_r.set_title("B. Top-2 Binding Gates Decision Metric (All 6 Probes)", fontsize=11.0, fontweight="bold", pad=9)
ax_r.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
ax_r.grid(axis="y", visible=False)

fig.suptitle("QCC DFTHC-SOS — Top-2 Binding Normalized Gates (v4, Suggested by Mina Gayid)", fontsize=12.6, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
wgu_png = OUT_DIR / "qcc_worst_gate_utilization.png"
fig.savefig(wgu_png, dpi=145, facecolor="white")
plt.show()
print("Saved worst-gate utilization figure:", wgu_png, f"({wgu_png.stat().st_size:,} bytes)")
"""
    )

    md(
        """## 3. Verifier Cost Surfaces: DFTHC `λ_eff`, InvSqrt `tol(x)` & DQI `R(ε⁺)`

All three core competition surfaces rendered side-by-side from Dataset v2 (with exact trap coordinates `x=484`, `x=4,617` and exact `R(0)=1.191260` floor annotated)."""
    )

    code(
        """fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
fig.patch.set_facecolor("white")

# 3A: DFTHC lambda_eff contour
ax = axes[0]
valid = dfthc_df[dfthc_df["gap_in_domain"] == 1]
sc = ax.tricontourf(valid["Lambda"], valid["E_gap_ha"], valid["lambda_eff"], levels=24, cmap="magma")
fig.colorbar(sc, ax=ax, label="lambda_eff (Ha)", fraction=0.046, pad=0.04)
base_row = baselines[baselines["task_id"] == "dfthcsos"].iloc[0]
c45_row = dfthc_cliff_df[dfthc_cliff_df["probe_id"] == "sample_C45_pass"].iloc[0]
ax.scatter([base_row["reference_Lambda"]], [base_row["reference_E_gap_ha"]],
           c="white", edgecolors="#22d3ee", s=75, linewidths=1.8, zorder=5, label="sample baseline")
ax.scatter([c45_row["Lambda"]], [c45_row["E_gap_ha"]],
           c="#4ade80", edgecolors="#14532d", s=70, marker="s", linewidths=1.4, zorder=6, label="sample C=45 PASS")
ax.axhline(3.914898, color="#e2e8f0", ls="--", lw=1.1, label="E_gap > 3.914898")
ax.axvline(49.0, color="#cbd5e1", ls=":", lw=1.1, label="Lambda > 49")
ax.set_xlabel("LCU Normalization Lambda")
ax.set_ylabel("SOS Gap E_gap (Ha)")
ax.set_title("A. DFTHC lambda_eff Surface", fontsize=11, fontweight="bold")
ax.legend(loc="upper left", fontsize=7.5, framealpha=0.88)

# 3B: InvSqrt tolerance frontier
ax = axes[1]
ax.loglog(invsqrt_df["x"], invsqrt_df["tolerance_turns"], color="#2563eb", lw=2.0, label="tol(x) = 2^-24 / sqrt(x)")
for x_mark, lbl, col in [(484, "worst_x=484", "#dc2626"), (4617, "b1385 trap\\nx=4,617", "#ea580c")]:
    tol_m = (2.0 ** -24) / math.sqrt(x_mark)
    ax.scatter([x_mark], [tol_m], color=col, s=55, zorder=5, label=lbl.replace("\\n", " "))
    ax.axvline(x_mark, color=col, ls=":", lw=0.9, alpha=0.65)
ax.set_xlabel("Input Address x")
ax.set_ylabel("Phase Tolerance (turns)")
ax.set_title("B. InvSqrt Precision Frontier", fontsize=11, fontweight="bold")
ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

# 3C: DQI Clopper-Pearson R(eps+)
ax = axes[2]
ok = dqi_df[dqi_df["passes_eps_gate"] == 1]
ax.plot(ok["k_failures"], ok["repetition_factor_R"], color="#059669", lw=2.0, label="R(eps_plus), delta=2^-128")
r0_val = float(ok.iloc[0]["repetition_factor_R"])
r1_val = float(ok[ok["k_failures"] == 1].iloc[0]["repetition_factor_R"])
ax.scatter([0], [r0_val], color="#0f172a", s=45, zorder=5)
ax.annotate(
    f"k=0 floor: R(0) = {r0_val:.4f}\\nk=0→1: +{(r1_val / r0_val - 1.0) * 100.0:.3f}%",
    xy=(0, r0_val),
    xytext=(240, r0_val + 0.18),
    fontsize=8.0,
    color="#064e3b",
    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#d1fae5", "edgecolor": "#059669", "lw": 0.8},
    arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.0},
)
ax.set_xlabel("Failed Shots k (of 102,400)")
ax.set_ylabel("Repetition Factor R(eps_plus)")
ax.set_title("C. DQI Clopper–Pearson Overhead", fontsize=11, fontweight="bold")
ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

fig.tight_layout()
surf_png = OUT_DIR / "qcc_verifier_surfaces.png"
fig.savefig(surf_png, dpi=140, facecolor="white")
plt.show()
print("Saved surfaces figure:", surf_png, f"({surf_png.stat().st_size:,} bytes)")
"""
    )

    md(
        """## 4. Local Stress-Salt Verification Commands

Private leaderboard scoring draws a hidden `--salt` per task. Attach `google-verifiable-quantum-circuit-compilation` locally and run:

```bash
python dfthcsos/verify.py ../input/google-verifiable-quantum-circuit-compilation/sample_submission/dfthcsos
python invsqrt/verify_submission_invsqrt.py path/to/invsqrt.kmb --salt 'your-public-stress-salt'
python dqi/verify_submission_dqi.py path/to/dqi.kmb --salt 'your-public-stress-salt'
```

Always combine stress-salt checks with the full `3,133,452`-address domain or our exported `invsqrt_corner_test_vectors.csv` before promoting an `invsqrt` candidate."""
    )

    return cells


def build_notebook(out_path: Path) -> None:
    cells = make_cells()
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "kaggle": {
                "accelerator": "none",
                "dataSources": [
                    {
                        "sourceId": 0,
                        "sourceType": "datasetVersion",
                        "datasetId": "google-qcc-verifier-atlas-salt-ledger",
                    }
                ],
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build QCC Notebook v4 (.ipynb).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_notebook(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
