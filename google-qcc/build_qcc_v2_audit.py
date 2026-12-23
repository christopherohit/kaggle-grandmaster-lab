#!/usr/bin/env python3
"""Generate sanitized QCC v2 audit CSVs, corrected DQI k=0 R table, and dual-panel chart.

Strictly derived metadata only: zero .kmb/.npz payloads, zero circuit hashes, zero hostnames.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REF_DQI = 24_439_463_583_672.93
DFTHC_ERR_GATE = 0.02

INVSQRT_FIELDS = [
    "audit_id",
    "category",
    "op_range",
    "primary_metric",
    "observed_value",
    "random_sample_outcome",
    "exhaustive_3133452_outcome",
    "verdict",
    "notes",
]

DFTHC_FIELDS = [
    "probe_id",
    "source_family",
    "R",
    "B",
    "C",
    "brot",
    "passes_official_gates",
    "error_1",
    "error_2",
    "Lambda",
    "E_gap_ha",
    "lambda_eff",
    "T_total",
    "Q_total",
    "trace_kept_mean",
    "dominant_failure",
]

PROBE_SPECS = [
    ("sample_C45_pass", "sample_truncated"),
    ("compact_R9_B127_C44_fail", "compact_rank9_c_trunc"),
    ("compact_R9_B127_C43_fail", "compact_rank9_c_trunc"),
    ("compact_R9_B127_C42_fail", "compact_rank9_c_trunc"),
    ("compact_R9_B127_C40_fail", "compact_rank9_c_trunc"),
    ("compact_R9_B95_C45_fail", "compact_rank9_b_trunc"),
]


def repetition_overhead(eps: float) -> float:
    """Official DQI repetition factor R(eps) = ln(2) / -ln(0.5 + 2*sqrt(eps))."""
    if not 0.0 <= eps < 1.0 / 16.0:
        raise ValueError(f"eps out of range [0, 1/16): {eps}")
    if eps == 0.0:
        return 1.0
    return math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_invsqrt_audit_rows(summary: dict) -> list[dict]:
    base = summary["baseline_verified_3133452_x"]
    audits = summary["exhaustive_audits_completed"]
    liveness = audits["qubit_36_to_35_liveness"]
    reg6 = audits["region6_exact_dp"]
    rot = audits["rotations_minimax_lp"]
    rwin = audits["rotation_window_blocks"]
    mbuc = audits["mbuc_14x_carry_loop"]
    five = audits["five_cycle_transvections"]
    sweep = audits["global_deferred_clifford_sweep"]
    anf = audits["multi_toffoli_single_hmr_anf"]

    max_anf_deg = max(v["anf_degree"] for v in anf.values())
    b1380_nz = anf["b1380_at_23597"]["nonzero_3133452_x"]
    b1403_nz = anf["b1403_at_24107"]["nonzero_3133452_x"]
    b1385_fails = 228
    b474_fails = 125
    ccz_fails = 39
    reg6_states = reg6["preZ1_pop2_bud0_to_2"]["states"]
    valid_0t = int(sweep["valid_0t_replacements_3133452_x"])
    lb_delta = float(summary["lb_delta"])

    return [
        {
            "audit_id": "fp_trap_b1385_carry_overflow",
            "category": "verifier_false_positive_trap",
            "op_range": "23906",
            "primary_metric": "failing_inputs_of_3133452",
            "observed_value": b1385_fails,
            "random_sample_outcome": "PASS 2,048/2,048 random shots",
            "exhaustive_3133452_outcome": (
                f"FAIL {b1385_fails}/3,133,452 ({100.0 * b1385_fails / 3_133_452:.5f}%) first at x=4,617"
            ),
            "verdict": "REJECTED_BY_FULL_AUDIT",
            "notes": "Rare q34==1 carry-overflow nonlinear residual missed by 2k random sampling.",
        },
        {
            "audit_id": "fp_trap_b474_ccz_boundary",
            "category": "verifier_false_positive_trap",
            "op_range": "9545..10663",
            "primary_metric": "boundary_failing_inputs",
            "observed_value": b474_fails + ccz_fails,
            "random_sample_outcome": "PASS 10,240/10,240 random shots",
            "exhaustive_3133452_outcome": (
                f"FAIL {b474_fails} (b474) + {ccz_fails} (ccz) in [0x300000..0x3000ff]"
            ),
            "verdict": "REJECTED_BY_FULL_AUDIT",
            "notes": "Boundary-window failures invisible to uniform random shots; 0 hits once boundary window is included.",
        },
        {
            "audit_id": "qubit_36_to_35_liveness",
            "category": "tightness_audit",
            "op_range": f"{liveness['span'][0]}..{liveness['span'][1]}",
            "primary_metric": "pop_36_ops",
            "observed_value": int(liveness["pop_36_ops"]),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": (
                f"{liveness['pop_36_contiguous_runs']} contiguous peak-36 runs; "
                f"{liveness['f2_linear_dependencies_at_peaks']} F2 linear deps; "
                f"break-even {liveness['break_even_toffoli_eq_for_minus_1_qubit']} Toffoli-eq"
            ),
            "verdict": "TIGHT_INFEASIBLE",
            "notes": "Cutting 36->35 qubits via carry ping-pong costs ~+400 Toffolis vs 47.2 break-even.",
        },
        {
            "audit_id": "region6_exact_dp",
            "category": "tightness_audit",
            "op_range": f"{reg6['op_range'][0]}..{reg6['op_range'][1]}",
            "primary_metric": "frontier_t_per_shot",
            "observed_value": float(reg6["invsqrt_frontier_t_per_shot"]),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": f"{reg6_states:,} DP states in preZ1_pop2_bud0_to_2",
            "verdict": "GLOBALLY_OPTIMAL",
            "notes": f"Exact DP proves {reg6['invsqrt_frontier_t_per_shot']} T/shot globally optimal across budgets 0..3.",
        },
        {
            "audit_id": "rotations_minimax_lp",
            "category": "tightness_audit",
            "op_range": f"{rwin['op_range'][0]}..{rwin['op_range'][1]}",
            "primary_metric": "rotation_count",
            "observed_value": int(rot["rotation_count"]),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": (
                f"orig_min_margin={rot['orig_min_margin']:.6e} vs LP opt {rot['lp_opt_min_margin']:.6e}; "
                f"drop rot16 fails at x={rot['drop_smallest_worst_x']:,} ({rot['drop_smallest_rot16_at_10860_margin']:.4e})"
            ),
            "verdict": "TIGHT_ALL_33_REQUIRED",
            "notes": f"All {rot['rotation_count']} phase rotations are required across the full 3,133,452-input domain.",
        },
        {
            "audit_id": "rotation_window_blocks",
            "category": "tightness_audit",
            "op_range": f"{rwin['op_range'][0]}..{rwin['op_range'][1]}",
            "primary_metric": "uncond_3q_ops",
            "observed_value": int(rwin["uncond_3q"]),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": (
                "All 7 sub-blocks + 42 routers (7/lane) proven tight over 3,133,452 inputs"
            ),
            "verdict": "TIGHT",
            "notes": "Exact invariants verified over all 3,133,452 addresses; sole duplicate CCX required by 2-ancilla bottleneck.",
        },
        {
            "audit_id": "mbuc_14x_carry_loop",
            "category": "tightness_audit",
            "op_range": f"{mbuc['op_range'][0]}..{mbuc['op_range'][1]}",
            "primary_metric": "bellman_opt_total_ccx",
            "observed_value": float(mbuc["bellman_mdp_opt_total_ccx"]),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": (
                f"Bellman MDP optimal: {mbuc['bellman_mdp_opt_uncompute_ccx']} uncompute CCX + "
                f"{mbuc['bellman_mdp_opt_total_ccx'] - mbuc['bellman_mdp_opt_uncompute_ccx']:.1f} compute = "
                f"{mbuc['bellman_mdp_opt_total_ccx']} total CCX"
            ),
            "verdict": "GLOBALLY_OPTIMAL",
            "notes": "Dynamic-programming carry loop matches exact Bellman MDP lower bound.",
        },
        {
            "audit_id": "five_cycle_transvections",
            "category": "tightness_audit",
            "op_range": f"{five['op_range'][0]}..{five['op_range'][1]}",
            "primary_metric": "current_cswaps",
            "observed_value": int(five["current_cswaps"]),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": (
                f"GL(4,F2) search found {five['gl4_f2_search']['best_cov5']} covers "
                f"(found5={five['gl4_f2_search']['found5']}, found6={five['gl4_f2_search']['found6']})"
            ),
            "verdict": "TIGHT",
            "notes": "7 CSWAPs per 5-cycle cannot be compressed via GL(4,F2) transvections.",
        },
        {
            "audit_id": "multi_toffoli_single_hmr_anf",
            "category": "tightness_audit",
            "op_range": "22204..24107",
            "primary_metric": "max_anf_degree",
            "observed_value": int(max_anf_deg),
            "random_sample_outcome": "n/a",
            "exhaustive_3133452_outcome": (
                f"{len(anf)} blocks have ANF deg 4-{max_anf_deg} "
                f"({b1380_nz:,} and {b1403_nz:,} nonzero inputs on b1380/b1403)"
            ),
            "verdict": "TIGHT_ANF_LOWER_BOUND",
            "notes": "Algebraic normal form degree 4-6 enforces >=3-4 T/CCX lower bounds.",
        },
        {
            "audit_id": "global_deferred_clifford_sweep",
            "category": "tightness_audit",
            "op_range": "9546..35474",
            "primary_metric": "valid_0t_replacements",
            "observed_value": valid_0t,
            "random_sample_outcome": "2 false positives under 2k-10k random shots",
            "exhaustive_3133452_outcome": (
                f"{valid_0t} valid 0-T replacements across all 3,133,452 inputs (LB delta={lb_delta})"
            ),
            "verdict": "ZERO_GAIN_VERIFIED",
            "notes": (
                "Full-domain verification eliminates every random-sample false positive; "
                f"worst_x={base['worst_x']}, min_margin={base['min_margin']:,}."
            ),
        },
    ]


def build_dfthc_cliff_rows(receipt_paths: list[Path]) -> list[dict]:
    if len(receipt_paths) != len(PROBE_SPECS):
        raise ValueError(
            f"Expected {len(PROBE_SPECS)} DFTHC receipt JSONs, got {len(receipt_paths)}"
        )
    rows: list[dict] = []
    for (probe_id, source_family), path in zip(PROBE_SPECS, receipt_paths, strict=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        r_dim, b_dim, c_dim = (int(x) for x in data["shape"])
        m = data["official_metrics"]
        sc = data["spinfree_costs"]
        brot = int(data.get("brot", sc["brot"]))
        passes = int(bool(data["passes_official_gates"]))
        err1 = float(m["error_1"])
        err2 = float(m["error_2"])
        lam = float(m["Lambda"])
        egap = float(m["E_gap"])
        leff = float(m["lambda_eff"])
        t_tot = float(sc["T_total"])
        q_tot = int(sc["Q_total"])
        trunc = data.get("truncation")
        trace_kept = (
            round(float(trunc["trace_kept_mean"]), 6)
            if isinstance(trunc, dict) and trunc.get("trace_kept_mean") is not None
            else ""
        )
        if passes:
            dom_fail = "none"
        elif source_family == "compact_rank9_b_trunc":
            dom_fail = "b_rank_and_7bit_quant_blowup"
        else:
            fails = []
            if err1 >= DFTHC_ERR_GATE:
                fails.append("error_1>=0.02")
            if err2 >= DFTHC_ERR_GATE:
                fails.append("error_2>=0.02")
            if lam <= 49.0:
                fails.append("Lambda<=49")
            if egap <= 3.914898:
                fails.append("E_gap<=3.914898")
            dom_fail = " & ".join(fails) if fails else "unknown_gate"
        rows.append(
            {
                "probe_id": probe_id,
                "source_family": source_family,
                "R": r_dim,
                "B": b_dim,
                "C": c_dim,
                "brot": brot,
                "passes_official_gates": passes,
                "error_1": round(err1, 6),
                "error_2": round(err2, 6),
                "Lambda": round(lam, 6),
                "E_gap_ha": round(egap, 6),
                "lambda_eff": round(leff, 6),
                "T_total": round(t_tot, 2),
                "Q_total": q_tot,
                "trace_kept_mean": trace_kept,
                "dominant_failure": dom_fail,
            }
        )
    return rows


def fix_dqi_csv(v1_csv: Path, out_csv: Path) -> tuple[float, float, float]:
    rows = read_csv(v1_csv)
    if not rows:
        raise ValueError(f"Empty DQI CSV: {v1_csv}")
    fieldnames = list(rows[0].keys())
    k0_row = next((r for r in rows if int(r["k_failures"]) == 0), None)
    if k0_row is None:
        raise ValueError("Missing k_failures==0 row in DQI CSV")
    eps0 = float(k0_row["eps_plus_clopper_pearson"])
    r0 = repetition_overhead(eps0)
    r1 = r0
    out_rows: list[dict] = []
    for r in rows:
        nr = dict(r)
        k = int(nr["k_failures"])
        passes = int(nr["passes_eps_gate"])
        eps = float(nr["eps_plus_clopper_pearson"])
        if passes == 1 and eps < 1.0 / 16.0:
            rfac = repetition_overhead(eps)
            mult = rfac / r0
            nr["repetition_factor_R"] = repr(rfac)
            nr["score_multiplier_vs_clean"] = repr(mult)
            nr["illustrative_cost_at_ref_Q2T"] = repr(REF_DQI * mult)
            if k == 1:
                r1 = rfac
        else:
            nr["repetition_factor_R"] = "nan"
            nr["score_multiplier_vs_clean"] = "nan"
            nr["illustrative_cost_at_ref_Q2T"] = "nan"
        out_rows.append(nr)
    write_csv(out_csv, fieldnames, out_rows)
    return eps0, r0, r1 / r0


def render_figure(
    invsqrt_rows: list[dict],
    dfthc_rows: list[dict],
    fig_out: Path,
) -> None:
    plt.rcParams.update(
        {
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
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: DFTHC-SOS Truncation Cliffs vs 0.02 Hard Gate (log y)
    labels = []
    for r in dfthc_rows:
        pid = str(r["probe_id"])
        if pid == "sample_C45_pass":
            labels.append("Sample\n[65,60,45]\nPASS")
        elif "B95" in pid:
            labels.append("R=9, B'=95\nC=45 (7-bit)\nFAIL")
        else:
            labels.append(f"R=9, B=127\nC={r['C']} (7-bit)\nFAIL")

    err1 = np.array([float(r["error_1"]) for r in dfthc_rows])
    err2 = np.array([float(r["error_2"]) for r in dfthc_rows])
    passes = np.array([int(r["passes_official_gates"]) for r in dfthc_rows])
    x = np.arange(len(dfthc_rows))
    w = 0.36

    b1 = ax1.bar(
        x - w / 2,
        err1,
        width=w,
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.7,
        label="error_1 (1-body, Ha)",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        err2,
        width=w,
        color="#f97316",
        edgecolor="#9a3412",
        linewidth=0.7,
        label="error_2 (2-body, Ha)",
        zorder=3,
    )
    ax1.axhline(
        DFTHC_ERR_GATE,
        color="#dc2626",
        linestyle="--",
        linewidth=1.9,
        zorder=4,
        label="Hard Gate: 0.02 Ha (strict)",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.0014, 4.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("Reconstruction Error (Ha, log scale)")
    ax1.set_title(
        "A. DFTHC-SOS (FeMoCo76o113e) Truncation Cliffs vs 0.02 Gate",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    for i in range(len(dfthc_rows)):
        ax1.text(
            x[i] - w / 2,
            err1[i] * 1.15,
            f"{err1[i]:.3f}" if err1[i] >= 0.01 else f"{err1[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#1e3a8a",
            fontweight="bold",
        )
        ax1.text(
            x[i] + w / 2,
            err2[i] * 1.15,
            f"{err2[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#9a3412",
            fontweight="bold",
        )

    # Highlight C=45 pass badge
    ax1.axvspan(-0.48, 0.48, color="#dcfce7", alpha=0.55, zorder=0)
    ax1.text(
        0,
        0.00168,
        "STRICT PASS",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color="#166534",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#bbf7d0", "edgecolor": "#16a34a", "lw": 0.8},
    )

    # Callout for C=44 99.76% trace trap
    c44_trace = float(dfthc_rows[1]["trace_kept_mean"]) * 100.0
    ax1.annotate(
        f"C=44 keeps {c44_trace:.2f}% trace\nyet FAILS err2 ({err2[1]:.4f} > 0.02)",
        xy=(1 + w / 2, err2[1]),
        xytext=(1.7, 0.145),
        fontsize=7.9,
        color="#7c2d12",
        ha="center",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ffedd5", "edgecolor": "#ea580c", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.1, "connectionstyle": "arc3,rad=0.12"},
        zorder=5,
    )

    # Callout for B'=95 blowup
    ax1.annotate(
        "7-bit quant cliff\n(1.476 / 0.320 Ha)",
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
    b1385_row = next(r for r in invsqrt_rows if r["audit_id"] == "fp_trap_b1385_carry_overflow")
    b474_row = next(r for r in invsqrt_rows if r["audit_id"] == "fp_trap_b474_ccz_boundary")
    b1385_n = int(float(b1385_row["observed_value"]))
    # Parse b474 & ccz counts verbatim from outcome string ("FAIL 125 (b474) + 39 (ccz) ...")
    outcome_str = str(b474_row["exhaustive_3133452_outcome"])
    b474_n = int(outcome_str.split("FAIL ")[1].split(" (b474)")[0])
    ccz_n = int(outcome_str.split("+ ")[1].split(" (ccz)")[0])

    trap_labels = [
        "ccz_10663\n(boundary window)",
        "b474_at_9545\n(boundary window)",
        "b1385_at_23906\n(q34==1 carry bug)",
    ]
    random_caught = np.array([0.0, 0.0, 0.0])
    full_caught = np.array([float(ccz_n), float(b474_n), float(b1385_n)])
    y = np.arange(len(trap_labels))
    h = 0.34

    ax2.barh(
        y + h / 2,
        random_caught,
        height=h,
        color="#22c55e",
        edgecolor="#15803d",
        label="Uniform random shots (2k–10.2k): 0 caught",
        zorder=3,
    )
    ax2.barh(
        y - h / 2,
        full_caught,
        height=h,
        color="#dc2626",
        edgecolor="#7f1d1d",
        label="Exhaustive 3,133,452-input audit: FAIL",
        zorder=3,
    )

    for i, fc in enumerate(full_caught):
        shot_txt = "0 / 2,048 (FALSE PASS)" if i == 2 else "0 / 10,240 (FALSE PASS)"
        ax2.text(5.5, y[i] + h / 2, shot_txt, va="center", ha="left", fontsize=8.0, color="#166534", fontweight="bold")
        detail = (
            f"{int(fc)} fails (first x=4,617)"
            if i == 2
            else f"{int(fc)} fails in [0x300000..0x3000ff]"
        )
        ax2.text(fc + 5.5, y[i] - h / 2, detail, va="center", ha="left", fontsize=8.0, color="#991b1b", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(trap_labels, fontsize=9.0)
    ax2.set_xlim(0, 415)
    ax2.set_ylim(-1.45, 2.75)
    ax2.set_xlabel("Failing Input Addresses Detected (of 3,133,452)")
    ax2.set_title(
        "B. InvSqrt Random-Sampling False Positives vs Full 3.13M Audit",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.92)

    tightness_summary = (
        "7 Exhaustive Tightness Audits (all 3,133,452 inputs, 0 valid 0-T edits):\n"
        "• Qubit 36→35: 6,776 peak ops, 0 F2 deps (~+400 T vs 47.2 break-even)\n"
        "• Region 6 exact DP: 7.0625 T/shot optimal (2.30M states)\n"
        "• Rotations LP: 33/33 tight (drop rot16 fails at x=1,493,566)\n"
        "• MBUC carry loop: 9.25 CCX Bellman optimal | 5-cycle: 14 CSWAPs tight\n"
        "• 5 HMR blocks: ANF deg 4–6 | Full sweep: LB delta = 0.0"
    )
    ax2.text(
        0.5,
        0.025,
        tightness_summary,
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.15,
        color="#1e293b",
        linespacing=1.32,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#eff6ff", "edgecolor": "#3b82f6", "lw": 0.9},
        zorder=5,
    )

    fig.suptitle(
        "Google QCC Verifier Audit v2 — Truncation Cliffs & Sampling False-Positive Traps",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build QCC v2 audit CSVs and dual-panel PNG.")
    parser.add_argument("--invsqrt-json", type=Path, default=None)
    parser.add_argument("--dfthc-receipts", type=Path, nargs="*", default=None)
    parser.add_argument("--v1-dqi-csv", type=Path, default=None)
    parser.add_argument("--dqi-out", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fig-out", type=Path, required=True)
    parser.add_argument("--from-csvs", action="store_true")
    args = parser.parse_args()

    inv_csv = args.out_dir / "qcc_invsqrt_3m_audit.csv"
    dft_csv = args.out_dir / "qcc_dfthc_truncation_cliff.csv"

    if args.from_csvs:
        inv_rows = read_csv(inv_csv)
        dft_rows = read_csv(dft_csv)
    else:
        if args.invsqrt_json is None or not args.dfthc_receipts:
            parser.error("--invsqrt-json and --dfthc-receipts are required unless --from-csvs is set")
        summary = json.loads(args.invsqrt_json.read_text(encoding="utf-8"))
        inv_rows = build_invsqrt_audit_rows(summary)
        dft_rows = build_dfthc_cliff_rows(args.dfthc_receipts)
        write_csv(inv_csv, INVSQRT_FIELDS, inv_rows)
        write_csv(dft_csv, DFTHC_FIELDS, dft_rows)
        print(f"Wrote {inv_csv} ({len(inv_rows)} rows)")
        print(f"Wrote {dft_csv} ({len(dft_rows)} rows)")

    if args.v1_dqi_csv is not None:
        dqi_out = args.dqi_out or (args.out_dir / "dqi_clopper_pearson_sensitivity.csv")
        eps0, r0, k1_mult = fix_dqi_csv(args.v1_dqi_csv, dqi_out)
        print(
            f"Wrote {dqi_out} | eps_plus(0)={eps0:.12f} | R(0)={r0:.9f} | "
            f"k1/k0={k1_mult:.6f} (+{(k1_mult - 1.0) * 100.0:.3f}%)"
        )

    render_figure(inv_rows, dft_rows, args.fig_out)
    print(f"Wrote {args.fig_out} ({args.fig_out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
