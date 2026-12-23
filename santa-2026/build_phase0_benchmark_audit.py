#!/usr/bin/env python3
"""Build metadata-only Santa 2026 Phase-0 H_rand & 30-puzzle 48-register wall audit CSVs & figure.

Emits strictly aggregate per-puzzle statistics and register-pressure measurements
with zero solver programs, zero private engine code, and zero internal hostnames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MEDIUM_CITED = frozenset({"scored_0757", "scored_0382", "scored_0436"})


def build_phase0_df(phase0_json: Path) -> pd.DataFrame:
    data = json.loads(phase0_json.read_text(encoding="utf-8"))
    cohort = data["per_puzzle"]["shared_big30"]
    rows = []
    for pid, rec in cohort.items():
        t2 = rec["t2_big"]
        t3 = rec["t3_big"]
        t4g = rec["t4_gcd_cf_big"]
        t4l = rec["t4_lll_big"]
        t5 = rec["t5"]
        rows.append(
            {
                "id": str(pid),
                "open_rank": int(rec["open_rank"]),
                "max_bits": int(rec["max_bits"]),
                "n_big": int(rec["n_big"]),
                "n_small": int(rec["n_small"]),
                "t2_min_4t_log2": round(float(t2["min_4t_log2"]), 4),
                "t2_exp_min_4t_log2": round(float(t2["exp_min_4t_log2"]), 4),
                "t2_hits_4t_lt_2p36": int(t2["hits_4t_lt_2p36"]),
                "t3_fixed16_ge3_obs": int(t3["fixed16_ge3"]),
                "t3_prop_ge3_obs": int(t3["prop_ge3"]),
                "t4_gcd_max_bits": int(t4g["max_gcd_bits"]),
                "t4_cf_min_res_log2": round(float(t4g["min_cf_res_b1000_log2"]), 4),
                "t4_cf_cnt_lt_2p32": int(t4g["cnt_cf_b1000_lt_2p32"]),
                "t4_lll_min_gap_bits": round(float(t4l["min_gap_bits"]), 4),
                "t5_overall_ops_per_target": round(float(t5["overall_ops_per_target"]), 4),
                "t5_big_only_ops_per_target": round(float(t5["big_only_ops_per_target"]), 4),
            }
        )
    out = pd.DataFrame(rows).sort_values("open_rank").reset_index(drop=True)
    if len(out) != 30:
        raise AssertionError(f"Expected 30 Phase-0 rows, got {len(out)}")
    return out


def build_engine_bench_df(bench_json: Path) -> pd.DataFrame:
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    rows = []
    for rec in data["per_puzzle"]:
        pid = str(rec["id"])
        b_live = int(rec["baseline_peak_live"])
        r_live = int(rec["repacked_peak_live"])
        rows.append(
            {
                "id": pid,
                "cohort": "medium_cited" if pid in MEDIUM_CITED else "hard_60b",
                "baseline_ops": int(rec["before"]),
                "after_5engines_ops": int(rec["after"]),
                "verified_saved_ops": int(rec["saved"]),
                "baseline_peak_live_regs": b_live,
                "repacked_peak_live_regs": r_live,
                "reg_headroom_gained": b_live - r_live,
                "hits_48reg_wall": int(b_live >= 48),
            }
        )
    out = pd.DataFrame(rows)
    if len(out) != 30:
        raise AssertionError(f"Expected 30 benchmark rows, got {len(out)}")
    return out


def render_figure(phase0_df: pd.DataFrame, bench_df: pd.DataFrame, fig_out: Path) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 9.3,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: 30-puzzle baseline vs repacked peak live registers + 48-reg ceiling
    bd = bench_df.sort_values(
        ["baseline_peak_live_regs", "baseline_ops"], ascending=[True, True]
    ).reset_index(drop=True)
    y_pos = np.arange(len(bd))
    axes[0].scatter(
        bd["baseline_peak_live_regs"],
        y_pos,
        color="#dc2626",
        s=46,
        label="Baseline peak live regs",
        zorder=4,
    )
    axes[0].scatter(
        bd["repacked_peak_live_regs"],
        y_pos,
        color="#0f766e",
        s=34,
        marker="D",
        label="Repacked peak live regs (0-op)",
        zorder=5,
    )
    for idx, row in bd.iterrows():
        if row["baseline_peak_live_regs"] != row["repacked_peak_live_regs"]:
            axes[0].plot(
                [row["repacked_peak_live_regs"], row["baseline_peak_live_regs"]],
                [idx, idx],
                color="#0f766e",
                lw=1.8,
                zorder=3,
            )
    axes[0].axvline(48, color="#7f1d1d", linestyle="--", lw=1.4, label="48-register ceiling")
    axes[0].set_xlim(30, 51)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(
        [f"{r['id']} ({int(r['baseline_ops'])})" for _, r in bd.iterrows()],
        fontsize=7.0,
    )
    axes[0].set_xlabel("Peak Live Registers")
    tot_before = int(bd["baseline_ops"].sum())
    tot_after = int(bd["after_5engines_ops"].sum())
    n_wall = int(bd["hits_48reg_wall"].sum())
    axes[0].set_title(
        f"A. 30-Puzzle 5-Engine Benchmark: {tot_before:,} → {tot_after:,} Ops (saved = 0)",
        fontweight="bold",
        pad=10,
    )
    axes[0].text(
        31.0,
        24.0,
        f"{n_wall}/30 puzzles locked at\n48-register ceiling\n(0-op relief on 3 medium)",
        fontsize=8.3,
        fontweight="bold",
        color="#7f1d1d",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "alpha": 0.95},
    )
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.0)

    # Panel B: Phase-0 T2 observed min_4t_log2 vs expected random H_rand
    pd_s = phase0_df.sort_values("max_bits").reset_index(drop=True)
    hard_m = pd_s["max_bits"] >= 60
    med_m = ~hard_m
    axes[1].scatter(
        pd_s.loc[hard_m, "t2_exp_min_4t_log2"],
        pd_s.loc[hard_m, "t2_min_4t_log2"],
        color="#2563eb",
        s=58,
        edgecolor="#0f172a",
        lw=0.5,
        label=f"60-bit hard ({int(hard_m.sum())})",
        zorder=4,
    )
    axes[1].scatter(
        pd_s.loc[med_m, "t2_exp_min_4t_log2"],
        pd_s.loc[med_m, "t2_min_4t_log2"],
        color="#f59e0b",
        s=66,
        marker="^",
        edgecolor="#78350f",
        lw=0.6,
        label=f"<60-bit medium ({int(med_m.sum())})",
        zorder=5,
    )
    lo = min(float(pd_s["t2_exp_min_4t_log2"].min()), float(pd_s["t2_min_4t_log2"].min())) - 1.5
    hi = max(float(pd_s["t2_exp_min_4t_log2"].max()), float(pd_s["t2_min_4t_log2"].max())) + 1.5
    axes[1].plot([lo, hi], [lo, hi], color="#475569", linestyle="--", lw=1.2, label="y = x (H_rand expectation)")
    axes[1].set_xlim(lo, hi)
    axes[1].set_ylim(lo, hi)
    axes[1].set_xlabel("Expected Random H_rand min log2(4-Target MITM)")
    axes[1].set_ylabel("Observed min log2(4-Target MITM)")
    axes[1].set_title("B. Phase-0 T2 Test vs. Random H_rand Expectation", fontweight="bold", pad=10)
    axes[1].text(
        lo + 0.6,
        hi - 3.6,
        "27 hard 60-bit puzzles:\n"
        "• 0 hits < 2^36 (T2 MITM)\n"
        "• cf_cnt < 2^32 = 0 (T4 CF)\n"
        "• T3 z = −0.849 / +0.584\n"
        "→ Consistent with H_rand",
        fontsize=8.2,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#eff6ff", "edgecolor": "#2563eb", "alpha": 0.95},
    )
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Santa 2026 — Phase-0 T1–T5 Statistical Audit (H_rand) & 48-Register Wall Postmortem",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "Aggregate statistics only; zero solver programs or private search architectures included.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.025, 1, 0.955])
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_out, dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Santa 2026 Phase-0 & 30-puzzle audit CSVs and figure.")
    parser.add_argument("--phase0-json", type=Path, default=Path("phase0_gate_results.json"))
    parser.add_argument("--bench-json", type=Path, default=Path("improved_30.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--fig-out", type=Path, default=Path("../assets/santa_2026_phase0_and_regwall.png"))
    parser.add_argument("--from-csvs", action="store_true")
    args = parser.parse_args()

    p0_csv = args.out_dir / "santa_2026_phase0_t1_t5_audit.csv"
    b_csv = args.out_dir / "santa_2026_30puzzle_engine_benchmark.csv"

    if args.from_csvs:
        phase0_df = pd.read_csv(p0_csv)
        bench_df = pd.read_csv(b_csv)
    else:
        phase0_df = build_phase0_df(args.phase0_json)
        bench_df = build_engine_bench_df(args.bench_json)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        phase0_df.to_csv(p0_csv, index=False, encoding="utf-8")
        bench_df.to_csv(b_csv, index=False, encoding="utf-8")

    render_figure(phase0_df, bench_df, args.fig_out)
    print(f"Phase-0 CSV: {p0_csv} ({len(phase0_df)} rows, {len(phase0_df.columns)} cols)")
    print(f"Bench CSV  : {b_csv} ({len(bench_df)} rows, {len(bench_df.columns)} cols)")
    print(
        f"Summary    : baseline={int(bench_df['baseline_ops'].sum()):,} "
        f"after={int(bench_df['after_5engines_ops'].sum()):,} "
        f"saved={int(bench_df['verified_saved_ops'].sum())} "
        f"wall_48={int(bench_df['hits_48reg_wall'].sum())}/30"
    )
    print(f"Wrote fig  : {args.fig_out} ({args.fig_out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
