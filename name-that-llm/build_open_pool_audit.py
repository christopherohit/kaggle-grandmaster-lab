#!/usr/bin/env python3
"""Build metadata-only Open Pool v22 audit CSVs and dual-panel diagnostic chart.

Reads strictly non-text metadata columns from an Open Pool v22 Parquet file
(derived from public `crtproduction/name-that-llm-open-pool`, 478,404 rows,
84 sources) and emits aggregate CSVs with zero raw prompt/completion text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METADATA_COLS = [
    "model",
    "lab",
    "source_dataset",
    "gen_reasoning",
    "flag_kb_proxy",
    "flag_kb_proxy_after_ruling",
    "flag_near_train_prompt",
    "flag_train_prompt_regen",
    "match_weight",
    "w_both",
    "w",
]


def build_model_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby("model", sort=True):
        lab_vals = g["lab"].dropna().astype(str).mode()
        lab = lab_vals.iloc[0] if len(lab_vals) else "unknown"
        n_rows = int(len(g))
        kb_cnt = int(g["flag_kb_proxy"].fillna(False).astype(bool).sum())
        kb_after = int(g["flag_kb_proxy_after_ruling"].fillna(False).astype(bool).sum())
        near_cnt = int(g["flag_near_train_prompt"].fillna(False).astype(bool).sum())
        regen_cnt = int(g["flag_train_prompt_regen"].fillna(False).astype(bool).sum())
        mw = g["match_weight"].astype(float)
        wb = g["w_both"].astype(float)
        w = g["w"].astype(float)
        rows.append(
            {
                "model": str(model),
                "lab": lab,
                "n_rows": n_rows,
                "n_sources": int(g["source_dataset"].nunique(dropna=True)),
                "flag_kb_proxy_count": kb_cnt,
                "flag_kb_proxy_pct": round(100.0 * kb_cnt / max(1, n_rows), 4),
                "flag_kb_proxy_after_ruling_count": kb_after,
                "flag_near_train_prompt_count": near_cnt,
                "flag_train_prompt_regen_count": regen_cnt,
                "match_weight_mean": round(float(mw.mean()), 6),
                "match_weight_median": round(float(mw.median()), 6),
                "w_both_mean": round(float(wb.mean()), 6),
                "w_both_median": round(float(wb.median()), 6),
                "w_mean": round(float(w.mean()), 6),
                "w_p25": round(float(w.quantile(0.25)), 6),
                "w_median": round(float(w.median()), 6),
                "w_p75": round(float(w.quantile(0.75)), 6),
            }
        )
    return pd.DataFrame(rows)


def build_kimi_strata(df: pd.DataFrame) -> pd.DataFrame:
    kimi = df[df["model"] == "kimi-k3"].copy()
    if kimi.empty:
        raise ValueError("No kimi-k3 rows found in Open Pool metadata")
    total_kimi = int(len(kimi))
    kimi["gen_reasoning"] = (
        kimi["gen_reasoning"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", "empty")
    )
    rows = []
    for mode, g in kimi.groupby("gen_reasoning", sort=True):
        n_rows = int(len(g))
        mw = g["match_weight"].astype(float)
        wb = g["w_both"].astype(float)
        w = g["w"].astype(float)
        rows.append(
            {
                "gen_reasoning": str(mode),
                "n_rows": n_rows,
                "share_pct": round(100.0 * n_rows / max(1, total_kimi), 4),
                "flag_kb_proxy_count": int(g["flag_kb_proxy"].fillna(False).astype(bool).sum()),
                "flag_near_train_prompt_count": int(
                    g["flag_near_train_prompt"].fillna(False).astype(bool).sum()
                ),
                "match_weight_mean": round(float(mw.mean()), 6),
                "match_weight_median": round(float(mw.median()), 6),
                "w_both_mean": round(float(wb.mean()), 6),
                "w_mean": round(float(w.mean()), 6),
                "w_p25": round(float(w.quantile(0.25)), 6),
                "w_median": round(float(w.median()), 6),
                "w_p75": round(float(w.quantile(0.75)), 6),
            }
        )
    out = pd.DataFrame(rows).sort_values("w_median", ascending=False).reset_index(drop=True)
    return out


def render_audit_figure(
    model_df: pd.DataFrame,
    kimi_df: pd.DataFrame,
    total_rows: int,
    total_sources: int,
    fig_out: Path,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 7.0), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # Left panel: kimi-k3 median w by gen_reasoning
    kd = kimi_df.sort_values("w_median", ascending=True).reset_index(drop=True)
    bar_colors = []
    for m in kd["gen_reasoning"]:
        if m == "high":
            bar_colors.append("#0f766e")
        elif m == "off":
            bar_colors.append("#dc2626")
        else:
            bar_colors.append("#64748b")

    y_pos = np.arange(len(kd))
    axes[0].barh(y_pos, kd["w_median"], color=bar_colors, edgecolor="#0f172a", linewidth=0.5, height=0.62)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(kd["gen_reasoning"], fontweight="bold")
    axes[0].set_xlim(0, 1.52)
    axes[0].set_xlabel("Median Combined Sample Weight (w)")
    axes[0].set_title(
        f"A. kimi-k3 Weight Cliff by gen_reasoning (n = {int(kd['n_rows'].sum()):,})",
        fontweight="bold",
        pad=10,
    )
    high_w = float(kd.loc[kd["gen_reasoning"] == "high", "w_median"].iloc[0])
    off_w = float(kd.loc[kd["gen_reasoning"] == "off", "w_median"].iloc[0])
    ratio = high_w / max(1e-9, off_w)
    for idx, row in kd.iterrows():
        label = f"{row['w_median']:.3f}  ({row['share_pct']:.1f}%, n={int(row['n_rows']):,})"
        axes[0].text(row["w_median"] + 0.025, idx, label, va="center", fontsize=8.4, color="#0f172a")
    off_idx = int(kd.index[kd["gen_reasoning"] == "off"][0])
    axes[0].annotate(
        f"{ratio:.1f}x median w drop\nhigh ({high_w:.3f}) -> off ({off_w:.3f})",
        xy=(0.79, off_idx),
        xytext=(0.90, off_idx),
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.3},
    )

    # Right panel: 18-model flag_kb_proxy_pct, after_ruling_pct & near_train_prompt count
    md = model_df.copy()
    md["after_ruling_pct"] = 100.0 * md["flag_kb_proxy_after_ruling_count"] / md["n_rows"].clip(lower=1)
    md = md.sort_values("flag_kb_proxy_pct", ascending=True).reset_index(drop=True)
    y_m = np.arange(len(md))
    axes[1].barh(
        y_m,
        md["flag_kb_proxy_pct"],
        color="#f59e0b",
        edgecolor="#92400e",
        linewidth=0.4,
        height=0.68,
        label="flag_kb_proxy (%)",
    )
    axes[1].barh(
        y_m,
        md["after_ruling_pct"],
        color="#b91c1c",
        edgecolor="#7f1d1d",
        linewidth=0.4,
        height=0.68,
        label="flag_kb_proxy_after_ruling (%)",
    )
    max_pct = max(35.0, float(md["flag_kb_proxy_pct"].max()) * 1.38)
    axes[1].set_xlim(0, max_pct)
    axes[1].set_yticks(y_m)
    axes[1].set_yticklabels(md["model"], fontsize=8.4)
    axes[1].set_xlabel("Share of Model Rows Flagged (%)")
    axes[1].set_title(
        f"B. Open Pool v22 Risk Flags Across 18 Models ({total_rows:,} rows, {total_sources} sources)",
        fontweight="bold",
        pad=10,
    )
    for idx, row in md.iterrows():
        near = int(row["flag_near_train_prompt_count"])
        txt = f"{row['flag_kb_proxy_pct']:.1f}% | near_train={near:,}"
        axes[1].text(row["flag_kb_proxy_pct"] + 0.5, idx, txt, va="center", fontsize=7.6, color="#0f172a")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Name That LLM — Open Pool v22 Metadata Quality & Leakage Audit (Zero Raw Text)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "Derived strictly from non-text metadata of public crtproduction/name-that-llm-open-pool; zero competition or pool text included.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.025, 1, 0.955])
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_out, dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate metadata-only Open Pool v22 audit CSVs & figure.")
    parser.add_argument(
        "--pool-parquet",
        type=Path,
        default=Path("ext_open_pool/ntl_open_pool.parquet"),
        help="Path to Open Pool v22 parquet file (metadata columns only are read).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="Output directory for the two audit CSVs.",
    )
    parser.add_argument(
        "--fig-out",
        type=Path,
        default=Path("../assets/ntl_open_pool_v22_audit.png"),
        help="Output path for the dual-panel PNG figure.",
    )
    parser.add_argument(
        "--from-csvs",
        action="store_true",
        help="Re-render the dual-panel PNG directly from existing audit CSVs in --out-dir.",
    )
    parser.add_argument(
        "--total-sources",
        type=int,
        default=84,
        help="Upstream distinct source count shown in figure title when using --from-csvs.",
    )
    args = parser.parse_args()

    p_model = args.out_dir / "open_pool_v22_18model_audit.csv"
    p_kimi = args.out_dir / "open_pool_kimi_k3_reasoning_strata.csv"

    if args.from_csvs:
        model_df = pd.read_csv(p_model)
        kimi_df = pd.read_csv(p_kimi)
        total_rows = int(model_df["n_rows"].sum())
        total_sources = int(args.total_sources)
        render_audit_figure(model_df, kimi_df, total_rows, total_sources, args.fig_out)
        print(f"Re-rendered {args.fig_out} ({args.fig_out.stat().st_size:,} bytes) from CSVs")
        return 0

    import pyarrow.parquet as pq
    table = pq.read_table(args.pool_parquet, columns=METADATA_COLS)
    df = table.to_pandas()
    total_rows = int(len(df))
    total_sources = int(df["source_dataset"].nunique(dropna=True))

    model_df = build_model_audit(df)
    kimi_df = build_kimi_strata(df)

    if len(model_df) != 18:
        raise AssertionError(f"Expected 18 models, got {len(model_df)}")
    if len(kimi_df) != 7:
        raise AssertionError(f"Expected 7 kimi-k3 strata, got {len(kimi_df)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(p_model, index=False, encoding="utf-8")
    kimi_df.to_csv(p_kimi, index=False, encoding="utf-8")

    render_audit_figure(model_df, kimi_df, total_rows, total_sources, args.fig_out)

    print(f"Total rows={total_rows:,} | sources={total_sources}")
    print(
        f"flag_kb_proxy={int(model_df['flag_kb_proxy_count'].sum()):,} "
        f"({100.0 * model_df['flag_kb_proxy_count'].sum() / total_rows:.2f}%)"
    )
    print(
        f"flag_kb_proxy_after_ruling={int(model_df['flag_kb_proxy_after_ruling_count'].sum()):,} "
        f"({100.0 * model_df['flag_kb_proxy_after_ruling_count'].sum() / total_rows:.2f}%)"
    )
    print(
        f"flag_near_train_prompt={int(model_df['flag_near_train_prompt_count'].sum()):,} "
        f"({100.0 * model_df['flag_near_train_prompt_count'].sum() / total_rows:.2f}%)"
    )
    print(
        f"flag_train_prompt_regen={int(model_df['flag_train_prompt_regen_count'].sum()):,}"
    )
    print(f"Wrote {p_model} ({len(model_df)} rows, {len(model_df.columns)} cols)")
    print(f"Wrote {p_kimi} ({len(kimi_df)} rows, {len(kimi_df.columns)} cols)")
    print(f"Wrote {args.fig_out} ({args.fig_out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
