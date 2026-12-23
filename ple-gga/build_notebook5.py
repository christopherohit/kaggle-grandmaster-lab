#!/usr/bin/env python3
"""Generate Public Notebook #5 (v2): PLE & GGA Harness Traps — Gate & Budget Checker (CPU, Internet OFF)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parent / "ple_gga_harness_eda.ipynb"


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
        """# PLE & GGA Harness Traps: Gate & Budget Checker (CPU)

**Forkable, zero-leakage diagnostic kit** for:
- [Physical Engineering's Last Exam (PLE)](https://www.kaggle.com/competitions/physical-engineerings-last-exam) — **public `google-research/ple` metadata only** (`8320f040`, 29 dev of 85 total)
- [Generalist Gaming Agent (GGA)](https://www.kaggle.com/competitions/generalist-gaming-agent) — **public timing grid & `off_line` anchor only**

### 4 High-Impact Harness Traps Documented in Dataset v2
1. **PLE MCP-state & double-prefix exports:** **`12 / 29`** rubric tasks export `/app/tools/.apps_data/` (not just `/filesystem/`), and **`4 / 29`** tasks (`eor-review-corrections`, `foundation-strategy`, `frame-extension-method`, `lv-cable-sizing`) accept double-nested `/filesystem/filesystem/.../output/submission.zip`.
2. **PLE `G = 0` hard-gate cliff & `final_message`-only zeros:** On **`15 / 29`** `checks`/`checks-judge` tasks, one hard failure forces `G = 0` (capping `s ≤ 0.40`), and shipping only `final_message.md` scores **`0`**.
3. **PLE `HTTP 400` API footguns:** `gemini-4-argon` rejects `thinkingBudget` (even `0`), `claude-opus-5-5` rejects `temperature`, `top_p`, `top_k`, and `tool_choice="required"` (and requires `API_FORCE_IDLE_TIMEOUT=0` + explicit `ephemeral` cache breakpoints), and all 8 `google-cloud/<id>` models reject provider-hosted tools.
4. **GGA `20 fps` vs `5.0 Hz` decision grid (fixed in v2):** The browser game advances at `20 fps` while `Agent.step` ticks every `200 ms` (**`5.0 Hz`** — fixed from v1's `20 Hz` typo). At `1.25 s` inference delay, the `off_line` progress anchor collapses **`-85.7%`** (`0.825 → 0.118`).

| Setting | Value |
| --- | --- |
| Hardware | CPU only (`< 20s`) |
| Internet | OFF |
| Dataset attach | `ple-gga-agent-harness-benchmark-atlas` (v2, `Usability 10.00 / 10`) |
| Private data | **None** — zero private harness code, zero dev scores, zero hidden games |"""
    )

    code(
        """# === Cell 1: Drop-In User Config & Dataset v2 Loader ===
# Edit any of these after clicking "Copy & Edit" to validate your own setup:
USER_PLE_PAPER_CHECK = None  # e.g. {"p": 0.90, "G": 1, "O": 0.75, "O_naive": 0.25}
USER_GGA_ACTOR_DELAY_S = None  # e.g. 0.45
USER_ARTIFACT_SAMPLE = None  # optional dict for audit_ple_artifact_manifest()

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

candidates = list(Path("/kaggle/input").glob("**/ple_8_sponsored_models_matrix.csv"))
if candidates:
    ATLAS = candidates[0].parent
else:
    ATLAS = Path(".").resolve()

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".").resolve()

paths = {
    "catalogue": ATLAS / "ple_29_dev_task_catalogue.csv",
    "paper": ATLAS / "ple_paper_score_surface.csv",
    "latency": ATLAS / "gga_latency_action_budget.csv",
    "models": ATLAS / "ple_8_sponsored_models_matrix.csv",
    "limits": ATLAS / "ple_artifact_gate_limits.csv",
}
for name, p in paths.items():
    assert p.is_file(), f"Missing dataset file {name}: {p}"

catalogue = pd.read_csv(paths["catalogue"])
paper = pd.read_csv(paths["paper"])
latency = pd.read_csv(paths["latency"])
models_df = pd.read_csv(paths["models"])
limits_df = pd.read_csv(paths["limits"])

assert len(catalogue) == 29, f"Expected 29 PLE dev tasks, got {len(catalogue)}"
assert len(models_df) == 8, f"Expected 8 sponsored models, got {len(models_df)}"
grid_ref_hz = latency.loc[latency["control_mode"] == "grid_tick_reference", "effective_decision_hz"].unique()
assert np.allclose(grid_ref_hz, [5.0]), f"Expected fixed 5.0 Hz grid_tick_reference, got {grid_ref_hz}"

print("ATLAS_DIR:", ATLAS)
print("OUT_DIR:", OUT_DIR)
print("Loaded row counts:", {
    "catalogue": len(catalogue),
    "paper_surface": len(paper),
    "gga_latency": len(latency),
    "sponsored_models": len(models_df),
    "artifact_limits": len(limits_df),
})
print("Fixed grid_tick_reference effective_decision_hz:", grid_ref_hz.tolist())
"""
    )

    md(
        """## 1. Above-the-Fold Hero Chart: Official Metadata Traps & Fixed 5.0 Hz Latency Budget

Rebuilds **`ple_gga_traps_and_limits.png`** straight from Dataset v2 and saves it to `/kaggle/working/`."""
    )

    code(
        """fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.08, 1.0]}
)
fig.patch.set_facecolor("white")

disciplines = ["civil", "electrical", "mechanical", "structural"]
graders = [("rubric", "#8b5cf6"), ("checks", "#0ea5e9"), ("checks-judge", "#ec4899")]
x = np.arange(len(disciplines))
bottom = np.zeros(len(disciplines))
for gname, color in graders:
    vals = np.array(
        [((catalogue["discipline"] == d) & (catalogue["grading_type"] == gname)).sum() for d in disciplines],
        dtype=float,
    )
    ax1.bar(x, vals, bottom=bottom, width=0.58, color=color, edgecolor="white", linewidth=0.8, label=gname, zorder=3)
    for i, v in enumerate(vals):
        if v >= 1:
            ax1.text(x[i], bottom[i] + v / 2.0, str(int(v)), ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    bottom += vals

for i, tot in enumerate(bottom):
    ax1.text(x[i], tot + 0.25, f"n={int(tot)}", ha="center", va="bottom", fontweight="bold", fontsize=8.8, color="#0f172a")

ax1.set_xticks(x)
ax1.set_xticklabels([d.title() for d in disciplines], fontsize=9.8)
ax1.set_ylim(0, 12.6)
ax1.set_ylabel("Public Dev Tasks (total = 29 of 85)")
ax1.set_title("A. PLE 29 Dev Tasks: Grader Mix & Deliverable Traps", fontsize=11.5, fontweight="bold", pad=10)
ax1.grid(axis="x", visible=False)
ax1.legend(loc="upper right", fontsize=8.4, title="grading_type", title_fontsize=8.2, framealpha=0.92)

n_fm = int(catalogue["requires_final_message"].sum())
n_apps = int(catalogue["exports_apps_data_mcp"].sum())
n_dbl = int(catalogue["uses_double_filesystem_prefix"].sum())
n_gate = int(catalogue["paper_score_gate_applicable"].sum())
trap_txt = (
    "Official dev_set.yaml Harness Traps (commit 8320f040):\\n"
    f"• {n_apps}/29 rubric tasks export /app/tools/.apps_data/ (MCP state)\\n"
    f"• {n_dbl}/29 tasks accept /filesystem/filesystem/... double prefix\\n"
    f"• {n_gate}/29 checks/judge tasks: G=0 caps s ≤ 0.40; final_msg-only = 0\\n"
    f"• {n_fm}/29 rubric tasks require non-empty final_message.md"
)
ax1.text(
    0.5, 0.96, trap_txt, transform=ax1.transAxes,
    ha="center", va="top", fontsize=7.35, color="#1e293b", linespacing=1.32,
    bbox={"boxstyle": "round,pad=0.33", "facecolor": "#fef3c7", "edgecolor": "#d97706", "lw": 0.9},
    zorder=5,
)

live = latency[latency["control_mode"] == "live_actor"].sort_values("additional_delay_s")
delays = live["additional_delay_s"].to_numpy(dtype=float)
mult = live["delay_sensitivity_progress_mult"].to_numpy(dtype=float)
hz = live["effective_decision_hz"].to_numpy(dtype=float)

ax2.plot(delays, mult, color="#2563eb", marker="o", linewidth=2.2, markersize=5.5, label="Progress mult (off_line anchor)", zorder=4)
ax2.set_xlabel("Additional Actor Inference Delay (s)")
ax2.set_ylabel("Capped Progress Multiplier", color="#2563eb")
ax2.tick_params(axis="y", labelcolor="#2563eb")
ax2.set_ylim(0, 1.02)
ax2.set_xlim(-0.04, 1.32)

ax2r = ax2.twinx()
ax2r.plot(delays, hz, color="#ea580c", marker="s", linestyle="--", linewidth=2.0, markersize=5.0, label="Effective decision Hz", zorder=3)
ax2r.axhline(5.0, color="#64748b", linestyle=":", linewidth=1.2, label="Nominal 200 ms grid (5.0 Hz, fixed v2)")
ax2r.set_ylabel("Effective Decision Rate (Hz)", color="#ea580c")
ax2r.tick_params(axis="y", labelcolor="#ea580c")
ax2r.set_ylim(0, 6.2)

ax2.annotate(
    "0.0s: 0.825×\\n(4.0 Hz actor slot)",
    xy=(0.0, mult[0]), xytext=(0.14, 0.89), fontsize=7.6, color="#1e3a8a",
    arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.0},
    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#dbeafe", "edgecolor": "#2563eb", "lw": 0.7},
)
ax2.annotate(
    "1.25s: 0.118×\\n(-85.7% decay, 0.8 Hz)",
    xy=(1.25, mult[-1]), xytext=(0.74, 0.08), fontsize=7.6, color="#991b1b",
    arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fee2e2", "edgecolor": "#dc2626", "lw": 0.7},
)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, framealpha=0.92)
ax2.set_title("B. GGA Real-Time Latency Bottleneck (20 fps / 5.0 Hz Grid)", fontsize=11.5, fontweight="bold", pad=10)

fig.suptitle("PLE & GGA Agent Harness Atlas v2 — Official Metadata Traps & Latency Budget",
             fontsize=13.5, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
hero_png = OUT_DIR / "ple_gga_traps_and_limits.png"
fig.savefig(hero_png, dpi=150, facecolor="white")
plt.show()
print("Saved hero figure:", hero_png, f"({hero_png.stat().st_size:,} bytes)")

display(catalogue.loc[catalogue["uses_double_filesystem_prefix"] == 1, ["task_id", "discipline", "grading_type", "primary_deliverable_path"]])
"""
    )

    md(
        """## 2. Drop-In Checkers: `paper_score`, Artifact Preflight & GGA Latency Budget

Three pure-Python functions matching official `docs/rules.md`, `docs/artifacts.md`, and public GGA harness constants:
- `check_ple_paper_score(p, G, O, O_naive=0.0)`
- `audit_ple_artifact_manifest(task_files, final_messages, ...)` — catches `refused`, `task_scores_0` (case collisions, `>95 MiB`, `>64` depth, `final_message`-only on checks tasks), and warnings.
- `check_gga_latency_budget(actor_delay_s, fps=20, decision_ms=200, actor_slot_s=0.25)`"""
    )

    code(
        """def check_ple_paper_score(p: float, G: int, O: float, O_naive: float = 0.0) -> dict:
    assert 0.0 <= p <= 1.0 and G in (0, 1) and 0.0 <= O <= 1.0 and 0.0 <= O_naive < 1.0
    o_prime = float(np.clip((O - O_naive) / (1.0 - O_naive), 0.0, 1.0))
    s = 0.4 * p + 0.6 * float(G) * o_prime
    return {"p": p, "G": G, "O_prime": o_prime, "paper_score_s": s, "capped_by_G0": bool(G == 0)}


def audit_ple_artifact_manifest(
    task_files: dict[str, list[tuple[str, int]]],
    final_messages: dict[str, int],
    *,
    has_lfs_pointers: bool = False,
    repo_size_mib: float = 0.0,
) -> dict:
    \"\"\"Validate a simulated or exported PLE artifacts/ map against docs/artifacts.md limits.\"\"\"
    cat_map = catalogue.set_index("task_id").to_dict("index")
    refused, zeros, warnings = [], [], []
    if has_lfs_pointers:
        refused.append("Git LFS pointers detected in artifacts/")
    if repo_size_mib > 1024.0:
        refused.append(f"Repository {repo_size_mib:.1f} MiB exceeds 1024 MiB cap")
    elif repo_size_mib > 512.0:
        warnings.append(f"Repository {repo_size_mib:.1f} MiB exceeds 512 MiB warning threshold")

    total_bytes = sum(sz for flist in task_files.values() for _, sz in flist)
    total_files = sum(len(flist) for flist in task_files.values())
    if total_bytes > 512 * 1024 * 1024:
        refused.append(f"artifacts/ total {total_bytes / (1024**2):.1f} MiB > 512 MiB")
    if total_files > 10000:
        refused.append(f"artifacts/ total {total_files} files > 10,000")

    for tid, meta in cat_map.items():
        flist = task_files.get(tid, [])
        fm_bytes = int(final_messages.get(tid, 0))
        if tid not in task_files and fm_bytes == 0:
            warnings.append(f"{tid}: missing folder (scores 0)")
            continue
        t_bytes = sum(sz for _, sz in flist)
        if t_bytes > 256 * 1024 * 1024:
            zeros.append(f"{tid}: folder {t_bytes / (1024**2):.1f} MiB > 256 MiB")
        if len(flist) > 2000:
            zeros.append(f"{tid}: {len(flist)} files > 2,000")
        seen_lower = set()
        for rel, sz in flist:
            if sz > 95 * 1024 * 1024:
                zeros.append(f"{tid}: {rel} {sz / (1024**2):.1f} MiB > 95 MiB")
            parts = rel.split("/")
            if len(parts) > 64 or len(rel.encode("utf-8")) > 1024 or len(parts[-1].encode("utf-8")) > 255:
                zeros.append(f"{tid}: path/depth/filename limit violated: {rel}")
            low = rel.lower()
            if low in seen_lower:
                zeros.append(f"{tid}: case-collision path: {rel}")
            seen_lower.add(low)
        if not flist and fm_bytes == 0:
            zeros.append(f"{tid}: empty deliverable and empty final_message.md")
        elif not flist and fm_bytes > 0 and int(meta["requires_final_message"]) == 0:
            zeros.append(f"{tid}: final_message-only on checks/checks-judge task scores 0")
        if int(meta["requires_final_message"]) == 1 and fm_bytes == 0:
            warnings.append(f"{tid}: rubric task missing final_message.md")
        if fm_bytes > 1024 * 1024:
            warnings.append(f"{tid}: final_message.md > 1 MiB (will be truncated)")

    return {"refused": refused, "task_scores_0": zeros, "warnings": warnings}


def check_gga_latency_budget(
    actor_delay_s: float,
    fps: int = 20,
    decision_ms: int = 200,
    actor_slot_s: float = 0.25,
) -> dict:
    grid_s = decision_ms / 1000.0
    eff_period = max(grid_s, actor_slot_s, float(actor_delay_s))
    eff_hz = 1.0 / eff_period
    k_decay = math.log(0.825 / 0.118) / 1.25
    proj_mult = 0.825 if actor_delay_s <= 0 else 0.825 * math.exp(-k_decay * actor_delay_s)
    return {
        "canvas_fps": fps,
        "decision_grid_hz": 1.0 / grid_s,
        "effective_period_s": round(eff_period, 4),
        "effective_decision_hz": round(eff_hz, 4),
        "frames_elapsed_per_step": round(eff_period * fps, 2),
        "projected_offline_mult": round(proj_mult, 6),
        "decay_vs_0s_pct": round((proj_mult / 0.825 - 1.0) * 100.0, 2),
    }


# --- Self-Verification Against Dataset v2 ---
g1_chk = paper[(paper["G_hard_gate"] == 1) & (paper["O_prime_objective_normalized"] == 1.0)]
max_ps_err = max(
    abs(check_ple_paper_score(float(r["p_process_fraction"]), 1, 1.0)["paper_score_s"] - float(r["paper_score_s"]))
    for _, r in g1_chk.iterrows()
)
assert max_ps_err < 1e-12

lat_0 = check_gga_latency_budget(0.0)
lat_125 = check_gga_latency_budget(1.25)
assert abs(lat_0["projected_offline_mult"] - 0.825) < 1e-6
assert abs(lat_125["projected_offline_mult"] - 0.118) < 1e-6

# Synthetic preflight test proving our validator catches real docs/artifacts.md traps
demo_audit = audit_ple_artifact_manifest(
    task_files={
        "frame-extension-method": [],  # final_message-only on checks task -> task_scores_0!
        "data-center-site-model": [("model.ifc", 100 * 1024 * 1024)],  # >95 MiB -> task_scores_0!
        "data-hall-mep-routing": [("Output/a.py", 100), ("output/a.py", 100)],  # case collision -> task_scores_0!
    },
    final_messages={"frame-extension-method": 1200},
    repo_size_mib=600.0,
)
assert len(demo_audit["task_scores_0"]) == 3 and len(demo_audit["warnings"]) >= 1

print(f"PLE paper_score parity: max |ds| = {max_ps_err:.3e}")
print("GGA latency check @ 0.00s:", lat_0)
print("GGA latency check @ 1.25s:", lat_125)
print("Artifact preflight self-test caught:", len(demo_audit["task_scores_0"]), "task_scores_0 traps,", len(demo_audit["warnings"]), "warnings")

# Export complete 29-task preflight checklist CSV
checklist = catalogue[[
    "task_id", "discipline", "grading_type", "requires_final_message",
    "exports_apps_data_mcp", "uses_double_filesystem_prefix", "primary_deliverable_path", "time_limit_min",
]].copy()
checklist["verified_locally"] = 0
checklist["notes"] = ""
checklist_csv = OUT_DIR / "ple_artifact_preflight_checklist.csv"
checklist.to_csv(checklist_csv, index=False)
print(f"Saved {checklist_csv} ({len(checklist)} tasks)")

# Optional user overrides from Cell 1
if USER_PLE_PAPER_CHECK is not None:
    print("USER_PLE_PAPER_CHECK:", check_ple_paper_score(**USER_PLE_PAPER_CHECK))
if USER_GGA_ACTOR_DELAY_S is not None:
    print("USER_GGA_LATENCY:", check_gga_latency_budget(float(USER_GGA_ACTOR_DELAY_S)))
if USER_ARTIFACT_SAMPLE is not None:
    print("USER_ARTIFACT_AUDIT:", audit_ple_artifact_manifest(**USER_ARTIFACT_SAMPLE))
"""
    )

    md(
        """## 3. Official 8 Sponsored `google-cloud/<id>` Models & `HTTP 400` Footguns + Artifact Limits

Derived verbatim from `google-research/ple` `docs/models.md` and `docs/artifacts.md` (commit `8320f040`)."""
    )

    code(
        """print("=== 8 Google-Sponsored Models (docs/models.md) ===")
display(models_df)
print("=== 14 Artifact & Stream Gate Limits (docs/artifacts.md / docs/models.md) ===")
display(limits_df)
"""
    )

    md(
        """## 4. Analytical Surfaces: `paper_score` `G = 0` Cliff & GGA Mode Duty Cycles

Side-by-side summary of the `s = 0.4·p + 0.6·G·O′` cliff and control-mode duty cycles at `delay = 0.25 s`."""
    )

    code(
        """fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
fig.patch.set_facecolor("white")

# 4A: G=0 vs G=1 cliff
ax = axes[0]
g1 = paper[(paper["G_hard_gate"] == 1) & (paper["O_prime_objective_normalized"] == 1.0)]
g0 = paper[(paper["G_hard_gate"] == 0) & (paper["O_prime_objective_normalized"] == 1.0)]
ax.fill_between(g0["p_process_fraction"], g0["paper_score_s"], g1["paper_score_s"], alpha=0.35, color="#c4b5fd", label="G=1 lift (up to +0.60)")
ax.plot(g0["p_process_fraction"], g0["paper_score_s"], color="#ef4444", lw=2.2, label="G=0 ceiling (s <= 0.40)")
ax.plot(g1["p_process_fraction"], g1["paper_score_s"], color="#22c55e", lw=2.2, label="G=1, O'=1")
ax.axhline(0.4, ls="--", color="#64748b", lw=1.0)
ax.set_xlabel("p (soft constraint fraction)")
ax.set_ylabel("paper_score s")
ax.set_title("A. PLE Paper-Score G=0 Cliff", fontsize=11, fontweight="bold")
ax.legend(loc="lower right", fontsize=8.0)

# 4B: G=1 heatmap
ax = axes[1]
piv = paper[paper["G_hard_gate"] == 1].pivot(
    index="p_process_fraction", columns="O_prime_objective_normalized", values="paper_score_s"
)
im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="viridis", extent=[0, 1, 0, 1])
fig.colorbar(im, ax=ax, label="s", fraction=0.046, pad=0.04)
ax.set_xlabel("O' (normalized objective)")
ax.set_ylabel("p (process fraction)")
ax.set_title("B. PLE s Surface (G=1)", fontsize=11, fontweight="bold")

# 4C: primary_failure_risk taxonomy
ax = axes[2]
risk = catalogue["primary_failure_risk"].value_counts()
ax.barh(risk.index[::-1], risk.values[::-1], color="#6366f1")
ax.set_xlabel("Dev tasks")
ax.set_title("C. Harness Risk Taxonomy (29 tasks)", fontsize=11, fontweight="bold")
ax.grid(axis="y", visible=False)

fig.tight_layout()
surf_png = OUT_DIR / "ple_gga_surfaces.png"
fig.savefig(surf_png, dpi=140, facecolor="white")
plt.show()
print("Saved surfaces figure:", surf_png, f"({surf_png.stat().st_size:,} bytes)")

mode_cmp = (
    latency[latency["additional_delay_s"] == 0.25]
    .groupby("control_mode")[["actor_vlm_duty_cycle", "turn_settle_duty_cycle", "controller_5hz_duty_cycle", "commit_skip_fraction"]]
    .first()
)
display(mode_cmp)
"""
    )

    return cells


def build_notebook(out_path: Path) -> None:
    cells = make_cells()
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "kaggle": {
                "accelerator": "none",
                "dataSources": [
                    {
                        "sourceId": 0,
                        "sourceType": "datasetVersion",
                        "datasetId": "ple-gga-agent-harness-benchmark-atlas",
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
    parser = argparse.ArgumentParser(description="Build PLE & GGA Notebook v2 (.ipynb).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_notebook(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
