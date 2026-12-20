#!/usr/bin/env python3
"""Generate Public Notebook #5: ple_gga_harness_eda.ipynb (CPU, Internet OFF)."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "ple_gga_harness_eda.ipynb"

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


md("""# PLE & GGA Harness EDA: Dev Catalogue, Paper-Score Cliff, Latency Budgets (CPU)

Educational engineering analysis for:

- [Physical Engineering's Last Exam (PLE)](https://www.kaggle.com/competitions/physical-engineerings-last-exam) — **metadata only** (29 public dev tasks)
- [Generalist Gaming Agent (GGA)](https://www.kaggle.com/competitions/generalist-gaming-agent) — **public** harness timing pedagogy

Companion dataset: **PLE & GGA Agent Harness Benchmark Atlas** (`hendrichscullen/ple-gga-agent-harness-benchmark-atlas`).

| Setting | Value |
| --- | --- |
| Hardware | CPU only |
| Internet | OFF |
| Private data | **None** — no HF task folders, no hidden game traces, no fabricated dev scores |

**Fair play:** PLE is a writeup + GitHub `artifacts/` competition, not a CSV LB. This notebook does not generate submittable harness artifacts or agent weights.""")

code("""from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "DejaVu Sans",
    "font.size": 10,
})

candidates = list(Path("/kaggle/input").glob("**/ple_29_dev_task_catalogue.csv"))
if candidates:
    ATLAS = candidates[0].parent
else:
    ATLAS = Path(".").resolve()

paths = {
    "catalogue": ATLAS / "ple_29_dev_task_catalogue.csv",
    "paper": ATLAS / "ple_paper_score_surface.csv",
    "latency": ATLAS / "gga_latency_action_budget.csv",
}
for k, p in paths.items():
    assert p.is_file(), f"Missing {k}: {p}"

catalogue = pd.read_csv(paths["catalogue"])
paper = pd.read_csv(paths["paper"])
latency = pd.read_csv(paths["latency"])

assert len(catalogue) == 29, "Expected 29 public PLE dev tasks"
print("ATLAS_DIR:", ATLAS)
catalogue.head()
""")

md("""## 1. PLE dev task map (29 public IDs)

Grading mix from the pinned PLE kit: **12** `checks`, **14** `rubric`, **3** `checks-judge`. Harness designers must export **all 29** `artifacts/` folders for the writeup gate — missing tasks grade as **0**.""")

code("""discipline_order = ["civil", "electrical", "mechanical", "structural"]
grading_colors = {"checks": "#38bdf8", "rubric": "#a78bfa", "checks-judge": "#f472b6"}

ct = (
    catalogue.groupby(["discipline", "grading_type"], observed=True)
    .size()
    .unstack(fill_value=0)
    .reindex(discipline_order)
)

fig, ax = plt.subplots(figsize=(9, 4.5))
bottom = np.zeros(len(ct))
for g in ["checks", "rubric", "checks-judge"]:
    if g in ct.columns:
        vals = ct[g].to_numpy()
        ax.bar(ct.index, vals, bottom=bottom, label=g, color=grading_colors[g])
        bottom += vals
ax.set_ylabel("task count")
ax.set_title("PLE public dev catalogue by discipline × grader")
ax.legend(title="grading_type")
plt.tight_layout()
plt.show()

print(catalogue["grading_type"].value_counts())
print("final_message required:", int(catalogue["requires_final_message"].sum()))
""")

md("""## 2. Deliverable families & paper-score gates

Deterministic `checks` tasks often use `tests/paper_score.py` with hard feasibility gate **G** ∈ {0,1}. One critical register/MEP/clash miss sets **G=0**, capping score at **0.4×p** even when process looks excellent (public dev example: `frame-extension-method`).""")

code("""gate_counts = catalogue.groupby("paper_score_gate_applicable").size()
family = catalogue.groupby("deliverable_family").size().sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(["no_gate", "paper_gate"], [gate_counts.get(0, 0), gate_counts.get(1, 0)], color=["#94a3b8", "#ef4444"])
axes[0].set_title("paper_score_gate_applicable")
axes[0].set_ylabel("tasks")

top = family.head(8)
axes[1].barh(top.index[::-1], top.values[::-1], color="#34d399")
axes[1].set_title("Top deliverable families")
plt.tight_layout()
plt.show()

catalogue.loc[catalogue["primary_failure_risk"] == "hard_gate_G0", ["task_id", "deliverable_family"]]
""")

md("""## 3. Paper-score surface & G=0 cliff

Official formula (public kit docs): **s = 0.4·p + 0.6·G·O′** with **p**, **O′** ∈ [0,1]. When **G=0**, objective term vanishes — the atlas grid makes the cliff explicit.""")

code("""def paper_score_row(p, G, Op):
    return 0.4 * p + 0.6 * G * Op

# Recompute on a coarse slice to show notebook matches dataset builder
chk = paper[(paper["p_process_fraction"] == 1.0) & (paper["O_prime_objective_normalized"] == 1.0)]
assert np.allclose(chk["paper_score_s"], chk["p_process_fraction"] * 0.4 + chk["G_hard_gate"] * 0.6)

g1 = paper[(paper["G_hard_gate"] == 1) & (paper["O_prime_objective_normalized"] == 1.0)]
g0 = paper[(paper["G_hard_gate"] == 0) & (paper["O_prime_objective_normalized"] == 1.0)]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(g0["p_process_fraction"], g0["paper_score_s"], color="#ef4444", lw=2, label="G=0")
ax.plot(g1["p_process_fraction"], g1["paper_score_s"], color="#22c55e", lw=2, label="G=1, O′=1")
ax.fill_between(g0["p_process_fraction"], g0["paper_score_s"], g1["paper_score_s"], alpha=0.35, color="#c4b5fd")
ax.axhline(0.4, ls="--", color="#64748b")
ax.set_xlabel("p")
ax.set_ylabel("s")
ax.set_title("Paper score cliff (dataset grid slice)")
ax.legend()
plt.tight_layout()
plt.show()

# Heatmap at G=1
piv = paper[paper["G_hard_gate"] == 1].pivot(
    index="p_process_fraction", columns="O_prime_objective_normalized", values="paper_score_s"
)
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="viridis", extent=[0, 1, 0, 1])
ax.set_xlabel("O′")
ax.set_ylabel("p")
ax.set_title("s when G=1 (full grid)")
fig.colorbar(im, ax=ax, label="s")
plt.tight_layout()
plt.show()
""")

md("""## 4. GGA latency & control-mode duty cycles

The public GGA harness calls `Agent.step` every **200 ms** while the browser game advances at **20 fps** — the game **never waits** for the model. Competitive stacks pair a **~0.25 s** actor slot with optional **turn-settle** windows (~0.8 s) and **5 Hz** closed-loop controllers.

This table models effective Hz and a pedagogical delay sensitivity curve anchored to public `off_line` ablation endpoints (0.825 @ 0 s → 0.118 @ 1.25 s).""")

code("""live = latency[latency["control_mode"] == "live_actor"].sort_values("additional_delay_s")
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(live["additional_delay_s"], live["delay_sensitivity_progress_mult"], marker="o", color="#2563eb")
ax1.set_xlabel("additional delay (s)")
ax1.set_ylabel("progress multiplier", color="#2563eb")
ax2 = ax1.twinx()
ax2.plot(live["additional_delay_s"], live["effective_decision_hz"], marker="s", ls="--", color="#f97316")
ax2.set_ylabel("effective Hz", color="#f97316")
ax1.set_title("Live-actor latency budget (from atlas)")
plt.tight_layout()
plt.show()

mode_cmp = (
    latency[latency["additional_delay_s"] == 0.25]
    .groupby("control_mode")[["actor_vlm_duty_cycle", "turn_settle_duty_cycle", "controller_5hz_duty_cycle"]]
    .first()
)
display(mode_cmp)

print("Per-decision wall (competition):", 90, "s")
print("Notebook server startup budget:", 900, "s (15 min class)")
""")

md("""## 5. Harness engineering checklist (export to `/kaggle/working/`)

Use this as a **team worksheet** — not an auto-generated submission.""")

code("""checklist = pd.DataFrame([
    {"item": "PLE: run full 29 dev via eval/run.py before committing artifacts", "owner": "harness"},
    {"item": "PLE: verify hard-gate CSV/IFC/MEP checks before finish()", "owner": "auditor"},
    {"item": "PLE: declare model_api + kit SHA in writeup", "owner": "writeup"},
    {"item": "GGA: serve inference server within notebook wall clock", "owner": "agent"},
    {"item": "GGA: respect 200ms grid + 90s per-decision ceiling", "owner": "agent"},
])
out = Path("/kaggle/working/ple_gga_harness_checklist.csv")
try:
    checklist.to_csv(out, index=False)
    print("Wrote", out)
except OSError:
    checklist.to_csv(Path("ple_gga_harness_checklist.csv"), index=False)
    print("Wrote local ple_gga_harness_checklist.csv")
display(checklist)
""")

md("""## 6. Primary failure risks (trace-review taxonomy)

Field Lab pattern: assign **one** primary failure cause per dev task when reviewing trajectories — the atlas encodes pedagogical priors, not measured scores.""")

code("""risk = catalogue["primary_failure_risk"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(risk.index[::-1], risk.values[::-1], color="#6366f1")
ax.set_xlabel("tasks")
ax.set_title("Catalogue primary_failure_risk labels")
plt.tight_layout()
plt.show()
""")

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

OUT.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {OUT} ({len(cells)} cells)")