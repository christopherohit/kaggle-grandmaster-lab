#!/usr/bin/env python3
"""Generate Public Notebook #4: qcc_verifier_anatomy_eda.ipynb (CPU, Internet OFF)."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "qcc_verifier_anatomy_eda.ipynb"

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


md("""# Google QCC: Verifier Anatomy, Cost Decomposition & Salt Stress (CPU)

**Educational EDA** for the [Google Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-quantum-circuit-compilation) competition.

This notebook loads the companion dataset **Google QCC Verifier Atlas & Salt-Robustness Ledger** and rebuilds every figure with matplotlib. It does **not** ship submittable circuits, private salts, or unpublished `.kmb` archives.

| Setting | Value |
| --- | --- |
| Hardware | CPU only |
| Internet | OFF |
| Competition attach | `google-quantum-circuit-compilation` (optional: re-run official `verify.py` on `sample_submission` locally) |
| Dataset attach | `google-qcc-verifier-atlas-salt-ledger` |

**Fair play:** treat all tables as pedagogy. Passing `salt=""` locally does not guarantee a private leaderboard pass.""")

code("""import math
from pathlib import Path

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

# Locate atlas files on Kaggle or local build tree
candidates = list(Path("/kaggle/input").glob("**/task_reference_baselines.csv"))
if candidates:
    ATLAS = candidates[0].parent
else:
    ATLAS = Path(".").resolve()

paths = {
    "baselines": ATLAS / "task_reference_baselines.csv",
    "invsqrt": ATLAS / "invsqrt_precision_frontier.csv",
    "dqi": ATLAS / "dqi_clopper_pearson_sensitivity.csv",
    "dfthc": ATLAS / "dfthc_lambda_eff_surface.csv",
}
for k, p in paths.items():
    assert p.is_file(), f"Missing {k}: {p}"

baselines = pd.read_csv(paths["baselines"])
invsqrt_df = pd.read_csv(paths["invsqrt"])
dqi_df = pd.read_csv(paths["dqi"])
dfthc_df = pd.read_csv(paths["dfthc"])

print("ATLAS_DIR:", ATLAS)
display(baselines)
""")

md("""## 1. Three-task score map

The competition combines per-task **verified costs** (lower is better per task) into a **geometric-mean improvement factor** vs official reference submissions (higher is better on the public board). Any task **FAIL** zeros the submission.""")

code("""task_rows = baselines[baselines["task_id"].isin(["dfthcsos", "invsqrt", "dqi"])].copy()
fig, ax = plt.subplots(figsize=(10, 3.2))
colors = {"dfthcsos": "#f472b6", "invsqrt": "#34d399", "dqi": "#fbbf24"}
ypos = np.arange(len(task_rows))
ax.barh(ypos, np.log10(task_rows["reference_verified_cost"].astype(float)), color=[colors[t] for t in task_rows["task_id"]])
ax.set_yticks(ypos, task_rows["task_id"])
ax.set_xlabel("log10(reference verified cost)")
ax.set_title("Official sample-submission reference costs (empty salt)")
for i, (_, row) in enumerate(task_rows.iterrows()):
    ax.text(0.02, i, row["score_formula"], va="center", fontsize=9, color="#1e293b")
plt.tight_layout()
plt.show()
""")

md("""## 2. DFTHC chemistry lever: λ_eff surface

For FeMoCo76o113e, the verifier uses `lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))` when `0 < E_gap < 2*Lambda`, multiplied by resource counts `T_total` and `Q_total`. Hard gates require `Lambda > 49` and `E_gap > 3.914898` Ha (strict).""")

code("""valid = dfthc_df[dfthc_df["gap_in_domain"] == 1]
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.tricontourf(
    valid["Lambda"], valid["E_gap_ha"], valid["lambda_eff"],
    levels=24, cmap="magma",
)
fig.colorbar(sc, ax=ax, label="lambda_eff")
baseline = baselines[baselines["task_id"] == "dfthcsos"].iloc[0]
ax.scatter(
    [baseline["reference_Lambda"]], [baseline["reference_E_gap_ha"]],
    c="white", edgecolors="#22d3ee", s=90, linewidths=2, label="sample baseline",
)
ax.axhline(3.914898, color="#64748b", ls="--", lw=1)
ax.axvline(49.0, color="#94a3b8", ls=":", lw=1)
ax.set_xlabel("Lambda")
ax.set_ylabel("E_gap (Ha)")
ax.set_title("DFTHC lambda_eff verifier surface (dataset grid)")
ax.legend()
plt.tight_layout()
plt.show()

print("Sample lambda_eff:", baseline["reference_lambda_eff"])
print("Sample score:", baseline["reference_verified_cost"])
""")

md("""## 3. InvSqrt precision budget across x

Benchmark I checks phase error against `tol(x) = 2^-24 * beta / sqrt(x)` (turns). The atlas tabulates official `reference_values()` integers converted to turns—no per-address acceptance tables from private runs.""")

code("""fig, ax = plt.subplots(figsize=(8, 5))
ax.loglog(invsqrt_df["x"], invsqrt_df["tolerance_turns"], color="#2563eb")
ax.set_xlabel("x")
ax.set_ylabel("tol(x) (turns)")
ax.set_title("InvSqrt tolerance frontier")
plt.tight_layout()
plt.show()

# Smallest x demands the largest relative slack; show tail stats
print(invsqrt_df[["x", "tolerance_turns"]].head(3))
print(invsqrt_df[["x", "tolerance_turns"]].tail(3))
""")

md("""## 4. DQI failure-rate inflation via Clopper–Pearson

Benchmark II requires a one-sided upper bound `eps_plus < 1/16` at confidence `1 - 2^-128`. Failed shots inflate `R(eps_plus)` and therefore `score = R * Q^2 * T` even when the decoder still passes.""")

code("""ok = dqi_df[dqi_df["passes_eps_gate"] == 1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ok["k_failures"], ok["repetition_factor_R"], color="#059669")
ax.set_xlabel("failed shots k (of 102,400)")
ax.set_ylabel("R(eps_plus)")
ax.set_title("DQI repetition overhead vs failed-shot count")
plt.tight_layout()
plt.show()

# GM intuition: ~0.46% DQI cost per fail at top frontier (community notebooks)
k1 = ok[ok["k_failures"] == 1].iloc[0]
print("One failed shot -> R multiplier", k1["repetition_factor_R"])
print("Illustrative REF score scaling", k1["illustrative_cost_at_ref_Q2T"] / ok.iloc[0]["illustrative_cost_at_ref_Q2T"])
""")

md("""## 5. Salt stress (pedagogy only)

Private leaderboard verifiers draw a hidden `--salt` per task. This dataset intentionally publishes **verifier formulas and stress-salt methodology**, not private seeds.

**Next steps (local, with competition attached):**

```bash
# From competition verifiers/ directory
python dfthcsos/verify.py ../input/google-quantum-circuit-compilation/sample_submission/dfthcsos
python invsqrt/verify_submission_invsqrt.py path/to/invsqrt.kmb --salt 'your-public-stress-salt'
python dqi/verify_submission_dqi.py path/to/dqi.kmb --salt 'your-public-stress-salt'
```

Build your own circuits; do not treat atlas tables as downloadable submissions.""")

code("""# Optional: quick geometric-mean LB toy calculator (reference costs only)
REF = {
    "invsqrt": 2076774.233715282,
    "dqi": 24439463583672.93,
    "dfthcsos": 3355599588.3155365,
}

def geom_lb(costs: dict[str, float]) -> float:
    return math.prod(REF[t] / costs[t] for t in REF) ** (1 / 3)

# Sample baseline sits at ratio 1.0 per task
print("Sample submission geom LB:", geom_lb(REF))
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

OUT.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {OUT} ({len(cells)} cells)")