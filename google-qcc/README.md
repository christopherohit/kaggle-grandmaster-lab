# Google QCC — Verifier Atlas & Salt Ledger (v2)

Leak-free educational tables and empirical verifier-trap audits for the [Google Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) competition. Every formula and cost series is derived strictly from public verifier mathematics (`dfthcsos/verify.py`, `invsqrt/verify_submission_invsqrt.py`, `dqi/verify_submission_dqi.py`, and `SCORING_README.md`).

Companion Kaggle Dataset: [**hendrichscullen/google-qcc-verifier-atlas-salt-ledger**](https://www.kaggle.com/datasets/hendrichscullen/google-qcc-verifier-atlas-salt-ledger) (`Usability 10.00 / 10`).  
Companion Kaggle Notebook: [**hendrichscullen/qcc-verifier-trap-3-13m-audit-cost-checker**](https://www.kaggle.com/code/hendrichscullen/qcc-verifier-trap-3-13m-audit-cost-checker) (upgraded in **v4** with top-2 **`worst_gate_utilization()`** [`#1` binding + `#2` second-worst gate] & polished `qcc_worst_gate_utilization.png`, suggested by `Mina Gayid` on discussion `#771910`).

---

## Version 2 Changelog

1. **Added `qcc_invsqrt_3m_audit.csv` (`10` rows)** — Derived audit summary across all `3,133,452` `invsqrt` inputs covering **2 random-sampling false-positive verifier traps** (`b1385_at_23906`: `2,048/2,048` pass vs `228/3,133,452` fail at `x=4,617`; `b474_at_9545` & `ccz_10663`: `10,240/10,240` pass vs `125 + 39` fails in `[0x300000..0x3000ff]`) plus **7 exhaustive tightness audits and full-domain Clifford sweep** (`0` valid 0-T edits, `LB delta = 0.0`). Zero circuit bytes.
2. **Added `qcc_dfthc_truncation_cliff.csv` (`6` rows)** — `FeMoCo76o113e` DFTHC-SOS truncation probes vs the strict `0.02 Ha` gates: official-passing sample truncation `[65, 60, 45]` (`error_1=0.003203`, `error_2=0.018643`) vs compact `R=9` `C=44..40` (even `C=44` retaining `99.76%` trace fails `error_2=0.020780`) and `R=9, B'=95, C=45` (`7-bit` quantization blows up `error_1=1.475933`, `error_2=0.319955`). Zero `.npz` weight tensors.
3. **Fixed `dqi_clopper_pearson_sensitivity.csv` `k=0` repetition factor** — Now matches `verify_submission_dqi.py:415` unconditionally (`eps_plus(0) = 0.000866058730` → **`R(0) = 1.191260465`**, not `1.0`). `score_multiplier_vs_clean = R(k) / R(0)`, giving **`+0.459%`** cost inflation from `k=0 → 1` failed shot.

---

## Tables (`7,294` Rows Across 6 CSVs)

- `task_reference_baselines.csv` (`4` rows) — exact reference cost baselines and formulas for `dfthcsos`, `invsqrt`, and `dqi`, plus combined geometric-mean pedagogy row.
- `invsqrt_precision_frontier.csv` (`224` rows) — exact `tol(x) = 2^-24 * beta / sqrt(x)` phase tolerance frontier (`n_p = 10`, `max_x = 3,133,452`).
- `dqi_clopper_pearson_sensitivity.csv` (`2,550` rows) — exact one-sided Clopper-Pearson upper bound `eps_plus` and `R(eps_plus)` at `num_shots=102,400`, `log2_delta=-128`.
- `dfthc_lambda_eff_surface.csv` (`4,500` rows) — `FeMoCo76o113e` (`76` orbitals / `113` electrons) `lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))` grid with strict acceptance floors flagged.
- `qcc_invsqrt_3m_audit.csv` (`10` rows) — random-sampling false-positive verifier traps and exhaustive `3,133,452`-input tightness summary.
- `qcc_dfthc_truncation_cliff.csv` (`6` rows) — `C`- and `B`-truncation cliff measurements vs the strict `0.02 Ha` error gates.
- Matplotlib diagnostics (`qcc_atlas_cover.png` and `figures/diag_*.png`) + provenance (`atlas_summary.json`).

## Quick Load

```python
from pathlib import Path
import pandas as pd

ATLAS = Path("/kaggle/input/google-qcc-verifier-atlas-salt-ledger")
baselines = pd.read_csv(ATLAS / "task_reference_baselines.csv")
invsqrt_audit = pd.read_csv(ATLAS / "qcc_invsqrt_3m_audit.csv")
dfthc_cliff = pd.read_csv(ATLAS / "qcc_dfthc_truncation_cliff.csv")
dqi = pd.read_csv(ATLAS / "dqi_clopper_pearson_sensitivity.csv")
```

## Leakage & Fair-Play Posture

| Included | Strictly Excluded |
| --- | --- |
| Public verifier formulas, gates, and acceptance thresholds | Private leaderboard `--salt` values |
| Derived metadata summaries & scalar audit metrics | Ready-to-submit `.kmb` / `.npz` bundles |
| Reference sample-submission costs & SHA-256 provenance | Unpublished optimized circuits or weight tensors |

**Author:** Nhan Huynh (`hendrichscullen`). Not affiliated with Google or Kaggle beyond published competition rules.
