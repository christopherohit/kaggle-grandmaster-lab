# Google QCC — Quantum Verifier Atlas & Salt Ledger

Companion mirror for Kaggle Dataset [**hendrichscullen/google-qcc-verifier-atlas-salt-ledger**](https://www.kaggle.com/datasets/hendrichscullen/google-qcc-verifier-atlas-salt-ledger) (`Usability 10.00 / 10`) and Public Notebook [**qcc-verifier-anatomy-cost-salt-eda**](https://www.kaggle.com/code/hendrichscullen/qcc-verifier-anatomy-cost-salt-eda).

## Scope & Leakage Posture
- Contains strictly **analytical verifier-cost surfaces** and schema diagnostics derived from public verifier mathematics (`schemas_and_verifier_math_only`).
- Zero private circuits, zero private weight tensors, and zero salt-dependent optimization artifacts are included.

## Analytical Tables (`7,278` Rows)
- `task_reference_baselines.csv` (`4` rows) — exact reference cost baselines for `dfthcsos`, `invsqrt`, and `dqi`.
- `invsqrt_precision_frontier.csv` (`224` rows) — exact `Q · C` tolerance & bit-width frontier.
- `dqi_clopper_pearson_sensitivity.csv` (`2,550` rows) — Clopper-Pearson upper-tail risk multiplier `R(ε⁺)` across failure counts and qubit budgets (`Q²·T` leverage).
- `dfthc_lambda_eff_surface.csv` (`4,500` rows) — `FeMoCo76o113e` (76 orbitals / 113 electrons) `λ_eff · T · Q` sensitivity surface.
