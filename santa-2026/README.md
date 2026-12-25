# Santa 2026: 1,000-Puzzle Algebraic Complexity, Phase-0 `H_rand` & 48-Register Wall Audit

A zero-leakage mathematical & structural complexity atlas for [**Santa 2026 — The Elf Calculator**](https://www.kaggle.com/competitions/santa-2026), covering all **200 practice puzzles** (`practice_puzzles.csv`), all **1,000 scored puzzles** (`puzzles.csv`), and **Version 2 statistical negative-result audits** across 30 hard/medium benchmark puzzles.

- **Companion Notebook v3 (CPU, `32.7s`, Drop-In Strict Spec Verifier & Public `123.8k` Cross-Check):** [Santa 2026 | 5 C++20 Solvers (0 Gain) & Verifier](https://www.kaggle.com/code/hendrichscullen/santa-2026-5-c-20-solvers-0-gain-verifier)
- **Open-Source Mirror & Reproducible Scripts:** [christopherohit/kaggle-grandmaster-lab/santa-2026](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/santa-2026)

> **Zero Solution Leakage**: Contains strictly algebraic properties of puzzle inputs, aggregate statistical test results, and register-pressure profiles — zero solver programs, zero private search code, and zero hidden solutions.

## Notebook v3 Changelog
- Attached public [`ghazarosbarseghyan91/santa-2026-program-pool`](https://www.kaggle.com/datasets/ghazarosbarseghyan91/santa-2026-program-pool) (`best.csv`, `123,798` total ops) as a second `dataset_sources` input and added **Section 3 (Cell 5)**: a strictly **read-only, JSON-only** (`json.loads` op counts — zero program execution) empirical cross-check against `scored_puzzles_atlas.csv`.
- Key verified findings: `independent` puzzles (`228/1,000`, `22.8%`) account for **`43,058 / 123,798` ops (`34.8%`)** with `r_naf = +0.996`; `vlim_headroom_bits = 0` (`n=255`) averages **`156.06`** ops (`5.53×` LB); `frac_smooth_1m` correlates at `rho = -0.894`.
- Exports real Kaggle-rendered 3-panel chart `assets/santa_2026_atlas_vs_best123k.png` (`32.7s` total CPU runtime).

## Version 2 Changelog
- Added **`santa_2026_phase0_t1_t5_audit.csv`** (`30` rows × `16` columns): per-puzzle Phase-0 `T1–T5` statistical audit across `shared_big30` (`27` hard 60-bit puzzles + `3` medium puzzles). All `27` hard 60-bit puzzles show **`0` 4-target MITM hits `< 2^36` (`T2`)**, **`0` continued-fraction anomalies `< 2^32` (`T4`)**, and residue-vote z-scores **`-0.849 / +0.584` (`T3`)** — consistent with pseudorandom `H_rand` on the 60-bit half (no planted divisor / LLL shortcut).
- Added **`santa_2026_30puzzle_engine_benchmark.csv`** (`30` rows × `9` columns): honest negative-result benchmark of 5 small-cone CPU C++20 engines (`7,196 → 7,196` ops, `saved = 0` on `0/30` puzzles), quantifying how **`27 / 30` puzzles lock directly at the `48`-register ceiling** while 0-op repacking recovers register headroom on 3 medium puzzles (`scored_0382`: `43 → 38`, `scored_0436`: `38 → 34`, `scored_0757`: `35 → 34`).
- Preserved all 3 v1 files unchanged (`scored_puzzles_atlas.csv`, `practice_puzzles_atlas.csv`, `atlas_summary.json`).

## What's Inside (v1 Core Atlas)
- **Exact Prime Factorization Profile** (64-bit Miller-Rabin + Pollard-Rho): prime target fraction, `10^3`-smooth & `10^6`-smooth fractions, mean prime factor count, largest/smallest prime factor bit-lengths, shared prime factors (`>100`) across targets.
- **Pairwise GCD, Divisibility & Difference Graphs**: mean/max pairwise GCD bit-length, fraction of target pairs with `gcd > 100` or `gcd > 10^4`, exact divisibility pairs, small-difference pairs (`<= 10^4`, `<= 10^6`), small-quotient close-multiple pairs, adjacent sorted target gap bit-lengths.
- **Bit-Width, Value-Limit Headroom & Register Pressure**: target bit min/median/mean/max/span, NAF Hamming weight, `value_limit` headroom bits, and `n_targets / (registers - n_starts)` register pressure index.
- **5-Fold CV Family & Lower-Bound Predictor** (trained on `practice_puzzles.csv`): **86.5%–91.0% 5-fold CV accuracy** classifying the 5 puzzle families (`multiplicative`, `shared`, `mixed`, `independent`, `tiny`) and applied to all 1,000 scored puzzles.

## Provenance & Update Frequency
- **v1 core atlas:** derived purely from public competition input tables (`practice_puzzles.csv`, `puzzles.csv`, `sample_submission.csv`).
- **v2 statistical audits:** aggregate non-program metrics computed locally from reproducible Phase-0 hypothesis tests and 30-puzzle CPU benchmark runs.
- **Update frequency:** updated when material public diagnostics or verified benchmarks are completed prior to the competition deadline.

## Files
- `scored_puzzles_atlas.csv` (`1,000` rows × `48` columns): structural features, predicted family/confidence, estimated lower bound, and `sample_submission.csv` step count.
- `practice_puzzles_atlas.csv` (`200` rows × `48` columns): same features plus ground-truth `true_family`, `true_design_tier`, `true_lower_bound`, and OOF predictions.
- `santa_2026_phase0_t1_t5_audit.csv` (`30` rows × `16` columns): Phase-0 `T1–T5` statistical `H_rand` audit across `shared_big30`.
- `santa_2026_30puzzle_engine_benchmark.csv` (`30` rows × `9` columns): 5-engine C++20 `7,196 → 7,196` negative-result benchmark & 48-register wall measurements.
- `atlas_summary.json`: summary metadata and family distribution statistics.
