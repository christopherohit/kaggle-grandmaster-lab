# Santa 2026: 1,000-Puzzle Algebraic & Structural Complexity Atlas

A zero-leakage mathematical & structural complexity atlas for **Santa 2026 — The Elf Calculator**, covering all **200 practice puzzles** (`practice_puzzles.csv`) and all **1,000 scored puzzles** (`puzzles.csv`).

> **Zero Solution Leakage**: Contains strictly algebraic properties of puzzle inputs (`starting_values`, `targets`, `value_limit`, `registers`) and statistical family/lower-bound estimates — no programs or solutions.

## What's Inside
Every puzzle is analyzed with exact 64-bit Miller-Rabin + Pollard-Rho prime factorization and pairwise target relation graphs:
- **Exact Prime Factorization Profile**: prime target fraction, `10^3`-smooth & `10^6`-smooth fractions, mean prime factor count, largest/smallest prime factor bit-lengths, shared prime factors (`>100`) across targets.
- **Pairwise GCD, Divisibility & Difference Graphs**: mean/max pairwise GCD bit-length, fraction of target pairs with `gcd > 100` or `gcd > 10^4`, exact divisibility pairs, small-difference pairs (`<= 10^4`, `<= 10^6`), small-quotient close-multiple pairs, adjacent sorted target gap bit-lengths.
- **Bit-Width, Value-Limit Headroom & Register Pressure**: target bit min/median/mean/max/span, NAF Hamming weight, `value_limit` headroom bits, and `n_targets / (registers - n_starts)` register pressure index.
- **5-Fold CV Family & Lower-Bound Predictor** (trained on `practice_puzzles.csv`): achieves **86.5% 5-fold CV accuracy** classifying the 5 puzzle families (`multiplicative`, `shared`, `mixed`, `independent`, `tiny`) and **1.92-step MAE** predicting `lower_bound`, applied to all 1,000 scored puzzles (`299` mixed, `249` shared, `228` independent, `204` multiplicative, `20` tiny).

## Files
- `scored_puzzles_atlas.csv` (`1,000` rows × `47` columns): structural features, predicted family/confidence, estimated lower bound, and `sample_submission.csv` step count.
- `practice_puzzles_atlas.csv` (`200` rows × `47` columns): same features plus ground-truth `true_family`, `true_design_tier`, `true_lower_bound`, and OOF predictions.
- `atlas_summary.json`: summary metadata and family distribution statistics.
