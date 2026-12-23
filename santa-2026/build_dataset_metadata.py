#!/usr/bin/env python3
"""Generate Kaggle dataset-metadata.json for Santa 2026 Dataset v2 (100% column coverage)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASET_ID = "hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas"
TITLE = "Santa 2026: 1,000-Puzzle Algebraic Complexity Atlas"
SUBTITLE = "Prime factorizations, 5-fold CV labels, Phase-0 H_rand & 48-reg wall audit"
KEYWORDS = ["mathematics", "computer science", "optimization"]

FILE_DESCRIPTIONS = {
    "scored_puzzles_atlas.csv": (
        "Exact 64-bit prime factorization, pairwise GCD/difference graph, bit-width, register-pressure, "
        "and 5-fold CV family/lower-bound estimates for all 1,000 scored puzzles. Zero solution programs."
    ),
    "practice_puzzles_atlas.csv": (
        "Same 48 algebraic and structural columns for all 200 practice puzzles, including ground-truth "
        "true_family, true_design_tier, true_lower_bound, and out-of-fold predictions."
    ),
    "santa_2026_phase0_t1_t5_audit.csv": (
        "Per-puzzle Phase-0 T1-T5 statistical audit across 30 shared_big30 puzzles (27 hard 60-bit + 3 medium), "
        "testing 4-target MITM, residue voting, GCD/CF, and LLL gap statistics against H_rand."
    ),
    "santa_2026_30puzzle_engine_benchmark.csv": (
        "Honest negative-result benchmark across 30 hard/medium puzzles comparing baseline ops against 5 "
        "small-cone C++20 engines (7,196 -> 7,196, saved=0) plus peak live register counts vs the 48-reg ceiling."
    ),
    "atlas_summary.json": "Build summary JSON with puzzle counts and predicted family distribution statistics.",
    "README.md": "Dataset overview, Version 2 changelog, H_rand and 48-register wall summary, and provenance.",
}

COL_DESCS = {
    # Shared core atlas (48 cols)
    "id": "Unique puzzle identifier matching competition puzzles.csv or practice_puzzles.csv.",
    "split": "Dataset split label ('practice' or 'scored').",
    "n_starts": "Number of initial starting register values provided by the puzzle.",
    "n_targets": "Number of distinct target integers required by the puzzle.",
    "registers": "Maximum allowed live registers (register budget).",
    "value_limit_bits": "Bit length of the puzzle's maximum allowed intermediate value_limit.",
    "vlim_headroom_bits": "Headroom in bits between value_limit and the largest target value.",
    "min_start": "Smallest integer in starting_values.",
    "max_start": "Largest integer in starting_values.",
    "min_target_bits": "Bit length of the smallest target integer.",
    "median_target_bits": "Median bit length across all target integers.",
    "mean_target_bits": "Mean bit length across all target integers.",
    "max_target_bits": "Bit length of the largest target integer.",
    "target_bit_span": "Difference between max_target_bits and min_target_bits.",
    "mean_popcount": "Mean binary Hamming weight (set bits) across target integers.",
    "mean_naf_weight": "Mean non-adjacent form (NAF) signed-digit weight across targets.",
    "n_prime_targets": "Count of target integers that are prime.",
    "frac_prime_targets": "Fraction of target integers that are prime.",
    "frac_smooth_1k": "Fraction of targets whose largest prime factor is <= 1,000.",
    "frac_smooth_1m": "Fraction of targets whose largest prime factor is <= 1,000,000.",
    "mean_n_prime_factors": "Mean count of prime factors (with multiplicity) per target.",
    "mean_max_pf_bits": "Mean bit length of each target's largest prime factor.",
    "mean_min_pf_bits": "Mean bit length of each target's smallest prime factor.",
    "n_distinct_primes": "Total distinct prime factors observed across the puzzle's targets.",
    "shared_big_primes_gt100": "Count of prime factors > 100 shared by at least two targets.",
    "max_big_pf_share": "Maximum fraction of targets sharing any single prime factor > 100.",
    "frac_targets_sharing_big_pf": "Fraction of targets sharing at least one prime factor > 100 with another target.",
    "mean_pair_gcd_bits": "Mean bit length of pairwise GCDs across all target pairs.",
    "max_pair_gcd_bits": "Maximum bit length of pairwise GCD across all target pairs.",
    "frac_pairs_gcd_gt100": "Fraction of target pairs with gcd > 100.",
    "frac_pairs_gcd_gt1e4": "Fraction of target pairs with gcd > 10,000.",
    "exact_div_pairs": "Count of target pairs where one integer evenly divides the other.",
    "small_diff_1e4_pairs": "Count of target pairs whose absolute difference is <= 10,000.",
    "small_diff_1e6_pairs": "Count of target pairs whose absolute difference is <= 1,000,000.",
    "small_ratio_close_pairs": "Count of target pairs close to a small integer multiple ratio.",
    "min_adj_diff_bits": "Bit length of the smallest gap between sorted adjacent targets.",
    "median_adj_diff_bits": "Median bit length of gaps between sorted adjacent targets.",
    "frac_div_by_start": "Fraction of targets evenly divisible by at least one starting value.",
    "reg_pressure_ratio": "Register pressure index computed as n_targets / (registers - n_starts).",
    "est_indep_naf_steps": "Estimated instruction count synthesizing all targets independently via NAF.",
    "doubling_lower_bound": "Information-theoretic doubling lower bound in steps.",
    "true_family": "Ground-truth puzzle family label (populated on practice puzzles; blank on scored).",
    "true_design_tier": "Ground-truth design tier (populated on practice puzzles; blank on scored).",
    "true_lower_bound": "Ground-truth step lower bound (populated on practice puzzles; blank on scored).",
    "sample_sub_steps": "Instruction count of the competition sample submission for this puzzle.",
    "pred_family": "5-fold CV predicted puzzle family label.",
    "pred_family_conf": "Maximum predicted class probability for pred_family.",
    "est_lower_bound": "5-fold CV estimated lower bound in steps.",
    # Phase-0 T1-T5 audit (16 cols)
    "open_rank": "Ordering index within the 30-puzzle shared_big30 benchmark cohort.",
    "max_bits": "Maximum target bit width for this puzzle.",
    "n_big": "Count of targets in the large-bit half analyzed by Phase-0 tests.",
    "n_small": "Count of targets in the smaller-bit half of the puzzle.",
    "t2_min_4t_log2": "Observed minimum log2 residual in the T2 4-target additive MITM test.",
    "t2_exp_min_4t_log2": "Expected minimum log2 residual under random H_rand baseline.",
    "t2_hits_4t_lt_2p36": "Observed T2 4-target MITM hits strictly below 2^36.",
    "t3_fixed16_ge3_obs": "Observed T3 fixed-16 residue collisions with multiplicity >= 3.",
    "t3_prop_ge3_obs": "Observed T3 proportional residue collisions with multiplicity >= 3.",
    "t4_gcd_max_bits": "Maximum pairwise GCD bit length in the T4 big-half analysis.",
    "t4_cf_min_res_log2": "Minimum log2 residual from T4 continued-fraction scan (bound 1,000).",
    "t4_cf_cnt_lt_2p32": "Count of T4 continued-fraction residuals strictly below 2^32.",
    "t4_lll_min_gap_bits": "Minimum LLL lattice gap in bits observed during T4 ACD trials.",
    "t5_overall_ops_per_target": "Reference frontier operations per target across all targets.",
    "t5_big_only_ops_per_target": "Reference frontier operations per target exclusive to big-half cones.",
    # 30-puzzle 5-engine benchmark (9 cols)
    "cohort": "Benchmark subset label ('medium_cited' or 'hard_60b').",
    "baseline_ops": "Verified instruction count prior to running the 5 small-cone C++20 engines.",
    "after_5engines_ops": "Verified instruction count after all 5 small-cone C++20 engines.",
    "verified_saved_ops": "Net verified instruction reduction (baseline_ops - after_5engines_ops).",
    "baseline_peak_live_regs": "Peak live registers used in the baseline valid program.",
    "repacked_peak_live_regs": "Peak live registers after 0-op register-pressure repacking.",
    "reg_headroom_gained": "Reduction in peak live registers achieved by 0-op repacking.",
    "hits_48reg_wall": "Binary flag (1 if baseline_peak_live_regs >= 48, else 0).",
}


def infer_type(values: list[str]) -> str:
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "string"
    all_int = True
    all_num = True
    for v in non_empty:
        try:
            int(v)
        except ValueError:
            all_int = False
        try:
            float(v)
        except ValueError:
            all_num = False
            break
    if all_int:
        return "integer"
    if all_num:
        return "number"
    return "string"


def build_resource(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
    if any(h.startswith("Unnamed:") or h == "" for h in headers):
        raise ValueError(f"Unexpected index/unnamed column in {csv_path.name}: {headers}")
    fields = []
    for i, col in enumerate(headers):
        if col not in COL_DESCS:
            raise KeyError(f"Missing description for column '{col}' in {csv_path.name}")
        col_vals = [r[i] for r in rows if i < len(r)]
        fields.append(
            {
                "name": col,
                "type": infer_type(col_vals),
                "description": COL_DESCS[col],
            }
        )
    assert [fld["name"] for fld in fields] == headers
    return {
        "path": csv_path.name,
        "description": FILE_DESCRIPTIONS[csv_path.name],
        "schema": {"fields": fields},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dataset-metadata.json for Santa 2026 Dataset v2.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--readme", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ordered_csvs = [
        "scored_puzzles_atlas.csv",
        "practice_puzzles_atlas.csv",
        "santa_2026_phase0_t1_t5_audit.csv",
        "santa_2026_30puzzle_engine_benchmark.csv",
    ]
    resources = [build_resource(args.dataset_dir / name) for name in ordered_csvs]
    for extra in ("atlas_summary.json", "README.md"):
        if (args.dataset_dir / extra).is_file():
            resources.append({"path": extra, "description": FILE_DESCRIPTIONS[extra]})

    readme_path = args.readme or (args.dataset_dir / "README.md")
    description = readme_path.read_text(encoding="utf-8")
    meta = {
        "title": TITLE,
        "id": DATASET_ID,
        "subtitle": SUBTITLE,
        "licenses": [{"name": "CC-BY-SA-4.0"}],
        "keywords": KEYWORDS,
        "collaborators": [],
        "isPrivate": False,
        "description": description,
        "resources": resources,
    }
    out_path = args.out or (args.dataset_dir / "dataset-metadata.json")
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total_fields = sum(len(r.get("schema", {}).get("fields", [])) for r in resources)
    print(f"Wrote {out_path} | resources={len(resources)} | total_schema_fields={total_fields}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
