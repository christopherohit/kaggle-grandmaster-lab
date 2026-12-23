#!/usr/bin/env python3
"""Generate Kaggle dataset-metadata.json for Google QCC Dataset v2 (100% column coverage)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASET_ID = "hendrichscullen/google-qcc-verifier-atlas-salt-ledger"
TITLE = "Google QCC — Verifier Atlas & Salt Ledger"
SUBTITLE = "Verifier cost curves, 3.13M InvSqrt audit & DFTHC truncation cliffs"
KEYWORDS = ["computer science", "physics", "mathematics", "education"]

FILE_DESCRIPTIONS = {
    "task_reference_baselines.csv": (
        "One row per competition task plus a combined geometric-mean pedagogy row. "
        "Reference verified costs match the official sample submission at empty salt."
    ),
    "invsqrt_precision_frontier.csv": (
        "Benchmark I phase tolerance budget tol(x) and exact target phases from "
        "verify_submission_invsqrt.reference_values for n_p=10."
    ),
    "dqi_clopper_pearson_sensitivity.csv": (
        "Benchmark II one-sided Clopper-Pearson upper bound eps_plus and repetition factor "
        "R(eps_plus) vs failed-shot count at default competition parameters (k=0 fixed to exact R(eps_plus(0)))."
    ),
    "dfthc_lambda_eff_surface.csv": (
        "DFTHC verifier metric lambda_eff over a (Lambda, E_gap) grid with sample-baseline "
        "marker and strict acceptance floors."
    ),
    "qcc_invsqrt_3m_audit.csv": (
        "Derived audit across all 3,133,452 invsqrt inputs: 2 random-sampling false-positive "
        "verifier traps and 7 exhaustive tightness audits plus full-domain Clifford sweep (zero circuit bytes)."
    ),
    "qcc_dfthc_truncation_cliff.csv": (
        "FeMoCo76o113e DFTHC-SOS truncation cliff measurements across sample C=45 (PASS) and "
        "compact rank-9 C=44..40 / B'=95 (FAIL) vs the strict 0.02 Ha error gates (zero .npz weights)."
    ),
    "qcc_atlas_cover.png": "1280x640 matplotlib title banner for the dataset card (no AI-generated imagery).",
    "figures/diag_invsqrt_tolerance_frontier.png": "Log-log plot of invsqrt tol(x) exported by build_qcc_atlas.py.",
    "figures/diag_dqi_clopper_pearson_sensitivity.png": "DQI repetition factor R vs failed-shot count.",
    "figures/diag_dfthc_lambda_eff_surface.png": "Contour of DFTHC lambda_eff with sample baseline marker.",
    "atlas_summary.json": "Build provenance: UTC timestamp, row counts, SHA-256 of artifacts, verifier root path.",
    "README.md": "Dataset overview, Version 2 changelog, leakage posture, and quick-load snippets.",
}

COL_DESCS = {
    # task_reference_baselines.csv (16 cols)
    "task_id": "Stable id: dfthcsos, invsqrt, dqi, or leaderboard_combined.",
    "task_display_name": "Human-readable task label from competition documentation.",
    "score_formula": "Verifier score definition as documented in official verify modules.",
    "score_direction": "Per-task raw score direction: lower_better for all three tasks; combined row is higher_better.",
    "reference_verified_cost": "Official reference submission verified cost (empty salt) or 1.0 for the combined pedagogy row.",
    "reference_lambda_eff": "DFTHC-only effective normalization lambda_eff at reference words; blank for other tasks.",
    "reference_Lambda": "DFTHC-only raw LCU normalization Lambda at sample baseline; blank for other tasks.",
    "reference_E_gap_ha": "DFTHC-only SOS energy gap E_upper - E_SOS in Hartree; blank for other tasks.",
    "reference_T_metric": "DFTHC T_total at sample baseline; blank for other tasks.",
    "reference_Q_metric": "DFTHC Q_total shared workspace qubits at sample baseline; blank for other tasks.",
    "default_num_shots": "Verifier default shot count for simulation (DFTHC per-address shots scaled; invsqrt full domain; DQI 102400).",
    "verifier_entrypoint": "Relative path to official verify script inside competition verifiers/ tree.",
    "seed_digest_policy": "How circuit bytes and optional --salt seed HMR/R draws.",
    "fail_policy": "Competition consequence when any task verifier returns FAIL.",
    "source_doc": "Repository-relative path to authoritative documentation used by the builder.",
    "notes": "Free-text maintainer notes; acceptance thresholds, audit findings, and pedagogy flags.",
    # invsqrt_precision_frontier.csv (12 cols)
    "x": "Input register value in [1, max_x] for Benchmark I.",
    "log10_x": "Base-10 logarithm of x for log-scale plotting.",
    "sqrt_x": "Square root of x; tolerance scales as beta/sqrt(x).",
    "target_phase_turns": "Required global phase beta/sqrt(x) modulo 1 turn (converted from 2^-64 fixed point).",
    "tolerance_turns": "Verifier pass tolerance tol(x)=2^-precision_bits*beta/sqrt(x) in turns.",
    "tol_over_target": "Ratio tolerance_turns / abs(target_phase_turns); diagnostic for relative slack.",
    "beta": "Rational phase numerator beta in beta/sqrt(x); default 1.",
    "precision_bits": "Verifier precision_bits (24) used in tol(x).",
    "max_x": "Domain upper bound 3*(2^n_p-2)^2 for n_p=10.",
    "shots_per_x": "Default independent shots per address (64).",
    "n_p": "Momentum bits per component in benchmark instance (10).",
    "register_width_qubits": "Width of quantum register x: 2*n_p+2 qubits.",
    # dqi_clopper_pearson_sensitivity.csv (13 cols)
    "num_shots": "Verifier shot budget N (default 102400).",
    "log2_delta": "log2(delta) for confidence 1-2^log2_delta; default -128.",
    "k_failures": "Assumed total failed shots (value plus phase errors) out of num_shots.",
    "empirical_fail_rate": "k_failures / num_shots.",
    "eps_plus_clopper_pearson": "One-sided Clopper-Pearson upper bound on failure probability at stated confidence.",
    "repetition_factor_R": "Exact R(eps_plus)=ln(2)/-ln(1/2+2*sqrt(eps_plus)), including k=0 floor R(eps_plus(0))=1.191260465.",
    "passes_eps_gate": "1 if eps_plus < 1/16 as required by DQI verifier; else 0.",
    "score_multiplier_vs_clean": "Normalized cost ratio R(eps_plus) / R(eps_plus(0)) relative to zero observed failures.",
    "illustrative_cost_at_ref_Q2T": "Pedagogical scaling REF_DQI * (R(eps_plus) / R(eps_plus(0))); NaN after gate failure.",
    "m_codeword_positions": "DQI codeword length m (4095).",
    "n_syndromes": "Syndrome count n (70).",
    "gf2_degree": "GF(2^b) degree b (12).",
    "r_accepted_values": "Bent-function support size r (2016 default).",
    # dfthc_lambda_eff_surface.csv (10 cols)
    "Lambda": "Raw LCU normalization Lambda from DF-THC metrics.",
    "E_gap_ha": "SOS gap E_upper - E_SOS in Hartree.",
    "E_upper_ha": "Fixed active-space upper bound E_upper (-22140.27335 Ha).",
    "E_SOS_implied_ha": "Implied E_SOS = E_upper - E_gap.",
    "lambda_eff": "sqrt(E_gap*(2*Lambda-E_gap)) when 0<E_gap<2*Lambda; else NaN.",
    "gap_in_domain": "1 if SOS domain condition 0<E_gap<2*Lambda holds.",
    "passes_Lambda_floor": "1 if Lambda > 49.0 (strict verifier gate).",
    "passes_E_gap_floor": "1 if E_gap > 3.914898 Ha (strict verifier gate).",
    "on_sample_baseline": "1 on the official sample-submission (Lambda, E_gap) point.",
    "lambda_eff_at_Egap_equals_Lambda": "Ridge reference: lambda_eff when E_gap=Lambda (equals Lambda at maximum).",
    # qcc_invsqrt_3m_audit.csv (9 cols)
    "audit_id": "Stable identifier for each verifier-trap or exhaustive tightness check.",
    "category": "Audit category: verifier_false_positive_trap or tightness_audit.",
    "op_range": "Op-index interval or single gate position examined.",
    "primary_metric": "Name of the key scalar metric summarized in observed_value.",
    "observed_value": "Measured numeric outcome for primary_metric.",
    "random_sample_outcome": "Outcome observed under uniform random sampling (2k-10.2k shots), or n/a.",
    "exhaustive_3133452_outcome": "Outcome proven across all 3,133,452 Benchmark I input addresses.",
    "verdict": "Final audit verdict (REJECTED_BY_FULL_AUDIT, TIGHT, GLOBALLY_OPTIMAL, etc.).",
    # qcc_dfthc_truncation_cliff.csv (16 cols)
    "probe_id": "Unique identifier for the DFTHC-SOS truncation probe.",
    "source_family": "Probe family: sample_truncated, compact_rank9_c_trunc, or compact_rank9_b_trunc.",
    "R": "Number of outer rank blocks in the DFTHC-SOS tensor.",
    "B": "Number of basis blocks per outer rank.",
    "C": "Inner Cholesky/factor truncation rank.",
    "brot": "Rotation-angle quantization bit width.",
    "passes_official_gates": "1 if error_1<0.02, error_2<0.02, Lambda>49, and E_gap>3.914898; else 0.",
    "error_1": "Official 1-body Hamiltonian reconstruction error in Hartree.",
    "error_2": "Official 2-body Hamiltonian reconstruction error in Hartree.",
    "T_total": "Total spin-free Toffoli cost (heuristic + angle ROM).",
    "Q_total": "Total shared workspace qubits.",
    "trace_kept_mean": "Mean retained spectral trace fraction after C-truncation (blank for B-truncation probe).",
    "dominant_failure": "Primary official gate violated, or 'none' when strictly passing.",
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
    parser = argparse.ArgumentParser(description="Build dataset-metadata.json for Google QCC Dataset v2.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--readme", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ordered_csvs = [
        "task_reference_baselines.csv",
        "invsqrt_precision_frontier.csv",
        "dqi_clopper_pearson_sensitivity.csv",
        "dfthc_lambda_eff_surface.csv",
        "qcc_invsqrt_3m_audit.csv",
        "qcc_dfthc_truncation_cliff.csv",
    ]
    resources = [build_resource(args.dataset_dir / name) for name in ordered_csvs]
    for extra in (
        "qcc_atlas_cover.png",
        "figures/diag_invsqrt_tolerance_frontier.png",
        "figures/diag_dqi_clopper_pearson_sensitivity.png",
        "figures/diag_dfthc_lambda_eff_surface.png",
        "atlas_summary.json",
        "README.md",
    ):
        if (args.dataset_dir / extra).is_file():
            resources.append({"path": extra, "description": FILE_DESCRIPTIONS[extra]})

    readme_path = args.readme or (args.dataset_dir / "README.md")
    description = readme_path.read_text(encoding="utf-8")
    meta = {
        "title": TITLE,
        "id": DATASET_ID,
        "subtitle": SUBTITLE,
        "licenses": [{"name": "Apache-2.0"}],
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
