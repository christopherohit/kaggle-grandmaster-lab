#!/usr/bin/env python3
"""Regenerate Google QCC Verifier Atlas CSVs and matplotlib figures from official verifier math.

Leak-free: no .kmb/.npz payloads, no private salts, no leaderboard circuit bytes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
VERIFIERS = REPO / "quantum_qcc" / "verifiers" / "verifiers"
OUT = ROOT
FIGURES = OUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(VERIFIERS / "invsqrt"))
sys.path.insert(0, str(VERIFIERS / "dqi"))
sys.path.insert(0, str(VERIFIERS / "dfthcsos"))

# Verifier modules import kickmix at load time; builder only needs pure-Python math helpers.
import types as _types

sys.modules.setdefault("kickmix", _types.ModuleType("kickmix"))

from verify_submission_invsqrt import (  # noqa: E402
    ProblemSpecInvSqrt,
    reference_values,
)
from verify_submission_dqi import (  # noqa: E402
    DEFAULT_LOG2_DELTA,
    DEFAULT_NUM_SHOTS,
    ProblemSpecDQI,
    clopper_pearson_upper_bound,
    repetition_overhead,
)
from scoreinfra.reference import (  # noqa: E402
    BASELINE_SHAPE,
    ELECTRONS,
    ORBITALS,
    UPPER_ENERGY,
    SYSTEM,
)

TURN_SCALE = float(1 << 64)

# Official sample-submission metrics (SCORING_README.md / competition kit).
REF_DFTHC = {
    "score": 3_355_599_588.3155365,
    "lambda_eff": 49.30136925057438,
    "Lambda": 308.4559397330944,
    "E_gap": 3.965477244291833,
    "T_total": 93_237,
    "Q_total": 730,
}
REF_INVSQLRT = 2_076_774.233715282
REF_DQI = 24_439_463_583_672.93


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def build_task_reference_baselines() -> tuple[list[dict], list[str]]:
    fields = [
        "task_id",
        "task_display_name",
        "score_formula",
        "score_direction",
        "reference_verified_cost",
        "reference_lambda_eff",
        "reference_Lambda",
        "reference_E_gap_ha",
        "reference_T_metric",
        "reference_Q_metric",
        "default_num_shots",
        "verifier_entrypoint",
        "seed_digest_policy",
        "fail_policy",
        "source_doc",
        "notes",
    ]
    rows = [
        {
            "task_id": "dfthcsos",
            "task_display_name": "DFTHC-SOS (FeMoCo76o113e)",
            "score_formula": "lambda_eff * T_total * Q_total",
            "score_direction": "lower_better",
            "reference_verified_cost": REF_DFTHC["score"],
            "reference_lambda_eff": REF_DFTHC["lambda_eff"],
            "reference_Lambda": REF_DFTHC["Lambda"],
            "reference_E_gap_ha": REF_DFTHC["E_gap"],
            "reference_T_metric": REF_DFTHC["T_total"],
            "reference_Q_metric": REF_DFTHC["Q_total"],
            "default_num_shots": 64 * (ORBITALS + BASELINE_SHAPE[0] * BASELINE_SHAPE[1]),
            "verifier_entrypoint": "dfthcsos/verify.py",
            "seed_digest_policy": "SHA-256(angle_k_*.kmb ordered + NPZ arrays); --salt merges into HMR seed",
            "fail_policy": "any_fail_zeros_submission_lb",
            "source_doc": "quantum_qcc/verifiers/verifiers/dfthcsos/SCORING_README.md",
            "notes": "Sample kit baseline; Lambda>49 Ha and E_gap>3.914898 Ha strict gates.",
        },
        {
            "task_id": "invsqrt",
            "task_display_name": "Benchmark I — phase by beta/sqrt(x)",
            "score_formula": "Q * (mean_toffoli_per_shot + mean_T_per_shot/4)",
            "score_direction": "lower_better",
            "reference_verified_cost": REF_INVSQLRT,
            "reference_lambda_eff": "",
            "reference_Lambda": "",
            "reference_E_gap_ha": "",
            "reference_T_metric": "",
            "reference_Q_metric": "",
            "default_num_shots": ProblemSpecInvSqrt.for_n_p(10).num_shots,
            "verifier_entrypoint": "invsqrt/verify_submission_invsqrt.py",
            "seed_digest_policy": "SHA-256(canonical .kmb); optional --salt",
            "fail_policy": "any_fail_zeros_submission_lb",
            "source_doc": "quantum_qcc/verifiers/verifiers/invsqrt/verify_submission_invsqrt.py",
            "notes": "NR reference circuit cost at n_p=10, shots_per_x=64; not frontier-optimized.",
        },
        {
            "task_id": "dqi",
            "task_display_name": "Benchmark II — DQI Reed-Solomon decoder",
            "score_formula": "R(eps_plus) * Q^2 * mean_toffoli_per_shot",
            "score_direction": "lower_better",
            "reference_verified_cost": REF_DQI,
            "reference_lambda_eff": "",
            "reference_Lambda": "",
            "reference_E_gap_ha": "",
            "reference_T_metric": "",
            "reference_Q_metric": "",
            "default_num_shots": DEFAULT_NUM_SHOTS,
            "verifier_entrypoint": "dqi/verify_submission_dqi.py",
            "seed_digest_policy": "SHA-256(canonical .kmb); optional --salt",
            "fail_policy": "any_fail_zeros_submission_lb",
            "source_doc": "quantum_qcc/verifiers/verifiers/dqi/verify_submission_dqi.py",
            "notes": "Clopper-Pearson eps_plus < 1/16 required; log2_delta=-128 default.",
        },
        {
            "task_id": "leaderboard_combined",
            "task_display_name": "Public three-task geometric mean (pedagogy)",
            "score_formula": "(REF_invsqrt/cost_i * REF_dqi/cost_d * REF_dfthc/cost_c)^(1/3)",
            "score_direction": "higher_better",
            "reference_verified_cost": 1.0,
            "reference_lambda_eff": "",
            "reference_Lambda": "",
            "reference_E_gap_ha": "",
            "reference_T_metric": "",
            "reference_Q_metric": "",
            "default_num_shots": "",
            "verifier_entrypoint": "n/a",
            "seed_digest_policy": "Hidden per-task salt on private leaderboard",
            "fail_policy": "failed task ratio treated as 0",
            "source_doc": "swarm_wave1/w01_quantum_dfthc.md",
            "notes": "Educational only; attach competition verifiers to re-verify costs locally.",
        },
    ]
    return rows, fields


def build_invsqrt_precision_frontier() -> tuple[list[dict], list[str]]:
    spec = ProblemSpecInvSqrt.for_n_p(10)
    xs = np.unique(
        np.clip(
            np.round(np.logspace(0, math.log10(spec.max_x), num=256)).astype(np.int64),
            1,
            spec.max_x,
        )
    )
    targets_u64, tols_u64 = reference_values(spec, xs)
    fields = [
        "x",
        "log10_x",
        "sqrt_x",
        "target_phase_turns",
        "tolerance_turns",
        "tol_over_target",
        "beta",
        "precision_bits",
        "max_x",
        "shots_per_x",
        "n_p",
        "register_width_qubits",
    ]
    rows = []
    beta_f = float(spec.beta)
    for x, tgt_u, tol_u in zip(xs, targets_u64, tols_u64, strict=True):
        tgt_turns = int(tgt_u) / TURN_SCALE
        tol_turns = int(tol_u) / TURN_SCALE
        if tgt_turns > 0.5:
            tgt_turns -= 1.0
        rows.append(
            {
                "x": int(x),
                "log10_x": math.log10(float(x)),
                "sqrt_x": math.sqrt(float(x)),
                "target_phase_turns": tgt_turns,
                "tolerance_turns": tol_turns,
                "tol_over_target": tol_turns / max(abs(tgt_turns), 1e-30),
                "beta": beta_f,
                "precision_bits": spec.precision_bits,
                "max_x": spec.max_x,
                "shots_per_x": spec.shots_per_x,
                "n_p": 10,
                "register_width_qubits": spec.width,
            }
        )
    return rows, fields


def build_dqi_clopper_pearson_sensitivity() -> tuple[list[dict], list[str]]:
    spec = ProblemSpecDQI.benchmark_instance()
    n = spec.num_shots
    log2_delta = DEFAULT_LOG2_DELTA
    fields = [
        "num_shots",
        "log2_delta",
        "k_failures",
        "empirical_fail_rate",
        "eps_plus_clopper_pearson",
        "repetition_factor_R",
        "passes_eps_gate",
        "score_multiplier_vs_clean",
        "illustrative_cost_at_ref_Q2T",
        "m_codeword_positions",
        "n_syndromes",
        "gf2_degree",
        "r_accepted_values",
    ]
    rows = []
    ref_score_clean = REF_DQI
    eps_zero = clopper_pearson_upper_bound(0, n, log2_delta=log2_delta)
    r_zero = repetition_overhead(eps_zero)
    for k in range(0, 2501):
        eps = clopper_pearson_upper_bound(k, n, log2_delta=log2_delta)
        if eps >= 1 / 16:
            break
        try:
            r_fac = repetition_overhead(eps)
        except ValueError:
            break
        mult_vs_clean = r_fac / r_zero
        rows.append(
            {
                "num_shots": n,
                "log2_delta": log2_delta,
                "k_failures": k,
                "empirical_fail_rate": k / n,
                "eps_plus_clopper_pearson": eps,
                "repetition_factor_R": r_fac,
                "passes_eps_gate": 1,
                "score_multiplier_vs_clean": mult_vs_clean,
                "illustrative_cost_at_ref_Q2T": ref_score_clean * mult_vs_clean,
                "m_codeword_positions": spec.m,
                "n_syndromes": spec.n,
                "gf2_degree": spec.degree,
                "r_accepted_values": spec.r,
            }
        )
    # First failing k (if within sweep)
    for k in range(rows[-1]["k_failures"] + 1, rows[-1]["k_failures"] + 50):
        eps = clopper_pearson_upper_bound(k, n, log2_delta=log2_delta)
        r_fac = float("nan")
        if eps < 1 / 16:
            try:
                r_fac = repetition_overhead(eps)
            except ValueError:
                pass
        mult_vs_clean = (r_fac / r_zero) if math.isfinite(r_fac) else float("nan")
        rows.append(
            {
                "num_shots": n,
                "log2_delta": log2_delta,
                "k_failures": k,
                "empirical_fail_rate": k / n,
                "eps_plus_clopper_pearson": eps,
                "repetition_factor_R": r_fac,
                "passes_eps_gate": int(eps < 1 / 16),
                "score_multiplier_vs_clean": mult_vs_clean,
                "illustrative_cost_at_ref_Q2T": float("nan"),
                "m_codeword_positions": spec.m,
                "n_syndromes": spec.n,
                "gf2_degree": spec.degree,
                "r_accepted_values": spec.r,
            }
        )
        if eps >= 1 / 16:
            break
    return rows, fields


def build_dfthc_lambda_eff_surface() -> tuple[list[dict], list[str]]:
    fields = [
        "Lambda",
        "E_gap_ha",
        "E_upper_ha",
        "E_SOS_implied_ha",
        "lambda_eff",
        "gap_in_domain",
        "passes_Lambda_floor",
        "passes_E_gap_floor",
        "on_sample_baseline",
        "lambda_eff_at_Egap_equals_Lambda",
    ]
    e_upper = UPPER_ENERGY
    lambda_floor = 49.0
    egap_floor = 3.914898
    lambdas = np.linspace(50.0, 420.0, 75)
    rows = []
    for lam in lambdas:
        # E_gap from just above 0 to just below 2*Lambda
        egaps = np.linspace(max(0.5, egap_floor - 1.0), min(2 * lam - 0.05, lam + 40.0), 60)
        for eg in egaps:
            in_dom = 0.0 < eg < 2 * lam
            leff = math.sqrt(eg * (2 * lam - eg)) if in_dom else float("nan")
            on_baseline = int(
                math.isclose(lam, REF_DFTHC["Lambda"], rel_tol=1e-6)
                and math.isclose(eg, REF_DFTHC["E_gap"], rel_tol=1e-6)
            )
            rows.append(
                {
                    "Lambda": lam,
                    "E_gap_ha": eg,
                    "E_upper_ha": e_upper,
                    "E_SOS_implied_ha": e_upper - eg,
                    "lambda_eff": leff,
                    "gap_in_domain": int(in_dom),
                    "passes_Lambda_floor": int(lam > lambda_floor),
                    "passes_E_gap_floor": int(eg > egap_floor),
                    "on_sample_baseline": on_baseline,
                    "lambda_eff_at_Egap_equals_Lambda": lam,
                }
            )
    # Annotate max lambda_eff ridge (E_gap = Lambda) per Lambda
    ridge = {}
    for r in rows:
        if not r["gap_in_domain"]:
            continue
        lam_k = r["Lambda"]
        if abs(r["E_gap_ha"] - lam_k) < 0.08:
            ridge[lam_k] = max(ridge.get(lam_k, 0.0), r["lambda_eff"])
    for r in rows:
        r["lambda_eff_at_Egap_equals_Lambda"] = ridge.get(r["Lambda"], r["Lambda"])
    return rows, fields


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8f9fb",
            "axes.edgecolor": "#4a5568",
            "axes.labelcolor": "#1a202c",
            "text.color": "#1a202c",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "-",
            "lines.linewidth": 1.8,
        }
    )


def figure_cover() -> None:
    _style_matplotlib()
    fig, ax = plt.subplots(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.05,
        0.72,
        "Google Quantum Circuit Compilation",
        color="#e2e8f0",
        fontsize=28,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0.05,
        0.52,
        "Verifier Atlas & Salt-Robustness Ledger",
        color="#93c5fd",
        fontsize=20,
        ha="left",
        va="center",
    )
    ax.text(
        0.05,
        0.32,
        "DFTHC-SOS  •  invsqrt  •  DQI  |  Official formulas, zero circuit payloads",
        color="#94a3b8",
        fontsize=13,
        ha="left",
        va="center",
    )
    for i, (label, col) in enumerate(
        [("λ_eff×T×Q", "#f472b6"), ("Q×C", "#34d399"), ("R·Q²·T", "#fbbf24")]
    ):
        ax.add_patch(
            plt.Rectangle((0.05 + i * 0.22, 0.12), 0.18, 0.1, color=col, alpha=0.85, ec="none")
        )
        ax.text(0.14 + i * 0.22, 0.17, label, color="#0f172a", fontsize=12, fontweight="bold", ha="center")
    ax.text(
        0.05,
        0.03,
        f"FeMoCo76o113e  N={ORBITALS}  η={ELECTRONS}  |  matplotlib diagnostic edition",
        color="#64748b",
        fontsize=10,
        ha="left",
    )
    fig.savefig(
        OUT / "qcc_atlas_cover.png",
        dpi=100,
        bbox_inches=None,
        pad_inches=0,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def figure_invsqrt(rows: list[dict]) -> None:
    _style_matplotlib()
    x = np.array([r["x"] for r in rows])
    tol = np.array([r["tolerance_turns"] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.loglog(x, tol, color="#2563eb", label=r"$\mathrm{tol}(x)=2^{-24}\beta/\sqrt{x}$ (turns)")
    ax.set_xlabel("Address x")
    ax.set_ylabel("Phase tolerance (turns)")
    ax.set_title("InvSqrt verifier precision frontier (official reference_values)")
    ax.legend(loc="upper right")
    fig.savefig(FIGURES / "diag_invsqrt_tolerance_frontier.png", bbox_inches="tight", dpi=140)
    plt.close(fig)


def figure_dqi(rows: list[dict]) -> None:
    _style_matplotlib()
    ok = [r for r in rows if r["passes_eps_gate"] == 1]
    k = np.array([r["k_failures"] for r in ok])
    rfac = np.array([r["repetition_factor_R"] for r in ok])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(k, rfac, color="#059669")
    ax.set_xlabel("Failed shots k (of 102,400)")
    ax.set_ylabel("Repetition factor R(ε₊)")
    ax.set_title("DQI Clopper–Pearson sensitivity (δ=2⁻¹²⁸)")
    ax.axvline(0, color="#cbd5e1", lw=0.8)
    fig.savefig(FIGURES / "diag_dqi_clopper_pearson_sensitivity.png", bbox_inches="tight", dpi=140)
    plt.close(fig)


def figure_dfthc(rows: list[dict]) -> None:
    _style_matplotlib()
    valid = [r for r in rows if r["gap_in_domain"]]
    lam = np.array([r["Lambda"] for r in valid])
    eg = np.array([r["E_gap_ha"] for r in valid])
    z = np.array([r["lambda_eff"] for r in valid])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sc = ax.tricontourf(lam, eg, z, levels=28, cmap="magma")
    fig.colorbar(sc, ax=ax, label="λ_eff (Ha)")
    ax.scatter(
        [REF_DFTHC["Lambda"]],
        [REF_DFTHC["E_gap"]],
        s=80,
        c="white",
        edgecolors="#22d3ee",
        linewidths=2,
        zorder=5,
        label="sample baseline",
    )
    ax.axhline(3.914898, color="#64748b", ls="--", lw=1, label="E_gap floor")
    ax.axvline(49.0, color="#94a3b8", ls=":", lw=1, label="Λ floor")
    ax.set_xlabel("LCU normalization Λ")
    ax.set_ylabel("SOS gap E_gap (Ha)")
    ax.set_title("DFTHC λ_eff = √(E_gap(2Λ−E_gap)) verifier surface")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(FIGURES / "diag_dfthc_lambda_eff_surface.png", bbox_inches="tight", dpi=140)
    plt.close(fig)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    task_rows, task_fields = build_task_reference_baselines()
    inv_rows, inv_fields = build_invsqrt_precision_frontier()
    dqi_rows, dqi_fields = build_dqi_clopper_pearson_sensitivity()
    dfthc_rows, dfthc_fields = build_dfthc_lambda_eff_surface()

    write_csv(OUT / "task_reference_baselines.csv", task_fields, task_rows)
    write_csv(OUT / "invsqrt_precision_frontier.csv", inv_fields, inv_rows)
    write_csv(OUT / "dqi_clopper_pearson_sensitivity.csv", dqi_fields, dqi_rows)
    write_csv(OUT / "dfthc_lambda_eff_surface.csv", dfthc_fields, dfthc_rows)

    figure_cover()
    figure_invsqrt(inv_rows)
    figure_dqi(dqi_rows)
    figure_dfthc(dfthc_rows)

    artifacts = [
        "task_reference_baselines.csv",
        "invsqrt_precision_frontier.csv",
        "dqi_clopper_pearson_sensitivity.csv",
        "dfthc_lambda_eff_surface.csv",
        "qcc_atlas_cover.png",
        "figures/diag_invsqrt_tolerance_frontier.png",
        "figures/diag_dqi_clopper_pearson_sensitivity.png",
        "figures/diag_dfthc_lambda_eff_surface.png",
    ]
    summary = {
        "dataset_slug": "hendrichscullen/google-qcc-verifier-atlas-salt-ledger",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "system": SYSTEM,
        "orbitals": ORBITALS,
        "electrons": ELECTRONS,
        "row_counts": {
            "task_reference_baselines": len(task_rows),
            "invsqrt_precision_frontier": len(inv_rows),
            "dqi_clopper_pearson_sensitivity": len(dqi_rows),
            "dfthc_lambda_eff_surface": len(dfthc_rows),
        },
        "reference_costs": {
            "dfthcsos": REF_DFTHC["score"],
            "invsqrt": REF_INVSQLRT,
            "dqi": REF_DQI,
        },
        "verifier_root": VERIFIERS.name,
        "artifact_sha256": {a: file_sha256(OUT / a) for a in artifacts},
        "build_seconds": round(time.time() - t0, 2),
        "leakage_posture": "schemas_and_verifier_math_only",
    }
    (OUT / "atlas_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()