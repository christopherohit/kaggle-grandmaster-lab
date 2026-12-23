#!/usr/bin/env python3
"""Regenerate PLE & GGA Agent Harness Benchmark Atlas (Dataset #5).

Leak-free: public competition metadata and synthetic pedagogy grids only.
No PLE task blobs, artifacts, hidden GGA game IDs, or private scores.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

PLE_KIT_COMMIT = "8320f0402fdca9f42476607f72bcfd5271cd50c9"
TIME_LIMIT_MIN = 360

# Official 29 public dev task IDs + metadata (google-research/ple dev_set.yaml snapshot, w04).
PLE_DEV_TASKS: list[dict] = [
    {
        "task_id": "backfeed-energization-reply",
        "discipline": "electrical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "utility_correspondence",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "cooling-water-flush-plan",
        "discipline": "mechanical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "commissioning_package",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "missing_deliverable",
    },
    {
        "task_id": "data-center-site-model",
        "discipline": "civil",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "ifc4_bim",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "tool_or_environment",
    },
    {
        "task_id": "data-hall-device-takeoff",
        "discipline": "electrical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "boq_zip",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "units_or_arithmetic",
    },
    {
        "task_id": "data-hall-mep-routing",
        "discipline": "mechanical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "mep_routing_py",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "coordinate_authority",
    },
    {
        "task_id": "data-hall-mep-routing-offset",
        "discipline": "mechanical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "mep_routing_py",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "coordinate_authority",
    },
    {
        "task_id": "division-26-specifications",
        "discipline": "electrical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "csi_spec_zip",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "source_or_revision",
    },
    {
        "task_id": "emergency-spillway-check",
        "discipline": "civil",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "hydraulics_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "engineers-estimate-check",
        "discipline": "civil",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 1,
        "deliverable_family": "estimate_mcp_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "mcp_completeness",
    },
    {
        "task_id": "eor-review-corrections",
        "discipline": "structural",
        "grading_type": "checks-judge",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "bid_package_zip",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "hard_gate_G0",
    },
    {
        "task_id": "fill-compaction-acceptance",
        "discipline": "civil",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "earthwork_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "fire-solve-convergence",
        "discipline": "mechanical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "fire_cfd_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "units_or_arithmetic",
    },
    {
        "task_id": "fire-test-validation-memo",
        "discipline": "mechanical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "fire_validation_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "footing-settlement-verification",
        "discipline": "civil",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "geotech_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "units_or_arithmetic",
    },
    {
        "task_id": "foundation-strategy",
        "discipline": "civil",
        "grading_type": "checks-judge",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "foundation_zip",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "hard_gate_G0",
    },
    {
        "task_id": "frame-extension-method",
        "discipline": "civil",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "steel_method_register",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "hard_gate_G0",
    },
    {
        "task_id": "heat-rejection-life-cycle-cost",
        "discipline": "mechanical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "lcc_spreadsheet",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "units_or_arithmetic",
    },
    {
        "task_id": "landscape-sheet-revision",
        "discipline": "civil",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "cad_dxf_resubmittal",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "source_or_revision",
    },
    {
        "task_id": "les-mesh-resolution",
        "discipline": "mechanical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "cfd_mesh_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "lv-cable-sizing",
        "discipline": "electrical",
        "grading_type": "checks-judge",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "electrical_schedule",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "hard_gate_G0",
    },
    {
        "task_id": "mv-conveyance-study",
        "discipline": "electrical",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "mv_study_zip",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "missing_deliverable",
    },
    {
        "task_id": "permission-to-operate-memo",
        "discipline": "electrical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "pto_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "pre-application-capacity-response",
        "discipline": "electrical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "utility_letter",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "roof-deck-design",
        "discipline": "structural",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "structural_calcs",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "units_or_arithmetic",
    },
    {
        "task_id": "seismic-diaphragm-shear",
        "discipline": "structural",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "seismic_loads",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "units_or_arithmetic",
    },
    {
        "task_id": "shoring-design-verification",
        "discipline": "civil",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "shoring_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "solar-supplemental-review",
        "discipline": "electrical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "solar_review_memo",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "domain_reasoning",
    },
    {
        "task_id": "solar-witness-test-package",
        "discipline": "electrical",
        "grading_type": "rubric",
        "requires_final_message": 1,
        "has_mcp_candidate": 0,
        "deliverable_family": "witness_test_scope",
        "paper_score_gate_applicable": 0,
        "primary_failure_risk": "missing_deliverable",
    },
    {
        "task_id": "wind-diaphragm-shear",
        "discipline": "structural",
        "grading_type": "checks",
        "requires_final_message": 0,
        "has_mcp_candidate": 0,
        "deliverable_family": "wind_loads",
        "paper_score_gate_applicable": 1,
        "primary_failure_risk": "units_or_arithmetic",
    },
]

GGA_PUBLIC_GAME_IDS = frozenset(
    {"asteroid_capitalist", "blarglike", "cavebots", "off_line"}
)

# GGA harness reference constants (public architecture notes, w03).
GGA_FPS = 20
GGA_DECISION_MS = 200
GGA_ACT_SECONDS = 0.25
GGA_COMMIT_MAX_S = 1.5
GGA_TURN_SETTLE_S = 0.8
GGA_CTL_TICK_S = 0.2
GGA_PER_DECISION_WALL_S = 90.0
GGA_SERVER_STARTUP_S = 900.0

# Public ablation anchor: optimal off_line script capped progress vs artificial delay.
OFFLINE_SCORE_AT_0S = 0.825
OFFLINE_SCORE_AT_1_25S = 0.118
DELAY_SENS_K = math.log(OFFLINE_SCORE_AT_0S / OFFLINE_SCORE_AT_1_25S) / 1.25


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def paper_score(p: float, g: int, o_prime: float) -> float:
    return 0.4 * p + 0.6 * float(g) * o_prime


def build_ple_catalogue() -> tuple[list[dict], list[str]]:
    assert len(PLE_DEV_TASKS) == 29
    fields = [
        "task_id",
        "discipline",
        "grading_type",
        "requires_final_message",
        "has_mcp_candidate",
        "deliverable_family",
        "paper_score_gate_applicable",
        "primary_failure_risk",
        "time_limit_min",
        "ple_kit_commit",
    ]
    rows = []
    for t in PLE_DEV_TASKS:
        rows.append({**t, "time_limit_min": TIME_LIMIT_MIN, "ple_kit_commit": PLE_KIT_COMMIT})
    ids = {r["task_id"] for r in rows}
    assert len(ids) == 29
    return rows, fields


def build_paper_score_surface() -> tuple[list[dict], list[str]]:
    fields = [
        "p_process_fraction",
        "O_prime_objective_normalized",
        "G_hard_gate",
        "paper_score_s",
        "process_term",
        "objective_term",
        "G0_score_ceiling_at_p",
        "cliff_lift_if_G1",
        "formula",
    ]
    formula = "s = 0.4*p + 0.6*G*O_prime"
    rows: list[dict] = []
    grid = np.linspace(0.0, 1.0, 21)
    for p in grid:
        p_f = round(float(p), 4)
        ceiling = round(0.4 * p_f, 6)
        for o in grid:
            o_f = round(float(o), 4)
            for g in (0, 1):
                s = paper_score(p_f, g, o_f)
                proc = 0.4 * p_f
                obj = 0.6 * float(g) * o_f
                lift = round(paper_score(p_f, 1, o_f) - paper_score(p_f, 0, o_f), 6)
                rows.append(
                    {
                        "p_process_fraction": p_f,
                        "O_prime_objective_normalized": o_f,
                        "G_hard_gate": g,
                        "paper_score_s": round(s, 6),
                        "process_term": round(proc, 6),
                        "objective_term": round(obj, 6),
                        "G0_score_ceiling_at_p": round(ceiling, 6),
                        "cliff_lift_if_G1": lift,
                        "formula": formula,
                    }
                )
    return rows, fields


def delay_sensitivity_multiplier(effective_delay_s: float) -> float:
    """Pedagogical RT real-time decay from public off_line ablation endpoints."""
    if effective_delay_s <= 0:
        return OFFLINE_SCORE_AT_0S
    return OFFLINE_SCORE_AT_0S * math.exp(-DELAY_SENS_K * effective_delay_s)


def build_gga_latency_budget() -> tuple[list[dict], list[str]]:
    fields = [
        "row_id",
        "harness_fps",
        "decision_grid_ms",
        "grid_index_per_second",
        "actor_slot_s",
        "additional_delay_s",
        "effective_period_s",
        "effective_decision_hz",
        "delay_sensitivity_progress_mult",
        "control_mode",
        "actor_vlm_duty_cycle",
        "turn_settle_duty_cycle",
        "controller_5hz_duty_cycle",
        "commit_skip_fraction",
        "notes",
    ]
    rows: list[dict] = []
    rid = 0
    delays = [0.0, 0.05, 0.1, 0.25, 0.4, 0.5, 0.75, 1.0, 1.25]
    modes = [
        ("live_actor", 1.0, 0.0, 0.0, 0.08),
        ("turn_settle", 0.15, 0.65, 0.0, 0.05),
        ("controller_5hz", 0.05, 0.1, 0.75, 0.12),
        ("coach_plan_spike", 0.2, 0.0, 0.3, 0.15),
    ]
    for delay in delays:
        for mode, actor_dc, turn_dc, ctl_dc, commit_frac in modes:
            rid += 1
            eff_period = max(GGA_DECISION_MS / 1000.0, GGA_ACT_SECONDS, delay)
            eff_hz = 1.0 / eff_period
            mult = delay_sensitivity_multiplier(delay)
            rows.append(
                {
                    "row_id": rid,
                    "harness_fps": GGA_FPS,
                    "decision_grid_ms": GGA_DECISION_MS,
                    "grid_index_per_second": GGA_FPS,
                    "actor_slot_s": GGA_ACT_SECONDS,
                    "additional_delay_s": round(delay, 4),
                    "effective_period_s": round(eff_period, 4),
                    "effective_decision_hz": round(eff_hz, 4),
                    "delay_sensitivity_progress_mult": round(mult, 6),
                    "control_mode": mode,
                    "actor_vlm_duty_cycle": actor_dc,
                    "turn_settle_duty_cycle": turn_dc,
                    "controller_5hz_duty_cycle": ctl_dc,
                    "commit_skip_fraction": commit_frac,
                    "notes": (
                        "Pedagogy from public GGA harness: 20fps, 200ms grid; "
                        "mult anchors off_line script 0.825@0s vs 0.118@1.25s"
                    ),
                }
            )
    # Reference rows: pure grid cadence without mode overlay
    for gi in range(5):
        rid += 1
        t_s = gi * (GGA_DECISION_MS / 1000.0)
        rows.append(
            {
                "row_id": rid,
                "harness_fps": GGA_FPS,
                "decision_grid_ms": GGA_DECISION_MS,
                "grid_index_per_second": GGA_FPS,
                "actor_slot_s": GGA_ACT_SECONDS,
                "additional_delay_s": 0.0,
                "effective_period_s": GGA_DECISION_MS / 1000.0,
                "effective_decision_hz": 1000.0 / GGA_DECISION_MS,
                "delay_sensitivity_progress_mult": OFFLINE_SCORE_AT_0S,
                "control_mode": "grid_tick_reference",
                "actor_vlm_duty_cycle": float(gi % 2),
                "turn_settle_duty_cycle": 0.0,
                "controller_5hz_duty_cycle": 0.0,
                "commit_skip_fraction": 0.0,
                "notes": f"Grid point {gi} at elapsed {t_s:.2f}s (20fps canvas, 5.0Hz Agent.step grid); game does not wait",
            }
        )
    return rows, fields


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )


def figure_cover() -> None:
    _style_matplotlib()
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.05,
        0.72,
        "PLE & GGA Agent Harness\nBenchmark Atlas",
        color="#f8fafc",
        fontsize=28,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0.05,
        0.48,
        "29 public PLE dev tasks  •  paper-score G=0 cliff  •  20fps / 200ms GGA grid",
        color="#94a3b8",
        fontsize=13,
        ha="left",
        va="center",
    )
    for i, (label, col) in enumerate(
        [("PLE catalogue", "#38bdf8"), ("s=0.4p+0.6GO′", "#a78bfa"), ("Latency budget", "#34d399")]
    ):
        ax.add_patch(
            plt.Rectangle((0.05 + i * 0.31, 0.22), 0.27, 0.12, color=col, alpha=0.9, ec="none")
        )
        ax.text(0.185 + i * 0.31, 0.28, label, color="#0f172a", fontsize=11, fontweight="bold", ha="center")
    ax.text(
        0.05,
        0.06,
        "Metadata & pedagogy only — zero task payloads, zero hidden games",
        color="#64748b",
        fontsize=10,
        ha="left",
    )
    fig.savefig(
        ROOT / "ple_gga_cover.png",
        dpi=100,
        bbox_inches=None,
        pad_inches=0,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def figure_paper_cliff(surface_rows: list[dict]) -> None:
    _style_matplotlib()
    g1 = [r for r in surface_rows if r["G_hard_gate"] == 1 and r["O_prime_objective_normalized"] == 1.0]
    g0 = [r for r in surface_rows if r["G_hard_gate"] == 0 and r["O_prime_objective_normalized"] == 1.0]
    g1.sort(key=lambda r: r["p_process_fraction"])
    g0.sort(key=lambda r: r["p_process_fraction"])
    p = np.array([r["p_process_fraction"] for r in g1])
    s1 = np.array([r["paper_score_s"] for r in g1])
    s0 = np.array([r["paper_score_s"] for r in g0])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(p, s0, s1, color="#c4b5fd", alpha=0.45, label="lift from G=1 at O′=1")
    ax.plot(p, s0, color="#ef4444", lw=2.5, label="G=0 ceiling (O′ ignored)")
    ax.plot(p, s1, color="#22c55e", lw=2.5, label="G=1 at O′=1")
    ax.axhline(0.4, color="#64748b", ls="--", lw=1, label="max score when G=0 (p=1)")
    ax.set_xlabel("p (soft constraint fraction)")
    ax.set_ylabel("paper score s")
    ax.set_title("PLE paper-score hard gate: G=0 cliff (official tests/paper_score.py)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(FIGURES / "diag_ple_paper_score_G0_cliff.png", bbox_inches="tight", dpi=140)
    plt.close(fig)


def figure_gga_delay(lat_rows: list[dict]) -> None:
    _style_matplotlib()
    live = [r for r in lat_rows if r["control_mode"] == "live_actor"]
    live.sort(key=lambda r: r["additional_delay_s"])
    d = np.array([r["additional_delay_s"] for r in live])
    m = np.array([r["delay_sensitivity_progress_mult"] for r in live])
    hz = np.array([r["effective_decision_hz"] for r in live])
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(d, m, color="#2563eb", marker="o", label="capped progress mult (off_line anchor)")
    ax1.set_xlabel("Additional actor delay (s)")
    ax1.set_ylabel("Progress multiplier", color="#2563eb")
    ax2 = ax1.twinx()
    ax2.plot(d, hz, color="#f97316", marker="s", ls="--", label="effective decision Hz")
    ax2.set_ylabel("Effective Hz", color="#f97316")
    ax1.set_title("GGA real-time sensitivity: 200ms grid vs inference delay (live actor mode)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
    fig.savefig(FIGURES / "diag_gga_delay_sensitivity.png", bbox_inches="tight", dpi=140)
    plt.close(fig)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    cat_rows, cat_fields = build_ple_catalogue()
    surf_rows, surf_fields = build_paper_score_surface()
    lat_rows, lat_fields = build_gga_latency_budget()

    write_csv(ROOT / "ple_29_dev_task_catalogue.csv", cat_fields, cat_rows)
    write_csv(ROOT / "ple_paper_score_surface.csv", surf_fields, surf_rows)
    write_csv(ROOT / "gga_latency_action_budget.csv", lat_fields, lat_rows)

    figure_cover()
    figure_paper_cliff(surf_rows)
    figure_gga_delay(lat_rows)

    artifacts = [
        "ple_29_dev_task_catalogue.csv",
        "ple_paper_score_surface.csv",
        "gga_latency_action_budget.csv",
        "ple_gga_cover.png",
        "figures/diag_ple_paper_score_G0_cliff.png",
        "figures/diag_gga_delay_sensitivity.png",
    ]
    summary = {
        "dataset_slug": "hendrichscullen/ple-gga-agent-harness-benchmark-atlas",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "ple_kit_commit": PLE_KIT_COMMIT,
        "ple_dev_task_count": len(cat_rows),
        "gga_public_game_allowlist": sorted(GGA_PUBLIC_GAME_IDS),
        "row_counts": {
            "ple_29_dev_task_catalogue": len(cat_rows),
            "ple_paper_score_surface": len(surf_rows),
            "gga_latency_action_budget": len(lat_rows),
        },
        "gga_reference_constants": {
            "fps": GGA_FPS,
            "decision_ms": GGA_DECISION_MS,
            "ACT_SECONDS": GGA_ACT_SECONDS,
            "COMMIT_MAX_S": GGA_COMMIT_MAX_S,
            "TURN_SETTLE_S": GGA_TURN_SETTLE_S,
            "per_decision_wall_s": GGA_PER_DECISION_WALL_S,
        },
        "artifact_sha256": {a: file_sha256(ROOT / a) for a in artifacts},
        "build_seconds": round(time.time() - t0, 2),
        "leakage_posture": "public_metadata_and_synthetic_grids_only",
    }
    (ROOT / "atlas_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()