#!/usr/bin/env python3
"""Generate Kaggle dataset-metadata.json for PLE & GGA Dataset v2 (100% column coverage)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASET_ID = "hendrichscullen/ple-gga-agent-harness-benchmark-atlas"
TITLE = "PLE & GGA Agent Harness Benchmark Atlas"
SUBTITLE = "29 PLE task traps, 8-model API matrix, artifact limits & fixed 5Hz GGA grid"
KEYWORDS = ["computer science", "education", "engineering", "data visualization"]

FILE_DESCRIPTIONS = {
    "ple_29_dev_task_catalogue.csv": (
        "Complete public PLE dev-set metadata catalogue (29 rows, 16 cols) verified against "
        "official eval/dev_set.yaml (commit 8320f040): deliverable paths, double-prefix flags, "
        "and /app/tools/.apps_data/ MCP export flags."
    ),
    "ple_paper_score_surface.csv": (
        "Dense grid (882 rows) for official paper-score formula s = 0.4*p + 0.6*G*O_prime "
        "showing the G=0 hard-gate ceiling at 0.40."
    ),
    "gga_latency_action_budget.csv": (
        "Real-time GGA harness latency budget (41 rows): 20 fps canvas, 200 ms (5.0 Hz) decision grid "
        "(grid_tick_reference bug fixed from 20 to 5.0 Hz in v2), and mode duty cycles."
    ),
    "ple_8_sponsored_models_matrix.csv": (
        "Compatibility matrix for all 8 Google-sponsored google-cloud/<id> PLE models from "
        "official docs/models.md: APIs, default reasoning, caching rules, and HTTP 400 footguns."
    ),
    "ple_artifact_gate_limits.csv": (
        "Official PLE submission artifact limits and stream timeouts (14 rows) from "
        "docs/artifacts.md and docs/models.md with enforcement tier and failure impact."
    ),
    "ple_gga_cover.png": "1280x640 matplotlib cover banner (no AI imagery).",
    "figures/diag_ple_paper_score_G0_cliff.png": "Diagnostic: paper-score G=0 cliff slice at O'=1.",
    "figures/diag_gga_delay_sensitivity.png": "Diagnostic: live-actor delay vs progress multiplier and effective Hz.",
    "atlas_summary.json": "Build provenance: row counts, kit SHA, SHA-256 of artifacts, leakage posture.",
    "README.md": "Dataset overview, Version 2 changelog, leakage posture, and quick-load snippet.",
}

COL_DESCS = {
    # ple_29_dev_task_catalogue.csv (16 cols)
    "task_id": "Official PLE dev task slug (kebab-case), stable at pinned commit.",
    "discipline": "Engineering discipline bucket: civil, electrical, mechanical, or structural.",
    "grading_type": "Grader class: checks (deterministic tests), rubric (LLM judge), or checks-judge (both).",
    "requires_final_message": "1 if graders read artifacts/final_message.md; 0 if deliverable files alone suffice.",
    "has_mcp_candidate": "Legacy v1 MCP candidate flag; see exports_apps_data_mcp for exact dev_set.yaml coverage.",
    "deliverable_family": "Pedagogical deliverable archetype (IFC BIM, MEP routing script, memo, zip bundle, etc.).",
    "paper_score_gate_applicable": "1 for tasks where deterministic paper-score hard gate G applies; 0 for pure rubric.",
    "primary_failure_risk": "Primary trace-review risk label for harness design (not measured scores).",
    "time_limit_min": "Per-task agent wall clock budget in minutes (360 = 6 h per official dev_set.yaml).",
    "ple_kit_commit": "40-char git SHA of google-research/ple kit used for metadata snapshot.",
    "official_title": "Verbatim task title from official eval/dev_set.yaml.",
    "deliverable_count": "Number of container deliverable paths listed for this task in eval/dev_set.yaml.",
    "primary_deliverable_path": "First deliverable path listed in eval/dev_set.yaml.",
    "uses_double_filesystem_prefix": "1 if task accepts fallback /filesystem/filesystem/.../output/submission.zip; else 0.",
    "exports_apps_data_mcp": "1 if task deliverables export /app/tools/.apps_data/ MCP state; else 0.",
    "task_sha256_prefix": "First 12 hex characters of the task folder SHA-256 digest in eval/dev_set.yaml.",
    # ple_paper_score_surface.csv (9 cols)
    "p_process_fraction": "Soft constraint satisfaction fraction p in [0,1].",
    "O_prime_objective_normalized": "Normalized objective O' vs certified bound and naive baseline in [0,1].",
    "G_hard_gate": "Hard feasibility gate G: 1 pass, 0 fail (one critical miss forces 0).",
    "paper_score_s": "Composite score s = 0.4*p + 0.6*G*O'.",
    "process_term": "Decomposed term 0.4*p.",
    "objective_term": "Decomposed term 0.6*G*O' (zero when G=0).",
    "G0_score_ceiling_at_p": "Maximum s at given p when G=0 (equals 0.4*p).",
    "cliff_lift_if_G1": "s(G=1) - s(G=0) at same p,O' visualizing objective lift when gate passes.",
    "formula": "Literal formula string from public tests/paper_score.py documentation.",
    # gga_latency_action_budget.csv (15 cols)
    "row_id": "Stable row identifier within the budget table.",
    "harness_fps": "Browser game frame rate (20 fps in public kit).",
    "decision_grid_ms": "Milliseconds between Agent.step calls (200 ms = 5.0 Hz grid).",
    "grid_index_per_second": "Canvas frame ticks per second (20 fps nominal rendering cadence).",
    "actor_slot_s": "Reference actor pacing slot ACT_SECONDS (~0.25 s in public stacks).",
    "additional_delay_s": "Synthetic inference/network delay added to actor path for sensitivity sweeps.",
    "effective_period_s": "max(decision_grid, actor_slot, additional_delay) bottleneck period per decision.",
    "effective_decision_hz": "Reciprocal of effective_period_s (5.0 Hz at 200 ms grid_tick_reference; fixed in v2).",
    "delay_sensitivity_progress_mult": "Pedagogical capped-progress multiplier vs delay anchored to public off_line endpoints.",
    "control_mode": "Harness control policy label: live_actor, turn_settle, controller_5hz, coach_plan_spike, or grid_tick_reference.",
    "actor_vlm_duty_cycle": "Fraction of grid points using vision-language actor calls in this mode (0-1 pedagogy).",
    "turn_settle_duty_cycle": "Fraction of grid points waiting for turn/board settle.",
    "controller_5hz_duty_cycle": "Fraction under closed-loop Python controller tick (0.2 s / 5.0 Hz).",
    "commit_skip_fraction": "Estimated fraction of steps in sequence commit skip window.",
    "notes": "Free-text provenance citing public architecture constants only.",
    # ple_8_sponsored_models_matrix.csv (8 cols)
    "model_api": "Exact submission.yaml model_api identifier (google-cloud/<id>).",
    "display_name": "Human-readable model name from official docs/models.md.",
    "supported_apis": "API protocols supported by the model gateway for this model.",
    "default_reasoning_level": "Default reasoning/thinking setting when omitted from requests.",
    "prompt_caching_mode": "Whether prefix caching is automatic or requires explicit ephemeral breakpoints.",
    "http_400_footguns": "Request parameters or patterns known to trigger HTTP 400 rejections.",
    "hosted_tools_policy": "Provider-hosted tools explicitly rejected with HTTP 400 under fair play.",
    # ple_artifact_gate_limits.csv (8 cols)
    "rule_id": "Stable identifier for the artifact validation or stream limit rule.",
    "scope": "Scope affected by the rule (deliverable_file, task_folder, artifacts_dir, repository, model_stream, etc.).",
    "metric": "Measurement constrained by this rule (max_bytes, max_files, max_folders, max_idle_minutes, etc.).",
    "limit_value": "Numeric threshold enforced by the official kit.",
    "unit": "Unit of limit_value (MiB, KiB, bytes, files, folders, minutes).",
    "enforcement_tier": "Consequence category: refused, task_scores_0, truncated, omitted, warning, or dropped_conn.",
    "failure_effect": "Exact outcome described in official docs/artifacts.md or docs/models.md.",
    "source_doc": "Official google-research/ple documentation path.",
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
        fields.append({"name": col, "type": infer_type(col_vals), "description": COL_DESCS[col]})
    assert [fld["name"] for fld in fields] == headers
    return {
        "path": csv_path.name,
        "description": FILE_DESCRIPTIONS[csv_path.name],
        "schema": {"fields": fields},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dataset-metadata.json for PLE & GGA Dataset v2.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--readme", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ordered_csvs = [
        "ple_29_dev_task_catalogue.csv",
        "ple_paper_score_surface.csv",
        "gga_latency_action_budget.csv",
        "ple_8_sponsored_models_matrix.csv",
        "ple_artifact_gate_limits.csv",
    ]
    resources = [build_resource(args.dataset_dir / name) for name in ordered_csvs]
    for extra in (
        "ple_gga_cover.png",
        "figures/diag_ple_paper_score_G0_cliff.png",
        "figures/diag_gga_delay_sensitivity.png",
        "atlas_summary.json",
        "README.md",
    ):
        if (args.dataset_dir / extra).is_file():
            resources.append({"path": extra, "description": FILE_DESCRIPTIONS[extra]})

    readme_path = args.readme or (args.dataset_dir / "README.md")
    meta = {
        "title": TITLE,
        "id": DATASET_ID,
        "subtitle": SUBTITLE,
        "licenses": [{"name": "Apache-2.0"}],
        "keywords": KEYWORDS,
        "collaborators": [],
        "isPrivate": False,
        "description": readme_path.read_text(encoding="utf-8"),
        "resources": resources,
    }
    out_path = args.out or (args.dataset_dir / "dataset-metadata.json")
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total_fields = sum(len(r.get("schema", {}).get("fields", [])) for r in resources)
    print(f"Wrote {out_path} | resources={len(resources)} | total_schema_fields={total_fields}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
