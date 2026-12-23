#!/usr/bin/env python3
"""Generate PLE & GGA v2 audit CSVs, fixed GGA 5Hz latency table, and dual-panel hero chart.

Strictly derived from public Apache-2.0 google-research/ple docs & eval/dev_set.yaml.
Zero private harness code, zero dev scores, zero hidden GGA game IDs.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

CAT_FIELDS = [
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
    # v2 enriched official dev_set.yaml columns
    "official_title",
    "deliverable_count",
    "primary_deliverable_path",
    "uses_double_filesystem_prefix",
    "exports_apps_data_mcp",
    "task_sha256_prefix",
]

MODEL_FIELDS = [
    "model_api",
    "display_name",
    "supported_apis",
    "default_reasoning_level",
    "prompt_caching_mode",
    "http_400_footguns",
    "hosted_tools_policy",
    "notes",
]

LIMIT_FIELDS = [
    "rule_id",
    "scope",
    "metric",
    "limit_value",
    "unit",
    "enforcement_tier",
    "failure_effect",
    "source_doc",
]

SPONSORED_MODELS = [
    {
        "model_api": "google-cloud/gemini-4-argon",
        "display_name": "Gemini 4 Argon",
        "supported_apis": "OpenAI Chat Completions; Gemini API",
        "default_reasoning_level": "high",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Rejects thinkingBudget (even 0); use reasoning_effort low/medium/high (MAX reasons less than high)",
        "hosted_tools_policy": "Blocked (HTTP 400): Google Search, URL context, code execution",
        "notes": "Up to 65,536 output tokens within 1,048,576 shared context window; use function tools in container.",
    },
    {
        "model_api": "google-cloud/gemini-3.8-flash",
        "display_name": "Gemini 3.8 Flash",
        "supported_apis": "OpenAI Chat Completions; Gemini API",
        "default_reasoning_level": "high",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Hosted tools rejected with HTTP 400; pass explicit reasoning_effort to lower cost/latency",
        "hosted_tools_policy": "Blocked (HTTP 400): Google Search, URL context, code execution",
        "notes": "Fast Google-sponsored option; supports streaming and non-streaming tool calling.",
    },
    {
        "model_api": "google-cloud/gemini-3.1-pro-preview",
        "display_name": "Gemini 3.1 Pro (preview)",
        "supported_apis": "OpenAI Chat Completions; Gemini API",
        "default_reasoning_level": "high",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Hosted tools rejected with HTTP 400; pass explicit reasoning_effort to lower level",
        "hosted_tools_policy": "Blocked (HTTP 400): Google Search, URL context, code execution",
        "notes": "Native Gemini API supported by agy-gemini and pi-opus on Gemini.",
    },
    {
        "model_api": "google-cloud/claude-opus-5-5",
        "display_name": "Claude Opus 5.5",
        "supported_apis": "OpenAI Chat Completions; Anthropic Messages",
        "default_reasoning_level": "max",
        "prompt_caching_mode": "explicit_ephemeral_breakpoints_max_4",
        "http_400_footguns": "Rejects temperature, top_p, top_k, budget_tokens, thinking=disabled, forced tool_choice (required/any/tool)",
        "hosted_tools_policy": "Blocked (HTTP 400): web search, web fetch, code execution",
        "notes": "Set max_tokens=32000; mark system+latest message ephemeral cache_control; Claude Code CLI needs API_FORCE_IDLE_TIMEOUT=0.",
    },
    {
        "model_api": "google-cloud/gpt-oss-120b",
        "display_name": "gpt-oss 120B",
        "supported_apis": "OpenAI Chat Completions",
        "default_reasoning_level": "high",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Hosted tools rejected with HTTP 400; do not call undeclared model (returns HTTP 403)",
        "hosted_tools_policy": "Blocked (HTTP 400): web_search_options, file search, code interpreter, computer use, remote MCP",
        "notes": "OpenAI Chat Completions endpoint only; supports streaming and non-streaming tool calling.",
    },
    {
        "model_api": "google-cloud/glm-5.2",
        "display_name": "GLM 5.2",
        "supported_apis": "OpenAI Chat Completions",
        "default_reasoning_level": "max",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Do not retry HTTP 400 unchanged; idle egress timeout is 30 min with zero bytes transferred",
        "hosted_tools_policy": "Blocked (HTTP 400): provider-hosted tools",
        "notes": "Default highest reasoning level (max); stream long generations.",
    },
    {
        "model_api": "google-cloud/gemma-4-26b",
        "display_name": "Gemma 4 26B A4B",
        "supported_apis": "OpenAI Chat Completions",
        "default_reasoning_level": "provider_default",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Only declared model_api permitted by gateway (other models return HTTP 403)",
        "hosted_tools_policy": "Blocked (HTTP 400): provider-hosted tools",
        "notes": "Compact open-weights Google-sponsored option via OpenAI Chat Completions.",
    },
    {
        "model_api": "google-cloud/llama-4-maverick",
        "display_name": "Llama 4 Maverick 17B 128E",
        "supported_apis": "OpenAI Chat Completions",
        "default_reasoning_level": "provider_default",
        "prompt_caching_mode": "automatic",
        "http_400_footguns": "Only declared model_api permitted by gateway (other models return HTTP 403)",
        "hosted_tools_policy": "Blocked (HTTP 400): provider-hosted tools",
        "notes": "MoE Google-sponsored option via OpenAI Chat Completions.",
    },
]

ARTIFACT_LIMITS = [
    {"rule_id": "single_deliverable_size", "scope": "deliverable_file", "metric": "max_bytes", "limit_value": 95, "unit": "MiB", "enforcement_tier": "task_scores_0", "failure_effect": "Task scores 0 (GitHub rejects >100 MiB)", "source_doc": "docs/artifacts.md"},
    {"rule_id": "task_folder_size", "scope": "task_folder", "metric": "max_bytes", "limit_value": 256, "unit": "MiB", "enforcement_tier": "task_scores_0", "failure_effect": "Task scores 0", "source_doc": "docs/artifacts.md"},
    {"rule_id": "task_folder_files", "scope": "task_folder", "metric": "max_files", "limit_value": 2000, "unit": "files", "enforcement_tier": "task_scores_0", "failure_effect": "Task scores 0", "source_doc": "docs/artifacts.md"},
    {"rule_id": "artifacts_total_size", "scope": "artifacts_dir", "metric": "max_bytes", "limit_value": 512, "unit": "MiB", "enforcement_tier": "refused", "failure_effect": "Entire commit refused", "source_doc": "docs/artifacts.md"},
    {"rule_id": "artifacts_total_files", "scope": "artifacts_dir", "metric": "max_files", "limit_value": 10000, "unit": "files", "enforcement_tier": "refused", "failure_effect": "Entire commit refused", "source_doc": "docs/artifacts.md"},
    {"rule_id": "repo_total_with_git", "scope": "repository", "metric": "max_bytes_incl_git", "limit_value": 1024, "unit": "MiB", "enforcement_tier": "refused", "failure_effect": "Repo exceeds 1 GiB cap (warn at 512 MiB)", "source_doc": "docs/artifacts.md"},
    {"rule_id": "final_message_size", "scope": "final_message_md", "metric": "max_bytes", "limit_value": 1, "unit": "MiB", "enforcement_tier": "truncated", "failure_effect": "Truncated at 1 MiB", "source_doc": "docs/artifacts.md"},
    {"rule_id": "deleted_txt_size", "scope": "deleted_txt", "metric": "max_bytes", "limit_value": 256, "unit": "KiB", "enforcement_tier": "truncated", "failure_effect": "Only complete lines within limit used", "source_doc": "docs/artifacts.md"},
    {"rule_id": "trajectory_json_size", "scope": "trajectory_json", "metric": "max_bytes", "limit_value": 32, "unit": "MiB", "enforcement_tier": "omitted", "failure_effect": "Omitted by exporter (never graded)", "source_doc": "docs/artifacts.md"},
    {"rule_id": "manifest_json_size", "scope": "manifest_json", "metric": "max_bytes", "limit_value": 4, "unit": "MiB", "enforcement_tier": "warning", "failure_effect": "Ignored with warning", "source_doc": "docs/artifacts.md"},
    {"rule_id": "path_nesting_depth", "scope": "deliverable_path", "metric": "max_folders", "limit_value": 64, "unit": "folders", "enforcement_tier": "task_scores_0", "failure_effect": "Task scores 0", "source_doc": "docs/artifacts.md"},
    {"rule_id": "path_length_bytes", "scope": "deliverable_path", "metric": "max_bytes", "limit_value": 1024, "unit": "bytes", "enforcement_tier": "task_scores_0", "failure_effect": "Task scores 0", "source_doc": "docs/artifacts.md"},
    {"rule_id": "filename_length_bytes", "scope": "deliverable_filename", "metric": "max_bytes", "limit_value": 255, "unit": "bytes", "enforcement_tier": "task_scores_0", "failure_effect": "Task scores 0", "source_doc": "docs/artifacts.md"},
    {"rule_id": "egress_idle_timeout", "scope": "model_stream", "metric": "max_idle_minutes", "limit_value": 30, "unit": "minutes", "enforcement_tier": "dropped_conn", "failure_effect": "Proxy closes stream; Claude CLI drops at 5-6 min without API_FORCE_IDLE_TIMEOUT=0", "source_doc": "docs/models.md"},
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def enrich_catalogue(v1_cat: list[dict[str, str]], dev_yaml: dict) -> list[dict]:
    dev_by_id = {t["id"]: t for t in dev_yaml["tasks"]}
    assert len(v1_cat) == 29 and set(r["task_id"] for r in v1_cat) == set(dev_by_id)
    out = []
    for r in v1_cat:
        t = dev_by_id[r["task_id"]]
        delivs = list(t["deliverables"])
        nr = {k: r[k] for k in CAT_FIELDS[:10]}
        nr["official_title"] = str(t["title"])
        nr["deliverable_count"] = len(delivs)
        nr["primary_deliverable_path"] = str(delivs[0])
        nr["uses_double_filesystem_prefix"] = int(any("/filesystem/filesystem/" in d for d in delivs))
        nr["exports_apps_data_mcp"] = int(any(".apps_data" in d for d in delivs))
        nr["task_sha256_prefix"] = str(t["sha256"])[:12]
        out.append(nr)
    return out


def fix_gga_latency_csv(v1_rows: list[dict[str, str]]) -> tuple[list[dict], list[str], int]:
    fields = list(v1_rows[0].keys())
    fixed = 0
    out = []
    for r in v1_rows:
        nr = dict(r)
        if nr["control_mode"] == "grid_tick_reference" and float(nr["effective_decision_hz"]) == 20.0:
            grid_ms = float(nr["decision_grid_ms"])
            nr["effective_decision_hz"] = round(1000.0 / grid_ms, 4)
            nr["notes"] = (
                f"{nr['notes'].split(';')[0]} (20fps canvas, 5.0Hz Agent.step grid); "
                "game does not wait for model"
            )
            fixed += 1
        out.append(nr)
    return out, fields, fixed


def render_hero_chart(cat_rows: list[dict], lat_rows: list[dict], fig_out: Path) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#0f172a",
            "text.color": "#0f172a",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: PLE 29 dev tasks discipline x grader + deliverable trap box
    disciplines = ["civil", "electrical", "mechanical", "structural"]
    graders = [("rubric", "#8b5cf6"), ("checks", "#0ea5e9"), ("checks-judge", "#ec4899")]
    x = np.arange(len(disciplines))
    bottom = np.zeros(len(disciplines))
    for gname, color in graders:
        vals = np.array(
            [sum(1 for r in cat_rows if r["discipline"] == d and r["grading_type"] == gname) for d in disciplines],
            dtype=float,
        )
        ax1.bar(x, vals, bottom=bottom, width=0.58, color=color, edgecolor="white", linewidth=0.8, label=gname, zorder=3)
        for i, v in enumerate(vals):
            if v >= 1:
                ax1.text(x[i], bottom[i] + v / 2.0, str(int(v)), ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        bottom += vals

    for i, tot in enumerate(bottom):
        ax1.text(x[i], tot + 0.25, f"n={int(tot)}", ha="center", va="bottom", fontweight="bold", fontsize=8.8, color="#0f172a")

    ax1.set_xticks(x)
    ax1.set_xticklabels([d.title() for d in disciplines], fontsize=9.8)
    ax1.set_ylim(0, 12.6)
    ax1.set_ylabel("Public Dev Tasks (total = 29 of 85)")
    ax1.set_title("A. PLE 29 Dev Tasks: Grader Mix & Deliverable Traps", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", fontsize=8.4, title="grading_type", title_fontsize=8.2, framealpha=0.92)

    n_fm = sum(int(r["requires_final_message"]) for r in cat_rows)
    n_apps = sum(int(r["exports_apps_data_mcp"]) for r in cat_rows)
    n_dbl = sum(int(r["uses_double_filesystem_prefix"]) for r in cat_rows)
    n_gate = sum(int(r["paper_score_gate_applicable"]) for r in cat_rows)
    trap_txt = (
        "Official dev_set.yaml Harness Traps (commit 8320f040):\n"
        f"• {n_apps}/29 rubric tasks export /app/tools/.apps_data/ (MCP state)\n"
        f"• {n_dbl}/29 tasks accept /filesystem/filesystem/... double prefix\n"
        f"• {n_gate}/29 checks/judge tasks: G=0 caps s ≤ 0.40; final_msg-only = 0\n"
        f"• {n_fm}/29 rubric tasks require non-empty final_message.md"
    )
    ax1.text(
        0.5,
        0.96,
        trap_txt,
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=7.35,
        color="#1e293b",
        linespacing=1.32,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#fef3c7", "edgecolor": "#d97706", "lw": 0.9},
        zorder=5,
    )

    # Panel B: GGA real-time latency bottleneck (fixed 5.0 Hz grid)
    live = sorted([r for r in lat_rows if r["control_mode"] == "live_actor"], key=lambda r: float(r["additional_delay_s"]))
    delays = np.array([float(r["additional_delay_s"]) for r in live])
    mult = np.array([float(r["delay_sensitivity_progress_mult"]) for r in live])
    hz = np.array([float(r["effective_decision_hz"]) for r in live])

    ax2.plot(delays, mult, color="#2563eb", marker="o", linewidth=2.2, markersize=5.5, label="Progress mult (off_line anchor)", zorder=4)
    ax2.set_xlabel("Additional Actor Inference Delay (s)")
    ax2.set_ylabel("Capped Progress Multiplier", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    ax2.set_ylim(0, 1.02)
    ax2.set_xlim(-0.04, 1.32)

    ax2r = ax2.twinx()
    ax2r.plot(delays, hz, color="#ea580c", marker="s", linestyle="--", linewidth=2.0, markersize=5.0, label="Effective decision Hz", zorder=3)
    ax2r.axhline(5.0, color="#64748b", linestyle=":", linewidth=1.2, label="Nominal 200 ms grid (5.0 Hz, fixed v2)")
    ax2r.set_ylabel("Effective Decision Rate (Hz)", color="#ea580c")
    ax2r.tick_params(axis="y", labelcolor="#ea580c")
    ax2r.set_ylim(0, 6.2)

    ax2.annotate(
        "0.0s: 0.825×\n(4.0 Hz actor slot)",
        xy=(0.0, mult[0]),
        xytext=(0.14, 0.89),
        fontsize=7.6,
        color="#1e3a8a",
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#dbeafe", "edgecolor": "#2563eb", "lw": 0.7},
    )
    ax2.annotate(
        "1.25s: 0.118×\n(-85.7% decay, 0.8 Hz)",
        xy=(1.25, mult[-1]),
        xytext=(0.74, 0.08),
        fontsize=7.6,
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fee2e2", "edgecolor": "#dc2626", "lw": 0.7},
    )

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, framealpha=0.92)
    ax2.set_title("B. GGA Real-Time Latency Bottleneck (20 fps / 5.0 Hz Grid)", fontsize=11.5, fontweight="bold", pad=10)

    fig.suptitle(
        "PLE & GGA Agent Harness Atlas v2 — Official Metadata Traps & Latency Budget",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PLE & GGA v2 audit CSVs and dual-panel PNG.")
    parser.add_argument("--dev-yaml", type=Path, default=None)
    parser.add_argument("--v1-cat-csv", type=Path, default=None)
    parser.add_argument("--v1-lat-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lat-out", type=Path, default=None)
    parser.add_argument("--fig-out", type=Path, required=True)
    parser.add_argument("--from-csvs", action="store_true")
    args = parser.parse_args()

    cat_csv = args.out_dir / "ple_29_dev_task_catalogue.csv"
    mod_csv = args.out_dir / "ple_8_sponsored_models_matrix.csv"
    lim_csv = args.out_dir / "ple_artifact_gate_limits.csv"

    if args.from_csvs:
        cat_rows = read_csv(cat_csv)
        lat_rows = read_csv(args.lat_out or (args.out_dir / "gga_latency_action_budget.csv"))
    else:
        if not (args.dev_yaml and args.v1_cat_csv and args.v1_lat_csv):
            parser.error("--dev-yaml, --v1-cat-csv, and --v1-lat-csv are required unless --from-csvs")
        dev_yaml = yaml.safe_load(args.dev_yaml.read_text(encoding="utf-8"))
        v1_cat = read_csv(args.v1_cat_csv)
        cat_rows = enrich_catalogue(v1_cat, dev_yaml)
        write_csv(cat_csv, CAT_FIELDS, cat_rows)
        write_csv(mod_csv, MODEL_FIELDS, SPONSORED_MODELS)
        write_csv(lim_csv, LIMIT_FIELDS, ARTIFACT_LIMITS)
        lat_rows, lat_fields, fixed = fix_gga_latency_csv(read_csv(args.v1_lat_csv))
        lat_out = args.lat_out or (args.out_dir / "gga_latency_action_budget.csv")
        write_csv(lat_out, lat_fields, lat_rows)
        print(f"Wrote {cat_csv} ({len(cat_rows)} rows, {len(CAT_FIELDS)} cols)")
        print(f"Wrote {mod_csv} ({len(SPONSORED_MODELS)} rows, {len(MODEL_FIELDS)} cols)")
        print(f"Wrote {lim_csv} ({len(ARTIFACT_LIMITS)} rows, {len(LIMIT_FIELDS)} cols)")
        print(f"Wrote {lat_out} ({len(lat_rows)} rows | fixed {fixed} grid_tick_reference rows 20->5.0 Hz)")

    render_hero_chart(cat_rows, lat_rows, args.fig_out)
    print(f"Wrote {args.fig_out} ({args.fig_out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
