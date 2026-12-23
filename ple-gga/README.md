# PLE & GGA — Agent Harness Benchmark Atlas (v2)

Leak-free public metadata, official harness limits, HTTP `400` API footguns, and real-time latency tables for [Physical Engineering's Last Exam (PLE)](https://www.kaggle.com/competitions/physical-engineerings-last-exam) and [Generalist Gaming Agent (GGA)](https://www.kaggle.com/competitions/generalist-gaming-agent).

Companion Kaggle Dataset: [**hendrichscullen/ple-gga-agent-harness-benchmark-atlas**](https://www.kaggle.com/datasets/hendrichscullen/ple-gga-agent-harness-benchmark-atlas) (`Usability 10.00 / 10`).  
Companion Kaggle Notebook: [**hendrichscullen/ple-gga-harness-traps-gate-budget-checker**](https://www.kaggle.com/code/hendrichscullen/ple-gga-harness-traps-gate-budget-checker) (upgraded in v2 to a forkable CPU-only Gate, Artifact-Preflight & Latency Checker; auto-renamed from v1 `ple-gga-agent-harness-eda-benchmark`).

---

## Version 2 Changelog

1. **Enriched `ple_29_dev_task_catalogue.csv` (`29` rows, `10 → 16` cols)** — Verified 29/29 parity against official `google-research/ple` `eval/dev_set.yaml` (commit `8320f040`, `tasks_revision: b3857a3fea39`), adding `official_title`, `deliverable_count`, `primary_deliverable_path`, `uses_double_filesystem_prefix` (`4` tasks accepting `/filesystem/filesystem/...`), `exports_apps_data_mcp` (**`12` rubric tasks** exporting `/app/tools/.apps_data/`), and `task_sha256_prefix`.
2. **Added `ple_8_sponsored_models_matrix.csv` (`8` rows, `8` cols)** — Verbatim matrix of all 8 Google-sponsored `google-cloud/<id>` models from `docs/models.md`: supported APIs, default reasoning levels (`max`/`high`), prompt caching rules (`ephemeral` breakpoints for Claude), hosted-tool blocks (`HTTP 400`), and `HTTP 400` footguns (e.g., `gemini-4-argon` rejects `thinkingBudget`; `claude-opus-5-5` rejects `temperature`, `top_p`, `top_k`, `tool_choice="required"`).
3. **Added `ple_artifact_gate_limits.csv` (`14` rows, `8` cols)** — Exact submission artifact caps and failure tiers from `docs/artifacts.md` & `docs/models.md` (`95 MiB`/file, `256 MiB / 2,000 files` per task, `512 MiB / 10,000 files` total, `1 GiB` repo incl. `.git`, `64`-folder depth, `1,024 B` path, `255 B` filename, `30 min` egress idle timeout).
4. **Fixed `gga_latency_action_budget.csv` `grid_tick_reference` Hz bug** — Rows 37–41 (`decision_grid_ms = 200`, `effective_period_s = 0.2`) previously reported `effective_decision_hz = 20` (conflating `20 fps` canvas rate with the `200 ms` `Agent.step` callback grid). Fixed to **`5.0 Hz`**.

---

## Tables (`974` Rows Across 5 CSVs)

- `ple_29_dev_task_catalogue.csv` (`29` rows, `16` cols) — complete public PLE dev task metadata & deliverable traps.
- `ple_paper_score_surface.csv` (`882` rows, `9` cols) — exact grid for `s = 0.4·p + 0.6·G·O′` showing the `G = 0` hard-gate ceiling (`0.40`).
- `gga_latency_action_budget.csv` (`41` rows, `15` cols) — `20 fps` canvas / **`5.0 Hz` (`200 ms`)** decision grid, delay sensitivity anchored to public `off_line` (`0.825 @ 0s → 0.118 @ 1.25s`), and control-mode duty cycles.
- `ple_8_sponsored_models_matrix.csv` (`8` rows, `8` cols) — official `google-cloud/<id>` API compatibility & `HTTP 400` footguns.
- `ple_artifact_gate_limits.csv` (`14` rows, `8` cols) — official `artifacts/` size, count, path, and timeout enforcement gates.
- Matplotlib diagnostics (`ple_gga_cover.png`, `figures/diag_*.png`) + provenance (`atlas_summary.json`).

## Quick Load

```python
from pathlib import Path
import pandas as pd

ATLAS = Path("/kaggle/input/ple-gga-agent-harness-benchmark-atlas")
catalogue = pd.read_csv(ATLAS / "ple_29_dev_task_catalogue.csv")
models = pd.read_csv(ATLAS / "ple_8_sponsored_models_matrix.csv")
limits = pd.read_csv(ATLAS / "ple_artifact_gate_limits.csv")
latency = pd.read_csv(ATLAS / "gga_latency_action_budget.csv")
```

## Leakage & Fair-Play Posture

| Included | Strictly Excluded |
| --- | --- |
| Public `google-research/ple` Apache-2.0 metadata & docs (`8320f040`) | Private harness code or task workspaces |
| Synthetic `paper_score` & `200 ms` latency sensitivity grids | Private dev-set scores or committed `artifacts/` |
| Public `off_line` ablation endpoints & SHA-256 provenance | Hidden GGA game IDs, traces, or agent weights |

**Author:** Nhan Huynh (`hendrichscullen`). Educational; not an official Google/Kaggle endorsement.
