# PLE & GGA — Agent Harness Benchmark Atlas

Companion mirror for Kaggle Dataset [**hendrichscullen/ple-gga-agent-harness-benchmark-atlas**](https://www.kaggle.com/datasets/hendrichscullen/ple-gga-agent-harness-benchmark-atlas) (`Usability 10.00 / 10`) and Public Notebook [**ple-gga-agent-harness-eda-benchmark**](https://www.kaggle.com/code/hendrichscullen/ple-gga-agent-harness-eda-benchmark).

## Scope & Leakage Posture
- Contains strictly **public task metadata** (`google-research/ple` commit `8320f0402fdca9f42476607f72bcfd5271cd50c9`) and **analytical latency/scoring surfaces** (`public_metadata_and_synthetic_grids_only`).
- Zero private agent weights, zero private task solutions, and zero hidden-game policies are included.

## Benchmark Tables (`952` Rows)
- `ple_29_dev_task_catalogue.csv` (`29` rows) — structured taxonomy of all 29 public Physical-Engineering Last Exam tasks (disciplines, grading tracks, check gates, deliverable formats).
- `ple_paper_score_surface.csv` (`882` rows) — analytical evaluation of `paper_score = 0.4·p + 0.6·G·O'`, quantifying the `G = 0` hard-gate ceiling (`0.40` maximum).
- `gga_latency_action_budget.csv` (`41` rows) — 20 fps / 200 ms real-time decision grid sensitivity across VLM inference latency, macro horizon, and control settle times.
