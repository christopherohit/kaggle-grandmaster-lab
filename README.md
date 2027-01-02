# Kaggle Grandmaster Lab — Datasets, Benchmarks & Reproducible Pipelines

<p align="left">
  <a href="https://www.kaggle.com/hendrichscullen"><img src="https://img.shields.io/badge/Kaggle-hendrichscullen-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle Profile" /></a>
  <a href="https://christopherohit.github.io/portfolio/"><img src="https://img.shields.io/badge/Portfolio-Nhan_Huynh-0f172a?style=for-the-badge&logo=githubpages&logoColor=white" alt="Portfolio" /></a>
  <a href="https://christopherohit.github.io/ai4e/"><img src="https://img.shields.io/badge/AI4E-Interactive_Lab-10b981?style=for-the-badge" alt="AI4E" /></a>
</p>

Public GitHub mirror synchronized with [**kaggle.com/hendrichscullen**](https://www.kaggle.com/hendrichscullen) — housing **all 6 public open research datasets**, reproducible data-curation scripts, metadata-only leakage audits, diagnostic atlases, and public benchmark notebooks. *(Active competition private models, raw competition texts, and private solver checkpoints are strictly excluded.)*

---

## Published Kaggle Datasets (6 / 6 Mirrored)

| Dataset | Usability | Domain | Highlights | Links |
| :--- | :---: | :--- | :--- | :--- |
| **VehiDE Dataset v2.0** | `10.00 / 10` | Computer Vision · Insurance AI | `13,622` clean RGB JPEGs (`11,350` train / `2,272` val), `35,487` `pycocotools`-verified masks across `7` damage classes, `0` corrupt/RGBA thumbnails, `0` train↔val leakage. *IEEE KSE 2023 & JIT 2024*. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection) · [Details](vehide-v2/README.md) · [CarInspectionDamage](https://github.com/christopherohit/CarInspectionDamage) |
| **Name That LLM — Forensic Stylometry Suite (v2)** | `10.00 / 10` | LLM Forensics · NLP | `132` pure Unicode typography, punctuation & discourse features across `2,699` passages (`18` frontier LLMs), 5-fold `GroupKFold(prompt_id)`, **plus Open Pool v22 metadata audit CSVs** (`478,404` rows, `84` sources, zero raw text) and `kimi-k3` `gen_reasoning` strata (`3.8×` median `w` cliff). | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/name-that-llm-18-model-forensic-stylometry-suite) · [Code](name-that-llm/) |
| **Santa 2026 — 1,000-Puzzle Algebraic Complexity Atlas (v2)** | `10.00 / 10` | Combinatorial Optimization | Exact 64-bit Miller-Rabin + Pollard-Rho prime factorizations, pairwise GCD/difference graphs, 5-fold CV labels across `1,000` scored + `200` practice puzzles, **plus Phase-0 `T1–T5` `H_rand` audit & 30-puzzle 5-engine `7,196 → 7,196` / `48`-reg wall CSVs**. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas) · [Code](santa-2026/) |
| **Google QCC — Verifier Atlas & Salt Ledger (v2)** | `10.00 / 10` | Fault-Tolerant Quantum Compilation | `7,294` analytical & audit rows across 6 CSVs: **plus 3.13M `invsqrt` false-positive verifier-trap & tightness audit**, `FeMoCo76o113e` DFTHC-SOS truncation cliffs (`C=44` `99.76%` trace FAIL, `B'=95` 7-bit quant cliff), and fixed DQI `k=0` floor (`R(0)=1.191260465`). Zero circuit leakage. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/google-qcc-verifier-atlas-salt-ledger) · [Code](google-qcc/) |
| **PLE & GGA — Agent Harness Benchmark Atlas (v2)** | `10.00 / 10` | Agent Systems · Multimodal Engineering | `974` rows across 5 CSVs: 29/29 `dev_set.yaml` deliverable traps (`12` `/app/tools/.apps_data/`, `4` double-`/filesystem/filesystem/`), **8-model `HTTP 400` API matrix**, **14 official artifact limits**, `0.4p + 0.6·G·O'` cliff (`882` rows), and **fixed `5.0 Hz`** (`200 ms`) GGA latency grid. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/ple-gga-agent-harness-benchmark-atlas) · [Code](ple-gga/) |
| **Novartis Day-99 Shift & Quarantine Atlas (v1)** | `10.00 / 10` | Clinical Survival · Tabular Shift | **Metadata-only, zero patient IDs/rows** across 5 CSVs: all `293` cols (`60` train-zero, `4` `STUDYTYPE=1`-active), `8` longitudinal tables (`0` Day>99 violations, `ECG.QRSINTERV`/`PRINTERV` `100%` null on `STUDYTYPE=1`), visit-masking ablation & 2-dec LB tie bootstrap (`Public SD=0.0248`). | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/novartis-day99-shift-quarantine-atlas) · [Code](novartis-breastcancer/) |

---

## Published Public Notebooks (6 / 6 Mirrored)

| Notebook | Hardware | Verified Result | Links |
| :--- | :--- | :--- | :--- |
| **VehiDE v2 — Complete EDA, COCO Masks & YOLO11s-Seg Baseline** | Kaggle GPU T4 | `yolo11s-seg` (15 epochs, full `2,272` val): **Box mAP@50 = `0.4248`** (`mAP@50-95 = 0.2641`), **Mask mAP@50 = `0.3857`** (`mAP@50-95 = 0.2039`); `shattered_glass` = `0.7729 / 0.7117`. | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/vehide-v2-complete-eda-coco-masks-yolo11-seg-b) |
| **Name That LLM \| Open Pool Audit & Drop-In OOF Kit (v2)** | Kaggle CPU (`440.7s`) | Open Pool v22 risk audit + 5-fold `GroupKFold(prompt_id)` CPU Orthogonal Blend (`125` inline forensic features + TF-IDF) + drop-in `USER_OOF_PATH` **5-way textbook decoder benchmark**: Raw/Temp/Bayes BAcc **`0.3671`**, LogLoss `1.9460 → 1.8096` (`T = 0.585`), Saerens (2002) EM **`0.3507`** *(prior collapse `[0.0026, 0.0884]`)*, Hungarian Panel Assignment **`0.4745`** (`+0.1074`). | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/name-that-llm-open-pool-audit-drop-in-oof-kit) |
| **Santa 2026 \| 5 C++20 Solvers (0 Gain) & Verifier (v3)** | Kaggle CPU (`32.7s`) | Phase-0 `T1–T5` `H_rand` audit + 30-puzzle 5-engine negative result (`7,196 → 7,196`, `27/30` at `48`-reg ceiling) + compiled `g++ -O3 -std=c++20` baseline (**`320,224` ops**, `4.65×` shorter) + drop-in `USER_SUBMISSION_PATH` strict spec verifier (`0.99s`, `1000/1000` valid, `Peak live: mean=33.61, max=42`, `Shared hubs: mean=32.11`) + **read-only cross-check vs public `best.csv` (`123,798` ops, JSON-only)** (`independent` = `34.8%` ops, `r_naf=+0.996`, `headroom=0b` mean `156.06`). | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/santa-2026-5-c-20-solvers-0-gain-verifier) |
| **QCC Verifier Trap: 3.13M Audit & Cost Checker (v4)** | Kaggle CPU (Offline) | 3.13M `invsqrt` false-positive trap & 7 tightness audits + DFTHC `C=44` / `B'=95` cliffs (`6/6` parity) + **top-2 `worst_gate_utilization()`** (`#1` `E_gap=98.7%` / `#2` `error_2=93.2%` on `C=45`; `#1` `error_2=103.9%` / `#2` `error_1=99.9%` on `C=44`) + DQI exact `R(0)=1.191260465` + `910` vectors. | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/qcc-verifier-trap-3-13m-audit-cost-checker) |
| **PLE & GGA Harness Traps: Gate & Budget Checker (v2)** | Kaggle CPU (Offline) | 29-task `dev_set.yaml` traps + 8-model `HTTP 400` matrix + drop-in `paper_score` (`1.110e-16` parity), `audit_ple_artifact_manifest` (`3` traps caught), `check_gga_latency_budget` (fixed `5.0 Hz` grid, `0.825 → 0.118`, `-85.7%` @ `1.25 s`), & exported 29-task preflight checklist. | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/ple-gga-harness-traps-gate-budget-checker) |
| **Novartis Day99 CIndex Shift Visit Stress Kit (v2)** | Kaggle CPU (`62.5s` script / `98.3s` total, Offline) | Zero-dep `harrell_c_index` (`PARITY_OK 0.96875`) + `60`-col quarantine & `ECG` `STUDYTYPE=1` traps + **v2 leak-free fold-fit 5-model benchmark** (`LGBM_base=0.60200`, `LGBM_long=0.59925`, `RankBlend=0.59813`, `ET_RankGauss=0.58735`, `Ridge_RankGauss=0.57397`) + **paired patient-level bootstrap** (`RankBlend − LGBM_base`: Public `P>0=40.0%`, `SD=0.0118`; Private `33.8%`, `SD=0.0089`) + **15-fold (`3×5`) shuffled placebo check** (Real `+0.00568` vs Placebo `-0.00013`, Real wins **`11/15`** folds) + drop-in `USER_OOF_PATH` audit. | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/novartis-day99-cindex-shift-visit-stress-kit) |

---

## Real Execution Visualizations

### 1. Name That LLM — Open Pool v22 Risk Audit, Typography Fingerprints & Confusion
![Open Pool v22 Metadata Quality and Leakage Audit](assets/ntl_open_pool_v22_audit.png)
![18-Model Forensic Typography Fingerprints](assets/ntl_forensic_fingerprints.png)
![18x18 GroupKFold Confusion Matrix and Per-Model Recall](assets/ntl_confusion_and_recall.png)

### 2. Santa 2026 — Atlas v2 vs. Public `123,798`-op `best.csv`, Phase-0 `H_rand` & 48-Register Wall
![Santa 2026 Atlas v2 vs Public best.csv (123,798 ops)](assets/santa_2026_atlas_vs_best123k.png)
![Santa 2026 Phase-0 H_rand Audit and 48-Register Wall](assets/santa_2026_phase0_and_regwall.png)
![Santa 2026 Algebraic Anatomy](assets/santa_2026_algebraic_anatomy.png)

### 3. Google QCC — 3.13M InvSqrt Traps, Worst-Gate Margin & Verifier Surfaces
![Google QCC InvSqrt 3.13M Audit and DFTHC Truncation Cliffs](assets/qcc_invsqrt_and_dfthc_audit.png)
![Google QCC DFTHC Worst-Case Normalized Gate Utilization](assets/qcc_worst_gate_utilization.png)
![Google QCC DQI Clopper-Pearson Sensitivity](assets/diag_dqi_clopper_pearson_sensitivity.png)
![Google QCC DFTHC-SOS Lambda Surface](assets/diag_dfthc_lambda_eff_surface.png)

### 4. PLE & GGA — Official Harness Traps, 5.0 Hz Latency Budget & Hard-Gate Cliff
![PLE and GGA Harness Traps and 5.0 Hz Latency Budget](assets/ple_gga_traps_and_limits.png)
![PLE Paper Score G=0 Cliff](assets/diag_ple_paper_score_G0_cliff.png)
![GGA Latency Delay Sensitivity](assets/diag_gga_delay_sensitivity.png)

### 5. Novartis Breast Cancer — 60-Col Shift Quarantine, Visit-Masking, v2 Paired Bootstrap & 15-Fold Placebo Check
![Novartis 60-Col Shift Quarantine and Day-99 Longitudinal Coverage](assets/novartis_shift_and_cadence_audit.png)
![Novartis Visit-Masking Ablation and 2-Decimal LB Tie Variance](assets/novartis_visit_masking_and_lb_ties.png)
![Novartis v2 Multi-Model Benchmark, Paired Bootstrap and 15-Fold Placebo Check](assets/novartis_v2_benchmark_placebo_paired.png)

---

## Reproducing & Auditing Locally

```bash
# 0. Pre-push sanitization & leakage gate (blocks private paths, tokens, >5 MB files)
make audit

# 1. Name That LLM — stylometry features, Open Pool v22 metadata audit, Notebook v2
python3 name-that-llm/build_stylometry_suite.py --data-dir <ntl_data_dir> --out-dir <out_dir>
python3 name-that-llm/build_open_pool_audit.py --pool-parquet <open_pool.parquet> --out-dir name-that-llm --fig-out assets/ntl_open_pool_v22_audit.png
make build-ntl-nb

# 2. Santa 2026 — 1,000-puzzle Pollard-Rho atlas, Phase-0/48-reg audit, Notebook v3 & C++20 baseline
python3 santa-2026/build_atlas.py --data-dir <santa_data_dir> --out-dir <out_dir>
python3 santa-2026/build_phase0_benchmark_audit.py --phase0-json <phase0.json> --bench-json <improved_30.json> --out-dir santa-2026 --fig-out assets/santa_2026_phase0_and_regwall.png
make build-santa-nb
g++ -O3 -std=c++20 santa-2026/santa_baseline.cpp -o santa_baseline

# 3. Google QCC — verifier-cost surfaces, v2 3.13M/DFTHC audit & forkable checker notebook
python3 google-qcc/build_qcc_atlas.py
make build-qcc-audit
make build-qcc-nb

# 4. PLE & GGA — harness metadata catalogue, v2 traps/models/limits & forkable checker notebook
python3 ple-gga/build_ple_gga_atlas.py
make build-ple-audit
make build-ple-nb

# 5. Novartis Breast Cancer — metadata-only shift atlas & v2 C-index/paired-bootstrap/placebo kit
python3 novartis-breastcancer/build_novartis_v1_atlas.py --data-dir <novartis_data_dir> --out-dir <out_dir>
python3 novartis-breastcancer/build_novartis_notebook.py --out build/novartis_nb_v2/novartis_day99_cindex_shift_visit_kit.ipynb

# 6. VehiDE v2 — see vehide-v2/README.md and companion repo:
#    https://github.com/christopherohit/CarInspectionDamage
```

## Author

**Nhan Huynh** (`@christopherohit` on GitHub · `@hendrichscullen` on Kaggle)  
Senior AI Engineer (POC Lead) at FPT Software · M.S. in Mathematics & Data Science, UIT VNU-HCM  
[Portfolio](https://christopherohit.github.io/portfolio/) · [Kaggle](https://www.kaggle.com/hendrichscullen) · [LinkedIn](https://www.linkedin.com/in/nhanht/)
