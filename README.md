# Kaggle Grandmaster Lab — Datasets, Benchmarks & Reproducible Pipelines

<p align="left">
  <a href="https://www.kaggle.com/hendrichscullen"><img src="https://img.shields.io/badge/Kaggle-hendrichscullen-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle Profile" /></a>
  <a href="https://christopherohit.github.io/portfolio/"><img src="https://img.shields.io/badge/Portfolio-Nhan_Huynh-0f172a?style=for-the-badge&logo=githubpages&logoColor=white" alt="Portfolio" /></a>
  <a href="https://christopherohit.github.io/ai4e/"><img src="https://img.shields.io/badge/AI4E-Interactive_Lab-10b981?style=for-the-badge" alt="AI4E" /></a>
</p>

Public GitHub mirror synchronized with [**kaggle.com/hendrichscullen**](https://www.kaggle.com/hendrichscullen) — housing open research datasets, reproducible data-curation pipelines, diagnostic atlases, and public benchmark notebooks. *(Active competition private models and private optimization checkpoints are strictly kept out of this repository until competition deadlines.)*

---

## Published Kaggle Datasets

| Dataset | Usability | Domain | Highlights | Links |
| :--- | :---: | :--- | :--- | :--- |
| **VehiDE Dataset v2.0** | `10.00 / 10` | Computer Vision · Insurance AI | `13,622` clean RGB JPEGs (`11,350` train / `2,272` val), `35,487` `pycocotools`-verified masks across `7` damage classes, `0` corrupt/RGBA thumbnails, `0` train↔val leakage. *IEEE KSE 2023 & JIT 2024*. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection) · [Details](vehide-v2/README.md) |
| **Name That LLM — 18-Model Forensic Stylometry Suite** | Public | LLM Forensics · NLP | `132` pure Unicode typography, punctuation & discourse features across `2,699` competition passages (`18` frontier LLMs) + deterministic 5-fold `GroupKFold(prompt_id)`. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/name-that-llm-18-model-forensic-stylometry-suite) · [Code](name-that-llm/) |
| **Santa 2026 — 1,000-Puzzle Algebraic Complexity Atlas** | Public | Combinatorial Optimization | Exact 64-bit Miller-Rabin + Pollard-Rho prime factorizations, pairwise GCD/difference graphs, and 5-fold CV family & lower-bound predictions across `1,000` scored + `200` practice puzzles. | [Kaggle Dataset](https://www.kaggle.com/datasets/hendrichscullen/santa-2026-1000-puzzle-algebraic-complexity-atlas) · [Code](santa-2026/) |

---

## Published Public Notebooks

| Notebook | Hardware | Verified Result | Links |
| :--- | :--- | :--- | :--- |
| **VehiDE v2 — Complete EDA, COCO Masks & YOLO11s-Seg Baseline** | Kaggle GPU T4 | `yolo11s-seg` (15 epochs, full `2,272` val): **Box mAP@50 = `0.4248`** (`mAP@50-95 = 0.2641`), **Mask mAP@50 = `0.3857`** (`mAP@50-95 = 0.2039`); `shattered_glass` = `0.7729 / 0.7117`. | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/vehide-v2-complete-eda-coco-masks-yolo11-seg-b) |
| **Name That LLM — Forensic Stylometry EDA, Prior-Shift Proof & CPU OOF** | Kaggle CPU (`415.4s`) | 5-fold `GroupKFold(prompt_id)` CPU Orthogonal Blend (Char/Word TF-IDF + 132 Forensic Features LGBM): **Balanced Acc = `0.3671`**, calibrated LogLoss `1.9460 → 1.8087` (`T = 0.585`). | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/name-that-llm-stylometry-eda-prior-shift-oof) |
| **Santa 2026 — Algebraic Anatomy & Verified C++20 Baseline Solver** | Kaggle CPU (`24.8s`) | **91.0%** 5-fold CV family accuracy, **`0.07`-step** lower-bound MAE, and compiled `g++ -O3 -std=c++20` referee-verified **`320,224` ops** (`4.65×` shorter than `1,490,379` sample submission). | [Kaggle Notebook](https://www.kaggle.com/code/hendrichscullen/santa-2026-algebraic-anatomy-c-20-solver) |

---

## Real Execution Visualizations

### 1. Name That LLM — 18-Model Typography Fingerprints & GroupKFold Confusion
![18-Model Forensic Typography Fingerprints](assets/ntl_forensic_fingerprints.png)
![18x18 GroupKFold Confusion Matrix and Per-Model Recall](assets/ntl_confusion_and_recall.png)

### 2. Santa 2026 — Algebraic Anatomy & Headroom Across 1,000 Scored Puzzles
![Santa 2026 Algebraic Anatomy](assets/santa_2026_algebraic_anatomy.png)

---

## Reproducing Locally

```bash
# 1. Name That LLM — build 132-feature forensic stylometry suite & prompt-disjoint folds
python3 name-that-llm/build_stylometry_suite.py

# 2. Santa 2026 — build 1,000-puzzle Pollard-Rho algebraic atlas & compile C++20 baseline
python3 santa-2026/build_atlas.py
g++ -O3 -std=c++20 santa-2026/santa_baseline.cpp -o santa_baseline
```

## Author

**Nhan Huynh** (`@christopherohit` on GitHub · `@hendrichscullen` on Kaggle)  
Senior AI Engineer (POC Lead) at FPT Software · M.S. in Mathematics & Data Science, UIT VNU-HCM  
[Portfolio](https://christopherohit.github.io/portfolio/) · [Kaggle](https://www.kaggle.com/hendrichscullen) · [LinkedIn](https://www.linkedin.com/in/nhanht/)
