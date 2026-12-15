# VehiDE Dataset v2.0 — Automatic Vehicle Damage Detection

- **Kaggle Dataset (Usability `10.00 / 10`, CC BY-NC 4.0):** [vehide-dataset-automatic-vehicle-damage-detection](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection)
- **Public GPU Showcase Notebook (`YOLO11s-seg`):** [vehide-v2-complete-eda-coco-masks-yolo11-seg-b](https://www.kaggle.com/code/hendrichscullen/vehide-v2-complete-eda-coco-masks-yolo11-seg-b)
- **Companion Code Repositories:** [CarInspectionDamage](https://github.com/christopherohit/CarInspectionDamage) · [KSE-2023](https://github.com/christopherohit/KSE-2023)

## Version 2.0 Audit & Curation Summary

Audited all `13,945` raw images and `36,081` polygon annotations on Kaggle GPU T4×2 before releasing Version 2.0:

| Metric | Raw v1 | Clean v2.0 |
| :--- | :---: | :---: |
| Clean RGB JPEG Images (`train` / `val`) | `13,945` | **`13,622`** (`11,350` / `2,272`) |
| `pycocotools`-Verified Masks (7 damage classes) | `36,081` (unverified) | **`35,487`** (100% verified) |
| Fake-JPG RGBA `Thumbnail*.jpg` Artifacts | `304` | **`0`** |
| Train ↔ Val Duplicate Leakage | `71` (`65` thumb + `6` full-res) | **`0`** |
| Corrupt / Truncated Images & Degenerate Polygons | Present | **`0`** |
| Annotation Formats | VIA JSON only | **COCO JSON + VIA JSON + `metadata.csv` + `class_mapping.csv`** |

## Reference Baseline (`YOLO11s-seg`, 15 Epochs, Full `2,272` Val)

- **Box mAP@50:** `0.4248` (`mAP@50-95 = 0.2641`)
- **Mask mAP@50:** `0.3857` (`mAP@50-95 = 0.2039`)
- Top class: `shattered_glass` (`Box mAP@50 = 0.7729`, `Mask mAP@50 = 0.7117`)

## Citation

```bibtex
@inproceedings{huynh2023vehide,
  title={VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance},
  author={Huynh, Nhan T. and Tran, Nguyen N. D. and Huynh, Anh T. and Hoang, Van-Dung and Nguyen, Hien D.},
  booktitle={2023 15th International Conference on Knowledge and Systems Engineering (KSE)},
  year={2023},
  doi={10.1109/KSE59128.2023.10299490}
}

@article{huynh2024powering,
  title={Powering AI-driven car damage identification based on the VeHIDE dataset},
  author={Huynh, Nhan T. and Hoang, Dung and Nguyen, Hien D.},
  journal={Journal of Information and Telecommunication},
  year={2024},
  doi={10.1080/24751839.2024.2367387}
}
```
