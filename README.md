# fe-test

An experiment to determine which feature extractor best separates drone object embeddings, for use in centroid-distance outlier detection.

---

## Overview

cv-annotator uses OSNet for outlier detection, but OSNet is a person re-ID model. It produces poor class separation for general drone-object classes (cars, pedestrians, trucks, etc.). This repo benchmarks several feature extractors on VisDrone chips to find a better replacement.

---

**Pipeline:**

1. Extract ground truth target chips from VisDrone-train annotations
2. Run chips through each frozen extractor and cache embeddings
3. Evaluate cluster separation (silhouette, Davies-Bouldin, kNN-accuracy) + visualise (UMAP)
4. Finetune the best extractor with triplet loss on drone chips
5. Test finetuned extractor on YOLOv7-tiny inferred target chips

---

## Extractors Tested

| Model                  | Params | Source      |
| ---------------------- | ------ | ----------- |
| OSNet x0_25 (baseline) | 0.2M   | torchreid   |
| OSNet x1_0             | 2.2M   | torchreid   |
| ResNet18 (ImageNet)    | 11M    | torchvision |
| DINOv3 ConvNeXt-Tiny   | 29M    | HuggingFace |
| DINOv3 ConvNeXt-Small  | 50M    | HuggingFace |
| DINOv3 ConvNeXt-Base   | 89M    | HuggingFace |
| DINOv3 ConvNeXt-Large  | 198M   | HuggingFace |

---

## File Structure

```
fe-test/
│
├── config.yaml # all paths, settings, and extractor toggles
├── requirements.txt
├── README.md
│
├── scripts/
│ ├── extract_gt_chips.py # crop GT chips from VisDrone annotations
│ ├── run_embeddings.py # run extractors on chips, cache to .npz
│ ├── evaluate.py # silhouette, DB, kNN-acc + UMAP plots
│ └── finetune.py # triplet loss finetuning on backbone
│
├── src/
│ └── extractors/
│ ├── base.py
│ ├── registry.py
│ ├── osnet.py
│ ├── dinov3_convnext.py
│ └── resnet18.py
│
├── data/
│ ├── chips/
│ │ ├── gt/ # GT crops from VisDrone annotations
│ │ └── yolo/ # crops from YOLOv7-tiny detections
│ ├── cache/ # cached .npz embeddings per extractor
│
└── results/
├── plots/ # UMAP plots per extractor
└── metrics/ # results_gt.json, leaderboard
```
