# fe-test

---

## Overview

cv-annotator currently uses OSNet for outlier detection, but OSNet is a person re-ID model. It produces poor class separation for general drone-object classes (cars, pedestrians, trucks, etc.). This repo benchmarks several feature extractors on VisDrone chips to find a better replacement.

---

**Pipeline:**

1. Extract ground truth target chips from VisDrone-train annotations
2. Run chips through each frozen extractor and cache embeddings
3. Evaluate cluster separation (silhouette, Davies-Bouldin, kNN-accuracy) + visualise (UMAP)
4. Finetune a mlp head for the best extractor, with triplet loss on drone chips
5. Visualise and evaluate the improvement

---

## Results

Benchmarked on 18,822 GT chips from VisDrone-train (10 classes, 2,000 chips per class cap).

### Extractor Leaderboard

| Model                  | Params | Silhouette | DB Index | kNN Acc |
| ---------------------- | ------ | ---------- | -------- | ------- |
| DINOv3 ConvNeXt-Base   | 89M    | 0.0226     | 6.13     | 0.670   |
| DINOv3 ConvNeXt-Large  | 198M   | 0.0184     | 6.02     | 0.666   |
| DINOv3 ConvNeXt-Small  | 50M    | 0.0229     | 5.99     | 0.657   |
| DINOv3 ConvNeXt-Tiny   | 29M    | 0.0122     | 6.49     | 0.623   |
| OSNet x1_0             | 2.2M   | 0.0027     | 7.89     | 0.591   |
| ResNet18 (ImageNet)    | 11M    | -0.0026    | 8.38     | 0.554   |
| OSNet x0_25 (deployed) | 0.2M   | -0.0035    | 8.83     | 0.514   |

DINOv3 ConvNeXt-Base selected for finetuning. best kNN accuracy, strong silhouette, half the size and processing time of Large.

### After Finetuning (frozen Base + MLP head, triplet loss)

| Model                                          | Silhouette ↑ | DB Index ↓ | kNN Acc ↑ |
| ---------------------------------------------- | ------------ | ---------- | --------- |
| DINOv3 ConvNeXt-Base + MLP head (supcon loss)  | **0.804**    | **0.274**  | **0.999** |
| DINOv3 ConvNeXt-Base + MLP head (triplet loss) | 0.166        | 3.50       | 0.884     |
| DINOv3 ConvNeXt-Base (frozen)                  | 0.023        | 6.13       | 0.670     |

### Visual comparison

| OSNet x0_25 (deployed)                     | DINOv3 ConvNeXt-Base                                | DINOv3 ConvNeXt-Base + MLP Head (triplet loss)                   | DINOv3 ConvNeXt-Base + MLP Head (supcon loss)                   |
| ------------------------------------------ | --------------------------------------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------- |
| ![](results/plots/umap_osnet_x0_25_gt.png) | ![](results/plots/umap_dinov3_convnext_base_gt.png) | ![](results/plots/umap_dinov3_convnext_base_head_triplet_gt.png) | ![](results/plots/umap_dinov3_convnext_base_head_supcon_gt.png) |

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
│ └── finetune.py # triplet/supcon loss finetuning on mlp head, with frozen backbone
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
│ │ └── gt/ # GT crops from VisDrone annotations
│ ├── cache/ # cached .npz embeddings per extractor
│
└── results/
  ├── plots/ # UMAP plots per extractor
  └── metrics/ # results_gt.json, leaderboard
  └── finetuned/ # trained MLP head weights (.pt)
```

---
