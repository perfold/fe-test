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

DINOv3 ConvNeXt-Base was selected as the backbone (outperformed OSNet
and ResNet on cluster separation; chosen over the other DINOv3 variants for the
best quality/compute tradeoff). A projection head (MLP) was then trained on the
frozen Base embeddings with triplet and supcon losses.

All numbers below are held-out: kNN is fit on the GT/train embeddings and used to
predict val/test, so they reflect generalisation to unseen chips. Best head
selected by val F1.

Val (38,753 chips):
| Model | F1 (macro) ↑ | Silhouette ↑ | DB Index ↓ | kNN Acc ↑ |
| ------------------------- | ------------ | ------------ | ---------- | --------- |
| Base + MLP head (supcon) | **0.374** | -0.010 | **4.98** | **0.485** |
| Base + MLP head (triplet) | 0.358 | **0.001** | 9.77 | 0.483 |
| Base (frozen, no head) | 0.336 | -0.017 | 11.38 | 0.439 |

Test (75,098 chips):

| Model                     | F1 (macro) ↑ | Silhouette ↑ | DB Index ↓ | kNN Acc ↑ |
| ------------------------- | ------------ | ------------ | ---------- | --------- |
| Base + MLP head (supcon)  | **0.311**    | -0.047       | **6.67**   | **0.437** |
| Base + MLP head (triplet) | 0.299        | -0.017       | 10.81      | 0.417     |
| Base (frozen, no head)    | 0.278        | -0.033       | 12.99      | 0.356     |

---

### Visual comparison (val embeddings, UMAP)

| Base (frozen)                                        | + MLP head (triplet)                                              | + MLP head (supcon)                                              |
| ---------------------------------------------------- | ----------------------------------------------------------------- | ---------------------------------------------------------------- |
| ![](results/plots/umap_dinov3_convnext_base_val.png) | ![](results/plots/umap_dinov3_convnext_base_head_triplet_val.png) | ![](results/plots/umap_dinov3_convnext_base_head_supcon_val.png) |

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
