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
5. Re-evaluate, pick winner and deploy in cv-annotator

---

## Extractors to test

| Model                 | Params | Source      |
| --------------------- | ------ | ----------- |
| OSNet (baseline)      | 0.2M   | torchreid   |
| DINOv3 ConvNeXt-Tiny  | 27.8M  | HuggingFace |
| DINOv3 ConvNeXt-Small | 49.5M  | HuggingFace |
| ResNet18 (ImageNet)   | 11M    | torchvision |

---

## File Structure

```
data/
  chips/
    gt/           # ground-truth crops from VisDrone annotations
      pedestrian/
      car/
      van/
      ...
    yolo/         # crops from YOLOv7-tiny detections
      pedestrian/
      car/
      ...
```
