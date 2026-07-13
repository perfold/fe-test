"""
extracts target chips from VisDrone annotations.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm


def parse_annotation(ann_path: Path) -> list[dict]: # take each annotation file and turn it into a list of bbox dicts
    boxes = []
    with open(ann_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            category = int(parts[5])
            truncation = int(parts[6])
            occlusion = int(parts[7])
            boxes.append({
                "x": x, "y": y, "w": w, "h": h,
                "category": category,
                "truncation": truncation,
                "occlusion": occlusion,
            })
    return boxes


def extract_chips(
    visdrone_root: Path,
    out_dir: Path,
    visdrone_classes: dict,
    min_size: int | None = 32,
    max_per_class: int | str | None = 2000,
    max_occlusion: int | None = 1,
    max_truncation: int | None = 1,
):
    images_dir = visdrone_root / "images"
    annotations_dir = visdrone_root / "annotations"

    if not images_dir.exists() or not annotations_dir.exists():
        raise FileNotFoundError(
            f"Expected 'images/' and 'annotations/' under {visdrone_root}.\n"
            f"Check --visdrone-root is the right path."
        )

    # create output dirs
    for class_name in visdrone_classes.values():
        (out_dir / class_name).mkdir(parents=True, exist_ok=True)

    ann_files = sorted(annotations_dir.glob("*.txt"))
    print(f"Found {len(ann_files)} annotation files in {annotations_dir}")

    skipped_size = 0
    skipped_occlusion = 0

    # collect every chip that survives the size/occlusion filters, grouped by class.
    eligible = defaultdict(list)  # class_name -> list of (ann_path, crop_box) tuples
    for ann_path in tqdm(ann_files, desc="Scanning annotations"):
        boxes = parse_annotation(ann_path)
        for box in boxes:
            cat = box["category"]
            if cat not in visdrone_classes: # skip ignored (0) and others (11)
                continue

            class_name = visdrone_classes[cat]

            if max_occlusion is not None and max_truncation is not None:
                if box["occlusion"] > max_occlusion or box["truncation"] > max_truncation: # skip occluded/truncated
                    skipped_occlusion += 1
                    continue

            if min_size is not None:
                if box["w"] < min_size or box["h"] < min_size: # skip tiny bboxes
                    skipped_size += 1
                    continue

            eligible[class_name].append((ann_path, box))

    # set max class count now that we know lowest count
    if max_per_class == "auto":
        nonempty = [len(v) for v in eligible.values() if v]
        cap = min(nonempty) if nonempty else 0
        print(f"Auto cap: lowest post-filter class count = {cap}")
    else:
        cap = max_per_class  # int or None

    # crop chips and save
    counts = defaultdict(int)
    skipped_cap = 0
    saved = 0
    img_cache = {} 

    for class_name, items in eligible.items():
        for ann_path, box in tqdm(items, desc=f"Extracting {class_name}", leave=False):
            if cap is not None and counts[class_name] >= cap:
                skipped_cap += 1
                continue

            img_path = images_dir / (ann_path.stem + ".jpg")
            if not img_path.exists():
                img_path = images_dir / (ann_path.stem + ".png")
            if not img_path.exists():
                continue

            if img_path not in img_cache:
                img_cache[img_path] = Image.open(img_path).convert("RGB")
            img = img_cache[img_path]
            img_w, img_h = img.size

            x1 = max(0, box["x"])
            y1 = max(0, box["y"])
            x2 = min(img_w, box["x"] + box["w"])
            y2 = min(img_h, box["y"] + box["h"])
            if x2 <= x1 or y2 <= y1:
                continue

            chip = img.crop((x1, y1, x2, y2))
            out_name = f"{ann_path.stem}_x{x1}_y{y1}.jpg"
            chip.save(out_dir / class_name / out_name, quality=95)

            counts[class_name] += 1
            saved += 1

    print(f"\nDone.")
    print(f"Saved: {saved} chips")
    print(f"Skipped (size): {skipped_size}")
    print(f"Skipped (occl): {skipped_occlusion}")
    print(f"Skipped (cap): {skipped_cap}")
    print(f"\nPer-class counts:")
    for cls, count in sorted(counts.items()):
        print(f"{cls:<20} {count}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["gt", "val", "test"], default="gt",
                    help="Which split to extract. gt is filtered, "
                         "val/test are unfiltered")
    parser.add_argument("--visdrone-root", type=Path, default=None,
                    help="Override visdrone.{split}_root from config.yaml")
    parser.add_argument("--out", type=Path, default=None,
                    help="Override data.{split}_chips_dir from config.yaml")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # resolve visdrone root for this split (gt maps to train_root, the others to {split}_root)
    root_key = "train_root" if args.split == "gt" else f"{args.split}_root"
    if args.visdrone_root is not None:
        visdrone_root = args.visdrone_root
    else:
        if root_key not in cfg["visdrone"]:
            raise ValueError(
                f"No 'visdrone.{root_key}' in config.yaml for split '{args.split}'.\n"
                f"Add it, or pass --visdrone-root."
            )
        visdrone_root = Path(cfg["visdrone"][root_key])

    out_dir = args.out or Path(cfg["data"][f"{args.split}_chips_dir"])
    chip_cfg = cfg.get("chips", {})

    visdrone_classes = {int(k): v for k, v in cfg.get("classes", {}).items()}
    if not visdrone_classes:
        raise ValueError("No 'classes' mapping found in config.yaml")

    # all splits get the size/occlusion filters. only gt gets the class-count cap
    min_size       = chip_cfg.get("min_size", 32)
    max_occlusion  = chip_cfg.get("max_occlusion", 1)
    max_truncation = chip_cfg.get("max_truncation", 1)
    max_per_class  = chip_cfg.get("max_per_class", 2000) if args.split == "gt" else None

    extract_chips(
        visdrone_root=visdrone_root,
        out_dir=out_dir,
        visdrone_classes=visdrone_classes,
        min_size=min_size,
        max_per_class=max_per_class,
        max_occlusion=max_occlusion,
        max_truncation=max_truncation,
    )


if __name__ == "__main__":
    main()
