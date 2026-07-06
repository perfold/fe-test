"""
extracts all chips from visdrone dataset with no filtering (no min-size, no truncation/occlusion cap) and no per-class cap.
"""

import argparse
import csv
from pathlib import Path

from PIL import Image

NON_OBJECT_CLASSES = {0: "ignored-regions", 11: "others"}
EXCLUDED_BY_DEFAULT = {0, 11}

def default_config_path():
    here = Path(__file__).resolve().parent
    for cand in (here / "config.yaml", Path("config.yaml")):
        if cand.exists():
            return cand
    return here / "config.yaml"

def load_config(path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_split_paths(cfg, split, images_override, anno_override):
    root_key = {"train": "train_root", "val": "val_root", "test": "test_root"}[split]
    root = Path(cfg["visdrone"][root_key])
    images_dir = Path(images_override) if images_override else root / "images"
    anno_dir = Path(anno_override) if anno_override else root / "annotations"
    return images_dir, anno_dir


def load_object_classes(cfg):
    return {int(k): v for k, v in cfg["classes"].items()}


def resolve_out_dir(cfg, split, out_override):
    if out_override:
        return Path(out_override)
    data = cfg.get("data", {}) or {}
    key = {"train": "gt_chips_dir", "val": "val_chips_dir", "test": "test_chips_dir"}[split]
    ref = data.get(key)
    if ref:
        sibling = Path(ref)                  
        return sibling.parent / f"{sibling.name}_unfiltered" 
    return Path("data/chips") / f"{split}_unfiltered"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="train", choices=["train", "val", "test"],
                   help="which config root to extract from (default: train)")
    p.add_argument("--images-dir", default=None,
                   help="override source-images dir (default: <split_root>/images from config)")
    p.add_argument("--anno-dir", default=None,
                   help="override annotations dir (default: <split_root>/annotations from config)")
    p.add_argument("--out-dir", default=None,
                   help="where chips + metadata.csv go (default: alongside the configured "
                        "chip dirs, at <chips_parent>/<split>_unfiltered)")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--img-ext", default=".jpg", help="source image extension")
    p.add_argument("--include-ignored", action="store_true", help="keep category 0 (ignored regions)")
    p.add_argument("--include-others", action="store_true", help="keep category 11 (others)")
    p.add_argument(
        "--pad", type=float, default=0.0,
        help="fractional padding added to each box before crop (0.0 = tight crop). "
             "set this to match whatever extract_yolo_chips.py uses, or size stats "
             "won't be comparable to your training chips.",
    )
    p.add_argument("--skip-crop", action="store_true", help="write metadata.csv only, no chip images")
    return p.parse_args()


def load_visdrone_anno(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            x, y, w, h, score, cat, trunc, occ = map(int, parts[:8])
            rows.append(dict(x=x, y=y, w=w, h=h, score=score, cat=cat, trunc=trunc, occ=occ))
    return rows


def main():
    args = parse_args()

    cfg_path = Path(args.config) if args.config else default_config_path()
    if not cfg_path.exists():
        raise SystemExit(f"config not found at {cfg_path} -- pass --config or --images-dir/--anno-dir")
    cfg = load_config(cfg_path)

    images_dir, anno_dir = resolve_split_paths(cfg, args.split, args.images_dir, args.anno_dir)
    out_dir = resolve_out_dir(cfg, args.split, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    object_classes = load_object_classes(cfg)
    class_map = {**NON_OBJECT_CLASSES, **object_classes}

    print(f"config: {cfg_path}")
    print(f"split: {args.split}  images: {images_dir}  anno: {anno_dir}")
    print(f"out: {out_dir}")
    if not images_dir.exists():
        print(f"WARNING: images dir does not exist -- check visdrone.{args.split}_root in config "
              f"(placeholder /path/to/... is still in the uploaded config)")
    if not anno_dir.exists():
        print(f"  WARNING: annotations dir does not exist -- check the same root")

    meta_path = out_dir / "metadata.csv"
    n_written = 0
    n_skipped_class = 0
    n_skipped_bad_box = 0
    n_missing_image = 0

    with open(meta_path, "w", newline="") as meta_f:
        writer = csv.writer(meta_f)
        writer.writerow([
            "chip_path", "src_image", "split", "category_id", "category_name",
            "x", "y", "w", "h", "area", "min_dim", "truncation", "occlusion",
        ])

        anno_files = sorted(anno_dir.glob("*.txt"))
        for anno_path in anno_files:
            stem = anno_path.stem
            img_path = images_dir / f"{stem}{args.img_ext}"
            if not img_path.exists():
                n_missing_image += 1
                continue  

            rows = load_visdrone_anno(anno_path)
            if not rows:
                continue

            img = None
            img_w = img_h = None
            if not args.skip_crop:
                img = Image.open(img_path)
                img_w, img_h = img.size

            for i, r in enumerate(rows):
                cat = r["cat"]
                if cat not in class_map:
                    n_skipped_class += 1 
                    continue
                if cat == 0 and not args.include_ignored:
                    n_skipped_class += 1
                    continue
                if cat == 11 and not args.include_others:
                    n_skipped_class += 1
                    continue

                x, y, w, h = r["x"], r["y"], r["w"], r["h"]
                if w <= 0 or h <= 0:
                    n_skipped_bad_box += 1 
                    continue

                cat_name = class_map.get(cat, f"unknown-{cat}")
                chip_path = ""

                if not args.skip_crop:
                    pad_w = w * args.pad
                    pad_h = h * args.pad
                    x0 = max(0, int(x - pad_w))
                    y0 = max(0, int(y - pad_h))
                    x1 = min(img_w, int(x + w + pad_w))
                    y1 = min(img_h, int(y + h + pad_h))
                    if x1 <= x0 or y1 <= y0:
                        n_skipped_bad_box += 1
                        continue

                    chip = img.crop((x0, y0, x1, y1))
                    chip_name = f"{stem}_{i:04d}_{cat_name}.jpg"
                    chip_dir = out_dir / cat_name
                    chip_dir.mkdir(exist_ok=True)
                    chip_path = str(chip_dir / chip_name)
                    chip.save(chip_path, quality=95)

                writer.writerow([
                    chip_path, img_path.name, args.split, cat, cat_name,
                    x, y, w, h, w * h, min(w, h), r["trunc"], r["occ"],
                ])
                n_written += 1

    print(f"wrote {n_written} rows to {meta_path}")
    print(f"skipped {n_skipped_class} for excluded class, {n_skipped_bad_box} for degenerate boxes, "
          f"{n_missing_image} for missing source image")
    if args.skip_crop:
        print("--skip-crop was set: no chip images written, metadata only")


if __name__ == "__main__":
    main()
