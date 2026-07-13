"""
runs all enabled extractors over the chips and caches embeddings to disk.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extractors.registry import get_extractor

# build a class to class-group map
def build_group_map(cfg: dict) -> dict | None:
    cg = cfg.get("class_groups", {})
    if not cg.get("enabled", False):
        return None
    class_to_group = {}
    for grp, members in cg.get("groups", {}).items():
        for cls in members:
            if cls in class_to_group: # a class mapped into two groups is a config bug
                raise ValueError(f"class '{cls}' appears in multiple groups")
            class_to_group[cls] = grp
    return class_to_group

# load chip dataset, return the paths and labels of the chips
def load_chip_dataset(chips_dir: Path, group_map: dict | None = None) -> tuple[list[Path], list[str]]:
    paths, labels = [], []
    chips_dir = Path(chips_dir)

    if not chips_dir.exists():
        raise FileNotFoundError(f"Chips directory not found: {chips_dir}")

    class_dirs = sorted([d for d in chips_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {chips_dir}")

    unmapped = set() 
    for class_dir in class_dirs:
        class_name = class_dir.name
        if group_map is not None:
            if class_name not in group_map: 
                unmapped.add(class_name)
                continue
            label = group_map[class_name]
        else:
            label = class_name

        chip_files = sorted(class_dir.glob("*.jpg")) + sorted(class_dir.glob("*.png"))
        for chip_path in chip_files:
            paths.append(chip_path)
            labels.append(label)

    n_classes = len(set(labels))
    if unmapped:
        print(f"WARNING: {sorted(unmapped)} not in any group -- skipped. "
              f"check class_groups covers every extracted folder.")
    print(f"Loaded {len(paths)} chips -> {n_classes} {'groups' if group_map else 'classes'} from {chips_dir}")
    return paths, labels

# run feature extractor on all chips, in batches
def embed_dataset(
    extractor,
    paths: list[Path],
    labels: list[str],
    batch_size: int = 32,
    image_size: int = 224,
) -> dict:
    all_embeddings = []

    for i in tqdm(range(0, len(paths), batch_size), desc=f"Embedding with ({extractor.name})"):
        batch_paths = paths[i : i + batch_size]
        images = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            # pad to square before resize to preserve aspect ratio
            w, h = img.size
            max_side = max(w, h)
            padded = Image.new("RGB", (max_side, max_side), (0, 0, 0))
            padded.paste(img, ((max_side - w) // 2, (max_side - h) // 2))
            padded = padded.resize((image_size, image_size), Image.BILINEAR)
            images.append(padded)

        embeddings = extractor.extract(images)  # (B, D)
        all_embeddings.append(embeddings)

    return {
        "embeddings": np.concatenate(all_embeddings, axis=0).astype(np.float32),
        "labels": np.array(labels),
        "paths": np.array([str(p) for p in paths]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--split", choices=["gt", "gt_unfiltered", "val", "test"], default="gt",
                        help="Which chips to embed")
    parser.add_argument("--device", default=None,
                        help="cuda or cpu (default: cuda if available)") # add --device cuda if you have cuda
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true",
                        help="Recompute even if cache exists")
    args = parser.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    chips_dir = Path(cfg["data"][f"{args.split}_chips_dir"])
    cache_dir = Path(cfg["data"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_size = cfg["chips"].get("image_size", 224)

    group_map = build_group_map(cfg) 
    paths, labels = load_chip_dataset(chips_dir, group_map=group_map)

    extractors_cfg = cfg.get("extractors", [])
    enabled = [e["name"] for e in extractors_cfg if e.get("enabled", True)]
    print(f"Extractors to run: {enabled}")

    suffix = "grouped" if group_map is not None else "ungrouped"
    for ext_name in enabled:
        cache_path = cache_dir / f"{ext_name}_{args.split}_{suffix}.npz"

        if cache_path.exists() and not args.force:
            print(f"\n[{ext_name}] Cache exists at {cache_path}, skipping. "
                  f"(Use --force to recompute)")
            continue

        print(f"\n[{ext_name}] Running...")
        try:
            extractor = get_extractor(ext_name, device=device)
        except ImportError as e:
            print(f"Skipping: {e}")
            continue

        data = embed_dataset(extractor, paths, labels, batch_size=args.batch_size,
                             image_size=image_size)
        np.savez_compressed(cache_path, **data)
        print(f"Saved to {cache_path}  "
              f"(shape: {data['embeddings'].shape})")


if __name__ == "__main__":
    main()
