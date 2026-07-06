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

# load chip dataset, return the paths and labels of the chips
def load_chip_dataset(chips_dir: Path) -> tuple[list[Path], list[str]]:
    paths, labels = [], []
    chips_dir = Path(chips_dir)

    if not chips_dir.exists():
        raise FileNotFoundError(f"Chips directory not found: {chips_dir}")

    class_dirs = sorted([d for d in chips_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {chips_dir}")

    for class_dir in class_dirs:
        class_name = class_dir.name
        chip_files = sorted(class_dir.glob("*.jpg")) + sorted(class_dir.glob("*.png"))
        for chip_path in chip_files:
            paths.append(chip_path)
            labels.append(class_name)

    print(f"Loaded {len(paths)} chips across {len(class_dirs)} classes from {chips_dir}")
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

    paths, labels = load_chip_dataset(chips_dir)

    extractors_cfg = cfg.get("extractors", [])
    enabled = [e["name"] for e in extractors_cfg if e.get("enabled", True)]
    print(f"Extractors to run: {enabled}")

    for ext_name in enabled:
        cache_path = cache_dir / f"{ext_name}_{args.split}.npz"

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
