"""
shows distribution of chips by box size
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None,
                   help="path to config.yaml (default: next to this script or CWD)")
    p.add_argument("--metadata", default=None,
                   help="metadata.csv from extract_gt_chips_unfiltered.py "
                        "(default: data/chips/gt_unfiltered/metadata.csv)")
    p.add_argument("--out-dir", default=None,
                   help="where plots + tables go (default: <results.plots_dir>/size_threshold "
                        "from config, else ./size_threshold_analysis)")
    p.add_argument(
        "--bins", type=int, nargs="+", default=[16, 24, 32, 48, 64, 96, 128],
        help="bin edges on min(w,h) in px, e.g. 16 24 32 48 64 96 128 "
             "-> bins [0,16) [16,24) ... [128, inf)",
    )
    p.add_argument("--knn-k", type=int, default=None,
                   help="k for kNN (default: eval.knn_k from config, else 5)")
    p.add_argument(
        "--min-per-bin", type=int, default=50,
        help="skip a bin's kNN eval if fewer than this many chips fall in it -- "
             "too few points makes the accuracy number noise, not signal",
    )
    p.add_argument("--seed", type=int, default=None,
                   help="split seed (default: eval.umap_seed from config, else 42)")
    p.add_argument("--dist-only", action="store_true",
                   help="run part A (distribution) only; skip the embedding/backbone step")
    return p.parse_args()


def load_metadata(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["w"] = int(r["w"])
            r["h"] = int(r["h"])
            r["area"] = int(r["area"])
            r["min_dim"] = int(r["min_dim"])
            r["truncation"] = int(r["truncation"])
            r["occlusion"] = int(r["occlusion"])
            rows.append(r)
    return rows

def run_distribution_analysis(rows, out_dir):
    min_dims = np.array([r["min_dim"] for r in rows])
    classes = sorted(set(r["category_name"] for r in rows))

    percentiles = [1, 5, 10, 25, 50, 75, 90]
    print("\n=== min(w,h) percentiles, all classes combined ===")
    table_rows = []
    for p in percentiles:
        val = np.percentile(min_dims, p)
        table_rows.append((p, val))
        print(f"  p{p:>2}: {val:.1f}px")

    # per-class percentiles
    print("\n=== p10 / p50 of min(w,h) per class ===")
    per_class_stats = {}
    for c in classes:
        vals = np.array([r["min_dim"] for r in rows if r["category_name"] == c])
        if len(vals) == 0:
            continue
        p10, p50 = np.percentile(vals, 10), np.percentile(vals, 50)
        per_class_stats[c] = (p10, p50, len(vals))
        print(f"  {c:>20}: n={len(vals):>6}  p10={p10:6.1f}px  p50={p50:6.1f}px")

    # cumulative loss curve: what fraction of boxes you lose at each cutoff
    thresholds = np.arange(0, 129, 4)
    frac_lost = [np.mean(min_dims < t) for t in thresholds]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(min_dims, bins=100, range=(0, 200))
    axes[0].set_xlabel("min(w, h) px")
    axes[0].set_ylabel("count")
    axes[0].set_title("box size distribution (min dim, unfiltered GT)")
    for p, val in table_rows:
        axes[0].axvline(val, color="gray", linestyle=":", alpha=0.5)

    axes[1].plot(thresholds, frac_lost, marker="o", markersize=3)
    axes[1].set_xlabel("candidate size threshold (px)")
    axes[1].set_ylabel("fraction of GT boxes dropped")
    axes[1].set_title("data loss vs threshold")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "size_distribution.png", dpi=150)
    plt.close(fig)

    print(f"\nsaved distribution plots to {out_dir / 'size_distribution.png'}")
    return per_class_stats


def main():
    args = parse_args()
    cfg = {}
    cfg_path = Path(args.config) if args.config else default_config_path()
    if cfg_path.exists():
        cfg = load_config(cfg_path)
        print(f"config: {cfg_path}")
    else:
        print(f"no config at {cfg_path} -- using built-in defaults (image_size=224, knn_k=5, seed=42)")

    image_size = (cfg.get("chips", {}) or {}).get("image_size", 224)
    knn_k = args.knn_k if args.knn_k is not None else (cfg.get("eval", {}) or {}).get("knn_k", 5)
    seed = args.seed if args.seed is not None else (cfg.get("eval", {}) or {}).get("umap_seed", 42)

    metadata = args.metadata or "data/chips/gt_unfiltered/metadata.csv"
    if not Path(metadata).exists():
        raise SystemExit(f"metadata not found at {metadata} -- run extract_gt_chips_unfiltered.py "
                         f"first, or pass --metadata")

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        plots_dir = (cfg.get("results", {}) or {}).get("plots_dir")
        out_dir = Path(plots_dir) / "size_threshold" if plots_dir else Path("size_threshold_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_metadata(metadata)
    print(f"loaded {len(rows)} chips from {metadata}")
    print(f"settings: image_size={image_size}  knn_k={knn_k}  seed={seed}  out={out_dir}")

    run_distribution_analysis(rows, out_dir)

if __name__ == "__main__":
    main()
