"""
relabels ungrouped cached embeddings into the class groups from config
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.evaluate import build_group_map, cache_name, load_cache, read_head_stamp


def check_group_map_covers(group_map: dict, cfg: dict) -> None: # every fine class in config must map somewhere
    fine = set(cfg["classes"].values())
    mapped = set(group_map.keys())
    missing = fine - mapped
    extra = mapped - fine
    if missing:
        raise ValueError(f"classes in `classes` but not in any group: {sorted(missing)}\n"
                         f"every class must appear exactly once across class_groups.groups")
    if extra:
        raise ValueError(f"classes in class_groups but not in `classes`: {sorted(extra)}")


def relabel(labels: np.ndarray, group_map: dict) -> np.ndarray:
    unknown = set(labels.tolist()) - set(group_map.keys())
    if unknown:
        raise ValueError(f"cache has labels with no group mapping: {sorted(unknown)}")
    return np.array([group_map[str(l)] for l in labels])


def print_counts(title: str, labels: np.ndarray, batch_size: int | None = None) -> None:
    names, counts = np.unique(labels, return_counts=True)
    total = counts.sum()
    print(f"\n  {title}  (n={total})")
    for name, c in sorted(zip(names, counts), key=lambda x: -x[1]):
        pct = 100.0 * c / total
        warn = ""
        if batch_size:
            exp_per_batch = batch_size * c / total
            if exp_per_batch < 2.0:
                warn = f"  <- ~{exp_per_batch:.1f}/batch, too thin for positives"
            elif exp_per_batch < 5.0:
                warn = f"  <- ~{exp_per_batch:.1f}/batch, thin"
        print(f"    {str(name):<16} {c:>7}  ({pct:>5.1f}%){warn}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--splits", nargs="+", default=["gt", "val", "test"],
                        choices=["gt", "val", "test"])
    parser.add_argument("--counts-only", action="store_true",
                        help="report counts, dont write grouped caches")
    parser.add_argument("--overwrite", action="store_true",
                        help="overwrite existing grouped caches")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    group_map = build_group_map(cfg)
    if group_map is None:
        raise SystemExit("class_groups.enabled is false, nothing to relabel")
    check_group_map_covers(group_map, cfg)

    n_groups = len(set(group_map.values()))
    print(f"grouping: {n_groups} groups from {len(group_map)} fine classes")
    for grp in sorted(set(group_map.values())):
        members = sorted(k for k, v in group_map.items() if v == grp)
        print(f"  {grp:<16} <- {members}")

    cache_dir = Path(cfg["data"]["cache_dir"])
    ext = cfg["finetune"]["extractor"]
    batch_size = cfg.get("finetune", {}).get("batch_size")

    for split in args.splits:
        src = cache_dir / cache_name(ext, split, grouped=False)
        dst = cache_dir / cache_name(ext, split, grouped=True)

        if not src.exists():
            print(f"\n[{split}] no ungrouped cache at {src}, skipping")
            continue

        stamp = read_head_stamp(src)
        if stamp is not None:
            raise ValueError(f"[{split}] {src.name} carries head_stamp={stamp!r}.\n"
                             f"this is a head-projected cache, not frozen backbone output.\n"
                             f"relabel the frozen ungrouped cache instead, then re-project "
                             f"with finetune.py --apply-to {split}")

        emb, fine_labels = load_cache(src)
        coarse = relabel(fine_labels, group_map)

        print(f"\n[{split}] {emb.shape[0]} chips, {emb.shape[1]}-d")
        print_counts("fine classes", fine_labels)
        print_counts("groups", coarse, batch_size=batch_size)

        if args.counts_only:
            continue
        if dst.exists() and not args.overwrite:
            print(f"  {dst.name} exists, pass --overwrite to replace")
            continue

        np.savez(dst, embeddings=emb, labels=coarse)
        print(f"  wrote {dst}")

    if args.counts_only:
        print("\ncounts-only, no caches written")


if __name__ == "__main__":
    main()
