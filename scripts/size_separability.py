"""
benchmarks different chip sizes with knn, f1 and silhouette
python size_separability.py --npz data/cache/dinov3_convnext_base_gt_unfiltered.npz --metadata data/chips/gt_unfiltered/metadata.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--npz", help="cached .npz with keys embeddings/labels/paths")
    src.add_argument("--npy-dir", help="dir holding embeddings.npy / labels.npy / paths.npy")
    p.add_argument("--metadata", required=True,
                   help="gt_unfiltered/metadata.csv (carries chip_path + min_dim)")
    p.add_argument("--config", default="config.yaml",
                   help="config.yaml -- read class_groups from here for hard-merge")
    p.add_argument("--no-merge", action="store_true",
                   help="ignore class_groups and score the raw 10 classes")
    p.add_argument("--out-dir", default="results/plots/size_threshold")
    p.add_argument("--bins", type=int, nargs="+",
                   default=[16, 24, 32, 48, 64, 96, 128],
                   help="min(w,h) bin edges in px")
    p.add_argument("--per-class-cap", type=int, default=800,
                   help="max chips per class per bin (class-balancing before scoring)")
    p.add_argument("--min-per-bin", type=int, default=100,
                   help="skip a bin's kNN if fewer than this many chips survive balancing")
    p.add_argument("--knn-k", type=int, default=5)
    p.add_argument("--sil-sample", type=int, default=5000,
                   help="silhouette sample_size cap (matches evaluate.compute_metrics)")
    p.add_argument("--seed", type=int, default=67)
    return p.parse_args()


def load_embeddings(args):
    if args.npz:
        data = np.load(args.npz, allow_pickle=True)
        return (data["embeddings"].astype(np.float32),
                data["labels"].astype(str),
                data["paths"].astype(str))
    d = Path(args.npy_dir)
    return (np.load(d / "embeddings.npy", allow_pickle=True).astype(np.float32),
            np.load(d / "labels.npy", allow_pickle=True).astype(str),
            np.load(d / "paths.npy", allow_pickle=True).astype(str))


def _basename(p):
    return p.replace("\\", "/").rstrip("/").split("/")[-1]


def load_size_by_path(metadata_path):
    size = {}
    collisions = 0
    for r in _read_metadata_rows(metadata_path):
        if r["chip_path"]:
            b = _basename(r["chip_path"])
            if b in size and size[b] != int(r["min_dim"]):
                collisions += 1
            size[b] = int(r["min_dim"])
    if collisions:
        print(f"WARNING: {collisions} basename collisions with differing sizes -- "
              f"filenames aren't unique, join may be slightly off. consider joining "
              f"on class/basename instead.")
    return size


def _read_metadata_rows(metadata_path):
    with open(metadata_path, newline="") as f:
        yield from csv.DictReader(f)


def build_merge_map(config_path, present_classes):
    import yaml
    cfg = yaml.safe_load(open(config_path))
    cg = cfg.get("class_groups") # read class grouping from config
    if not cg or not cg.get("enabled", False):
        return None, None

    groups = cg.get("groups", {})
    merge_map = {}
    for group_name, members in groups.items():
        for cls in members:
            if cls in merge_map:
                raise SystemExit(f"class '{cls}' appears in multiple groups -- fix config class_groups")
            merge_map[cls] = group_name

    # coverage check against what's actually in the embeddings
    present = set(present_classes)
    uncovered = present - set(merge_map)
    if uncovered:
        raise SystemExit(
            f"class_groups doesn't cover {sorted(uncovered)} -- every class in the data "
            f"must map to a group (hard-merge changes the whole label space). fix config."
        )
    # stable group order for plotting/reporting
    group_order = list(groups.keys())
    return merge_map, group_order


def bin_of(min_dim, edges, labels):
    for i in range(len(edges) - 1):
        if edges[i] <= min_dim < edges[i + 1]:
            return labels[i]
    return labels[-1]


def balance_bin(idxs, y, cap, rng):
    """cap per class within a bin so scores reflect separability, not priors."""
    by_class = defaultdict(list)
    for i in idxs:
        by_class[y[i]].append(i)
    kept = []
    for cls, members in by_class.items():
        if len(members) > cap:
            kept.extend(rng.choice(members, size=cap, replace=False).tolist())
        else:
            kept.extend(members)
    return np.array(kept)


def score_bin(emb, y, knn_k, sil_sample, seed):
    le = LabelEncoder()
    yid = le.fit_transform(y)
    n_classes = len(le.classes_)
    if n_classes < 2:
        return None  # can't measure separability with one class

    # silhouette on the whole bin
    sample = min(sil_sample, len(emb) - 1)
    sil = float(silhouette_score(emb, yid, metric="euclidean", sample_size=sample, random_state=seed))

    # knn 
    try:
        Xf, Xq, yf, yq = train_test_split(emb, yid, test_size=0.3, stratify=yid, random_state=seed)
    except ValueError:
        Xf, Xq, yf, yq = train_test_split(emb, yid, test_size=0.3, random_state=seed)

    knn = KNeighborsClassifier(n_neighbors=min(knn_k, len(Xf)), metric="euclidean", n_jobs=-1)
    knn.fit(Xf, yf)
    preds = knn.predict(Xq)
    acc = float((preds == yq).mean())
    f1 = float(f1_score(yq, preds, average="macro"))
    return dict(silhouette=sil, knn_acc=acc, f1_macro=f1, n_classes=n_classes)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    emb, labels, paths = load_embeddings(args)
    print(f"loaded {len(emb)} embeddings, dim={emb.shape[1]}, {len(set(labels))} raw classes")

    # hard-merge fine classes into coarse groups
    if not args.no_merge:
        merge_map, group_order = build_merge_map(args.config, set(labels.tolist()))
        if merge_map:
            labels = np.array([merge_map[c] for c in labels])
            print(f"merged into {len(group_order)} groups: {group_order}")
            for g in group_order:
                members = [k for k, v in merge_map.items() if v == g]
                print(f"{g:<16} <- {members}")
        else:
            print("class_groups disabled/absent -- scoring raw classes")
    else:
        print("--no-merge set -- scoring raw classes")

    size_by_path = load_size_by_path(args.metadata)
    print(f"metadata carries sizes for {len(size_by_path)} chips")

    min_dims = np.array([size_by_path.get(_basename(p), -1) for p in paths])
    n_matched = int((min_dims >= 0).sum())
    print(f"joined {n_matched}/{len(paths)} chips to a size "
          f"({len(paths) - n_matched} unmatched -- excluded)")
    if n_matched == 0:
        raise SystemExit(
            "no chip matched between npz and metadata even on basename.\n"
            f"npz basename:{_basename(paths[0])}\n"
            "check a chip_path basename in the metadata csv matches.\n"
            "if the extractor that made the npz and the metadata came from\n"
            "different extraction runs, the filenames won't line up -- re-run\n"
            "the size analysis against the metadata.csv from the SAME run that\n"
            "produced these chips."
        )

    edges = [0] + sorted(args.bins) + [float("inf")]
    bin_labels = [f"[{edges[i]},{edges[i+1]})" for i in range(len(edges) - 1)]
    # relabel the last edge nicely
    bin_labels[-1] = f"[{edges[-2]},inf)"

    # assign bins (only for matched chips)
    matched = min_dims >= 0
    emb_m, labels_m, dims_m = emb[matched], labels[matched], min_dims[matched]
    chip_bins = np.array([bin_of(d, edges, bin_labels) for d in dims_m])

    results = []
    for label in bin_labels:
        sel = np.where(chip_bins == label)[0]
        raw_n = len(sel)
        if raw_n == 0:
            print(f"  bin {label:>12}: empty")
            continue

        bal = balance_bin(sel, labels_m, args.per_class_cap, rng)
        if len(bal) < args.min_per_bin:
            print(f"  bin {label:>12}: raw={raw_n:>6} balanced={len(bal):>5} "
                  f"< min-per-bin, skipping score")
            continue

        s = score_bin(emb_m[bal], labels_m[bal], args.knn_k, args.sil_sample, args.seed)
        if s is None:
            print(f"  bin {label:>12}: raw={raw_n:>6} only 1 class after balancing, skipping")
            continue

        s.update(bin=label, raw_n=raw_n, balanced_n=len(bal))
        results.append(s)
        print(f"  bin {label:>12}: raw={raw_n:>6} bal={len(bal):>5} "
              f"classes={s['n_classes']:>2}  kNN={s['knn_acc']:.3f}  "
              f"F1={s['f1_macro']:.3f}  sil={s['silhouette']:.3f}")

    if not results:
        raise SystemExit("no bin had enough data to score -- widen bins or lower --min-per-bin")

    # plot
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(results))
    ax.plot(x, [r["knn_acc"] for r in results], marker="o", label="kNN accuracy")
    ax.plot(x, [r["f1_macro"] for r in results], marker="s", label="F1 (macro)")
    ax.plot(x, [r["silhouette"] for r in results], marker="^", label="silhouette")
    ax.set_xticks(x)
    ax.set_xticklabels([r["bin"] for r in results], rotation=45, ha="right")
    ax.set_xlabel("min(w,h) bin (px)")
    ax.set_ylabel("within-bin separability")
    ax.set_title("class separability vs box size (balanced, self-separability)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "size_separability.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    csv_path = out_dir / "size_separability.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bin", "raw_n", "balanced_n", "n_classes",
                                          "knn_acc", "f1_macro", "silhouette"])
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in w.fieldnames})

    print(f"\nsaved {plot_path}")
    print(f"saved {csv_path}")
    print("\nread the threshold off the knee: the smallest bin whose kNN/F1 is still")
    print("acceptable is your cutoff. pair it with the part-A data-loss number")
    print("(what % of boxes fall below that size) when you bring it to Jeremiah.")

if __name__ == "__main__":
    main()
