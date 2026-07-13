"""
loads cached embeddings and computes:
  - silhouette score (higher = better, range -1 to 1)
  - davies-bouldin index (lower = better)
  - kNN classification accuracy (higher = better)
  - macro F1 score (higher = better)
  - UMAP plots
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import davies_bouldin_score, f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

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

def cache_name(ext_name: str, split: str, grouped: bool) -> str:
    return f"{ext_name}_{split}_{'grouped' if grouped else 'ungrouped'}.npz"

def load_cache(cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(cache_path, allow_pickle=True)
    return data["embeddings"], data["labels"].astype(str)

def read_head_stamp(cache_path: Path):
    data = np.load(cache_path, allow_pickle=True)
    return str(data["head_stamp"]) if "head_stamp" in data.files else None


def compute_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    knn_k: int = 5,
    umap_seed: int = 67,
) -> dict:
    le = LabelEncoder()
    label_ids = le.fit_transform(labels)

    sil = silhouette_score(embeddings, label_ids, metric="euclidean", sample_size=5000, random_state=umap_seed)
    db = davies_bouldin_score(embeddings, label_ids)

    # fit knn using data
    knn = KNeighborsClassifier(n_neighbors=knn_k, metric="euclidean", n_jobs=-1)
    train_le = LabelEncoder()
    train_label_ids = train_le.fit_transform(train_labels)
    knn.fit(train_embeddings, train_label_ids)
    preds = knn.predict(embeddings)

    # if val/test has a class gt never saw, knn cant predict it
    unseen = set(labels.tolist()) - set(train_le.classes_.tolist())
    if unseen:
        raise ValueError(
            f"Eval split has classes not in the gt/train set: {sorted(unseen)}.\n"
            f"kNN can only predict classes it saw in gt. Check your splits share all classes."
        )
    eval_label_ids = np.array([train_le.transform([c])[0] for c in labels])
    knn_acc = float((preds == eval_label_ids).mean())
    f1_macro = float(f1_score(eval_label_ids, preds, average="macro"))

    # per-class kNN accuracy
    per_class = {}
    for cls_id, cls_name in enumerate(train_le.classes_):
        mask = eval_label_ids == cls_id
        if mask.sum() == 0:
            continue
        per_class[cls_name] = float((preds[mask] == cls_id).sum()) / float(mask.sum())

    return {
        "f1_macro": float(f1_macro),   
        "silhouette": float(sil),  
        "davies_bouldin": float(db), 
        "knn_accuracy": float(knn_acc),
        "per_class_knn": per_class,
        "n_samples": len(labels),
        "n_classes": len(le.classes_),
    }


def make_umap_plot(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str,
    out_path: Path,
    umap_seed: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
):
    try:
        import umap
    except ImportError:
        print("umap-learn not installed, skipping plot.")
        return

    print(f"Running UMAP (n={len(embeddings)})...")
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=umap_seed,
        metric="euclidean",
    )
    reduced = reducer.fit_transform(embeddings)

    classes = sorted(set(labels))
    cmap = plt.get_cmap("tab10")
    colors = {cls: cmap(i) for i, cls in enumerate(classes)}

    fig, ax = plt.subplots(figsize=(10, 8))
    for cls in classes:
        mask = labels == cls
        ax.scatter(
            reduced[mask, 0], reduced[mask, 1],
            c=[colors[cls]], label=cls,
            s=8, alpha=0.6, linewidths=0,
        )

    ax.set_title(title, fontsize=13)
    ax.legend(markerscale=3, fontsize=8, loc="best")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--no-umap", action="store_true", help="Skip UMAP plots")
    parser.add_argument("--split", choices=["gt", "val", "test"], default="val",
                        help="Which chips to evaluate (val or test)")
    parser.add_argument("--train-split", choices=["gt", "val", "test"], default="gt",
                    help="Which split to fit the kNN on (the one the head was trained on)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    grouped = build_group_map(cfg) is not None
    cache_dir = Path(cfg["data"]["cache_dir"])
    plots_dir = Path(cfg["results"]["plots_dir"])
    metrics_dir = Path(cfg["results"]["metrics_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg.get("eval", {})
    knn_k = eval_cfg.get("knn_k", 5)
    umap_seed = eval_cfg.get("umap_seed", 67)
    umap_n = eval_cfg.get("umap_n_neighbors", 15)
    umap_md = eval_cfg.get("umap_min_dist", 0.1)

    extractors_cfg = cfg.get("extractors", [])
    enabled = [e["name"] for e in extractors_cfg if e.get("enabled", True)]

    all_results = {}

    for ext_name in enabled:
        cache_path = cache_dir / cache_name(ext_name, args.split, grouped)
        if not cache_path.exists():
            print(f"[{ext_name}] No cache at {cache_path}, run run_embeddings.py first.")
            continue

        print(f"\n[{ext_name}] Evaluating...")
        embeddings, labels = load_cache(cache_path)
        print(f"Embeddings: {embeddings.shape}, Classes: {sorted(set(labels))}")

        # fit knn on gt (train) embeddings
        train_cache = cache_dir / cache_name(ext_name, args.train_split, grouped)
        if not train_cache.exists():
            print(f"[{ext_name}] No train cache at {train_cache}. Skipping.")
            continue
        train_embeddings, train_labels = load_cache(train_cache)

        # gt and the eval split must be projected by the SAME head, else theyre in different embedding spaces and kNN collapses
        train_stamp = read_head_stamp(train_cache)
        eval_stamp = read_head_stamp(cache_path)
        if train_stamp != eval_stamp:
            print(f"\n[{ext_name}] ✗ HEAD MISMATCH, refusing to evaluate.\n"
                  f"{args.train_split} cache projected by head: {train_stamp}\n"
                  f"{args.split} cache projected by head: {eval_stamp}\n"
                  f"These are different heads, so the scores would be inaccurate.\n"
                  f"Re-project both from one head, no retraining in between:\n"
                  f"python scripts/finetune.py --loss <loss>\n"
                  f"python scripts/finetune.py --apply-to {args.split} --loss <loss>\n"
                  f"Then re-run this eval.")
            continue

        metrics = compute_metrics(embeddings, labels,
                                  train_embeddings=train_embeddings,
                                  train_labels=train_labels,
                                  knn_k=knn_k, umap_seed=umap_seed)
        all_results[ext_name] = metrics

        print(f"F1 (macro):      {metrics['f1_macro']:.4f}  (higher better)")
        print(f"Silhouette:      {metrics['silhouette']:.4f}  (higher better)")
        print(f"Davies-Bouldin:  {metrics['davies_bouldin']:.4f}  (lower better)")
        print(f"kNN accuracy:    {metrics['knn_accuracy']:.4f}  (higher better)")
        print(f"Per-class kNN:")
        for cls, acc in sorted(metrics["per_class_knn"].items()):
            print(f"{cls:<20} {acc:.3f}")

        if not args.no_umap:
            tag = "grouped" if grouped else "ungrouped"
            plot_path = plots_dir / f"umap_{ext_name}_{args.split}_{tag}.png"
            make_umap_plot(
                embeddings, labels,
                title=f"{ext_name} UMAP ({args.split})",
                out_path=plot_path,
                umap_seed=umap_seed,
                n_neighbors=umap_n,
                min_dist=umap_md,
            )

    # save metrics to JSON
    tag = "grouped" if grouped else "ungrouped"
    metrics_path = metrics_dir / f"results_{args.split}_{tag}.json"
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll metrics saved to {metrics_path}")

    # print leaderboard
    print("\n" + "="*75)
    print(f"LEADERBOARD ({args.split} split)")
    print("="*75)
    print(f"{'Extractor':<30} {'F1 (macro)':>12} {'Silhouette':>12} {'DB Index':>10} {'kNN Acc':>10}")
    print("-"*75)
    for name, m in sorted(all_results.items(),
                           key=lambda x: x[1]["f1_macro"], reverse=True):
        print(f"{name:<30} {m['f1_macro']:>12.4f} {m['silhouette']:>12.4f} "
              f"{m['davies_bouldin']:>10.4f} {m['knn_accuracy']:>10.4f}")


if __name__ == "__main__":
    main()
