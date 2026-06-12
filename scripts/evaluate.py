"""
loads cached embeddings and computes:
  - silhouette score (higher = better, range -1 to 1)
  - davies-bouldin index (lower = better)
  - kNN classification accuracy (higher = better)
  - UMAP plots
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_cache(cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(cache_path, allow_pickle=True)
    return data["embeddings"], data["labels"].astype(str)


def compute_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    knn_k: int = 5,
) -> dict:
    le = LabelEncoder()
    label_ids = le.fit_transform(labels)

    sil = silhouette_score(embeddings, label_ids, metric="euclidean", sample_size=5000)
    db = davies_bouldin_score(embeddings, label_ids)

    knn = KNeighborsClassifier(n_neighbors=knn_k, metric="euclidean", n_jobs=-1)
    knn_acc = cross_val_score(knn, embeddings, label_ids, cv=5, scoring="accuracy").mean()

    # per-class kNN accuracy
    knn.fit(embeddings, label_ids)
    preds = knn.predict(embeddings)
    per_class = {}
    for cls_id, cls_name in enumerate(le.classes_):
        mask = label_ids == cls_id
        if mask.sum() == 0:
            continue
        per_class[cls_name] = int((preds[mask] == cls_id).sum()) / int(mask.sum())

    return {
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
    cmap = plt.get_cmap("tab20")
    colors = {cls: cmap(i / len(classes)) for i, cls in enumerate(classes)}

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
    parser.add_argument("--split", choices=["gt", "val"], default="gt",
                        help="Which chips to evaluate")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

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
        cache_path = cache_dir / f"{ext_name}_{args.split}.npz"
        if not cache_path.exists():
            print(f"[{ext_name}] No cache at {cache_path}, run run_embeddings.py first.")
            continue

        print(f"\n[{ext_name}] Evaluating...")
        embeddings, labels = load_cache(cache_path)
        print(f"Embeddings: {embeddings.shape}, Classes: {sorted(set(labels))}")

        metrics = compute_metrics(embeddings, labels, knn_k=knn_k)
        all_results[ext_name] = metrics

        print(f"Silhouette:      {metrics['silhouette']:.4f}  (higher better)")
        print(f"Davies-Bouldin:  {metrics['davies_bouldin']:.4f}  (lower better)")
        print(f"kNN accuracy:    {metrics['knn_accuracy']:.4f}  (higher better)")
        print(f"Per-class kNN:")
        for cls, acc in sorted(metrics["per_class_knn"].items()):
            print(f"{cls:<20} {acc:.3f}")

        if not args.no_umap:
            plot_path = plots_dir / f"umap_{ext_name}_{args.split}.png"
            make_umap_plot(
                embeddings, labels,
                title=f"{ext_name} UMAP ({args.split})",
                out_path=plot_path,
                umap_seed=umap_seed,
                n_neighbors=umap_n,
                min_dist=umap_md,
            )

    # save metrics to JSON
    metrics_path = metrics_dir / f"results_{args.split}.json"
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll metrics saved to {metrics_path}")

    # print leaderboard
    print("\n" + "="*65)
    print(f"LEADERBOARD ({args.split} split)")
    print("="*65)
    print(f"{'Extractor':<30} {'Silhouette':>12} {'DB Index':>10} {'kNN Acc':>10}")
    print("-"*65)
    for name, m in sorted(all_results.items(),
                           key=lambda x: x[1]["knn_accuracy"], reverse=True):
        print(f"{name:<30} {m['silhouette']:>12.4f} "
              f"{m['davies_bouldin']:>10.4f} {m['knn_accuracy']:>10.4f}")


if __name__ == "__main__":
    main()
