"""
gives quantitative data to suggest which classes to group together.
uses centroid geometry, kNN confusion matrix, and merged silhouette score to determine best merging fits
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.evaluate import cache_name, load_cache


def balance_by_class(embeddings, labels, cap, seed=67):
    rng = np.random.default_rng(seed)
    keep = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    rng.shuffle(keep) # dont leave it class-blocked
    return embeddings[keep], labels[keep]

# get mean embedding per class
def class_centroids(embeddings, labels): 
    names = sorted(set(labels))
    cents = np.stack([embeddings[labels == c].mean(axis=0) for c in names])
    return names, cents

# get euclidean dist between every pair of centroids
def pairwise_distance_matrix(centroids):
    diff = centroids[:, None, :] - centroids[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def confusion_distance_matrix(embeddings, labels, train_emb, train_lab, k=5):
    names = sorted(set(labels) | set(train_lab))
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean", n_jobs=-1) 
    knn.fit(train_emb, train_lab) # fit knn on train
    preds = knn.predict(embeddings)

    cm = confusion_matrix(labels, preds, labels=names).astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0 
    cm_norm = cm / row_sums 

    sym = (cm_norm + cm_norm.T) / 2.0 
    dist = 1.0 - sym
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0 
    return names, dist, cm.astype(int)


def linkage_from_matrix(dist_matrix, method="average"):
    condensed = squareform(dist_matrix, checks=False)
    return linkage(condensed, method=method)


def print_merge_order(names, Z, title):
    print(f"\n{'='*60}\n{title}\n{'='*60}")
    n = len(names)
    cluster_members = {i: [names[i]] for i in range(n)}
    for row, (a, b, height, _) in enumerate(Z):
        a, b = int(a), int(b)
        members = cluster_members[a] + cluster_members[b]
        cluster_members[n + row] = members
        left = "+".join(cluster_members[a])
        right = "+".join(cluster_members[b])
        print(f"  h={height:.4f}  merge  [{left}]  +  [{right}]")


def silhouette_merge_scores(embeddings, labels, group_map=None):
    le = LabelEncoder()
    base_ids = le.fit_transform(labels)
    base_sil = silhouette_score(embeddings, base_ids, sample_size=min(5000, len(labels)), random_state=67) # get baseline silhouette score

    names = list(le.classes_)
    results = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            merged = labels.copy()
            merged[merged == names[j]] = names[i] # collapse j into i
            m_ids = LabelEncoder().fit_transform(merged)
            if len(set(m_ids)) < 2:
                continue
            m_sil = silhouette_score(embeddings, m_ids, sample_size=min(5000, len(labels)), random_state=67)
            results.append((names[i], names[j], m_sil - base_sil)) # append change in silhouette score, pos means merging was useful, neg is bad
    results.sort(key=lambda x: x[2], reverse=True)
    return base_sil, results


def cut_to_groups(names, Z, k):
    assign = fcluster(Z, t=k, criterion="maxclust")
    groups = {}
    for name, gid in zip(names, assign):
        groups.setdefault(int(gid), []).append(str(name)) 
    return groups


def compare_to_config(data_groups, config_groups):
    cfg_sets = {frozenset(v) for v in config_groups.values()}
    data_sets = {frozenset(v) for v in data_groups.values()}
    matched = cfg_sets & data_sets
    only_cfg = cfg_sets - data_sets
    only_data = data_sets - cfg_sets
    return matched, only_cfg, only_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--split", choices=["gt", "val", "test"], default="val",
                        help="which split to decide on (val); test = blind check")
    parser.add_argument("--train-split", choices=["gt", "val", "test"], default="gt",
                        help="split to fit the kNN confusion signal on")
    parser.add_argument("--per-class-cap", type=int, default=None,
                        help="subsample cap per class; default = min class count")
    parser.add_argument("--linkage", default="average",
                        choices=["average", "complete", "ward"])
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cache_dir = Path(cfg["data"]["cache_dir"])
    ext = cfg["finetune"]["extractor"]

    eval_split_path = cache_dir / cache_name(ext, args.split, grouped=False)
    train_split_path = cache_dir / cache_name(ext, args.train_split, grouped=False)
    for p in (eval_split_path, train_split_path):
        if not p.exists():
            raise FileNotFoundError(f"need ungrouped cache: {p}\n"
                                    f"set class_groups.enabled: false and run run_embeddings.py, "
                                    f"or point at your bake-off caches.")

    emb, lab = load_cache(eval_split_path)
    train_emb, train_lab = load_cache(train_split_path)
    print(f"loaded {args.split}: {emb.shape}, classes: {sorted(set(lab))}")

    # balance both splits so classes with large counts (like car) dont swamp the centroids / confusion
    cap = args.per_class_cap or min(np.bincount(LabelEncoder().fit_transform(lab)))
    emb, lab = balance_by_class(emb, lab, cap)
    train_cap = args.per_class_cap or min(np.bincount(LabelEncoder().fit_transform(train_lab)))
    train_emb, train_lab = balance_by_class(train_emb, train_lab, train_cap)
    print(f"balanced to {cap}/class (eval), {train_cap}/class (train)")

    # signal A: centroid geometry
    names_a, cents = class_centroids(emb, lab)
    dist_a = pairwise_distance_matrix(cents)
    Z_a = linkage_from_matrix(dist_a, method=args.linkage)
    print_merge_order(names_a, Z_a, "SIGNAL A: centroid geometry (euclidean between centroids)")

    # signal B: confusion structure
    names_b, dist_b, cm = confusion_distance_matrix(
        emb, lab, train_emb, train_lab, k=cfg.get("eval", {}).get("knn_k", 5))
    Z_b = linkage_from_matrix(dist_b, method=args.linkage)
    print_merge_order(names_b, Z_b, "SIGNAL B: kNN confusion (1 - symmetrised confusability)")

    # print the raw confusion matrix - the actual failure evidence
    print(f"\n{'confusion matrix (rows=true, cols=pred)':^60}")
    print("           " + " ".join(f"{n[:6]:>7}" for n in names_b))
    for i, n in enumerate(names_b):
        print(f"  {n:<9}" + " ".join(f"{cm[i, j]:>7}" for j in range(len(names_b))))

    # signal C: silhouette merge scores
    base_sil, merge_scores = silhouette_merge_scores(emb, lab)
    print(f"\n{'='*60}\nSIGNAL C: silhouette merge scores  (base silhouette={base_sil:.4f})\n{'='*60}")
    print("  positive = merging helps (not separable), negative = destroys structure")
    for a, b, delta in merge_scores:
        flag = "  <- merge" if delta > 0 else ""
        print(f"  {a:<18} + {b:<18}  d_sil={delta:+.4f}{flag}")

    # show potential merging candidates from signal b
    b_candidates = [(names_b, row) for row in Z_b if row[2] < 0.999]
    if not b_candidates:
        print("  none - no class pairs confuse enough to suggest a merge")
    else:
        n = len(names_b)
        cm_members = {i: [names_b[i]] for i in range(n)}
        for row_i, (a, b, height, _) in enumerate(Z_b):
            a, b = int(a), int(b)
            cm_members[n + row_i] = cm_members[a] + cm_members[b]
            if height < 0.999:
                left = "+".join(cm_members[a]); right = "+".join(cm_members[b])
                print(f"  confusability {1-height:.3f}  [{left}] <-> [{right}]")

    cfg_groups = cfg.get("class_groups", {}).get("groups", {})
    k = len(cfg_groups) if cfg_groups else 4
    print(f"\n{'='*60}\nDATA-DRIVEN {k}-CUT (signal A) vs CONFIG GROUPS\n{'='*60}")
    groups = cut_to_groups(names_a, Z_a, k)
    matched, only_cfg, only_data = compare_to_config(groups, cfg_groups)
    print(f"\n  [A centroid] {k}-cut:")
    for gid, members in sorted(groups.items()):
        print(f"    {sorted(members)}")
    print(f"\n  agree with config: {len(matched)}/{len(cfg_groups)} groups")
    if only_data:
        print(f"  data says merge (not in config): {[sorted(s) for s in only_data]}")
    if only_cfg:
        print(f"  config says merge (data splits):  {[sorted(s) for s in only_cfg]}")
    if not only_data and not only_cfg:
        print("  -> data-driven grouping exactly matches your hand-picked groups")

    # plots
    if not args.no_plots:
        out_dir = Path(cfg["results"]["plots_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for sig, names_x, Z in [("centroid", names_a, Z_a), ("confusion", names_b, Z_b)]:
            fig, ax = plt.subplots(figsize=(10, 5))
            dendrogram(Z, labels=names_x, ax=ax, leaf_rotation=30)
            ax.set_title(f"class grouping dendrogram - {sig} ({args.split}, {args.linkage} linkage)")
            ax.set_ylabel("merge height")
            fig.tight_layout()
            p = out_dir / f"grouping_dendro_{sig}_{args.split}.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
