"""
finetunes a small classifier head added to DINOv3_ConvNeXt_base (backbone frozen) with triplet loss
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
import yaml
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluate import compute_metrics, cache_name, build_group_map
import hashlib

def head_stamp(state_dict) -> str: # let cache record which mlp head projected them
    h = hashlib.md5()
    for k in sorted(state_dict.keys()):
        h.update(k.encode())
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:12]

class MLPHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, output_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return F.normalize(out, dim=-1)

class EmbeddingDataset(Dataset): # loads cached embeddings that dinov3 base extracted
    def __init__(self, cache_path: Path, verbose: bool = True):
        data = np.load(cache_path, allow_pickle=True)
        self.embeddings = torch.from_numpy(data["embeddings"].astype(np.float32))
        raw_labels = data["labels"].astype(str)

        # encode string labels to int ids
        self.classes = sorted(set(raw_labels.tolist()))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.labels = torch.tensor(
            [self.class_to_idx[l] for l in raw_labels], dtype=torch.long
        )

        if verbose: # quiet during per-epoch val eval so it doesnt spam the loss line
            print(f"Loaded {len(self.embeddings)} embeddings,"
                  f"{len(self.classes)} classes, dim={self.embeddings.shape[1]}")
            print(f"Classes: {self.classes}")

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]

    @property
    def embedding_dim(self) -> int:
        return self.embeddings.shape[1]

def make_balanced_sampler(dataset: EmbeddingDataset) -> WeightedRandomSampler:
    labels = dataset.labels.numpy()
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(dataset),
        replacement=True,
    )

# supervised contrastive loss
def supcon_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.2,

) -> torch.Tensor:

    device = embeddings.device
    n = embeddings.shape[0]

    # cosine similarity matrix
    sim = torch.mm(embeddings, embeddings.T) / temperature

    sim_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - sim_max.detach()  

    eye = torch.eye(n, dtype=torch.bool, device=device)
    sim.masked_fill_(eye, float("-inf"))

    labels_col = labels.unsqueeze(1)
    same_class = (labels_col == labels_col.T) & ~eye 

    log_probs = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    # mean over all positive pairs
    n_positives = same_class.sum(dim=1).clamp(min=1)
    loss = -(torch.where(same_class, log_probs, torch.zeros_like(log_probs))).sum(dim=1) / n_positives
    return loss.mean()

def batch_semi_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    dist = torch.cdist(embeddings, embeddings, p=2)

    labels_col = labels.unsqueeze(1)
    same_class = labels_col == labels_col.T
    diff_class = ~same_class
    eye = torch.eye(len(embeddings), dtype=torch.bool, device=embeddings.device)

    # get hardest pos
    pos_dist = dist.clone()
    pos_dist[~same_class | eye] = 0.0
    hardest_pos, _ = pos_dist.max(dim=1)
    hardest_pos_resizable = hardest_pos.unsqueeze(1)

    # semi hard mask: d(a,p) < d(a,n) < d(a,p) + margin
    semi_hard_mask = diff_class & (dist > hardest_pos_resizable) & (dist < hardest_pos_resizable + margin)

    # calc loss
    if semi_hard_mask.sum() > 0: # for each anchor, pick the easiest negative that satisfies the semi-hard constraint
        masked_neg_dist = dist.clone()
        masked_neg_dist[~semi_hard_mask] = float("inf")
        chosen_neg, _ = masked_neg_dist.min(dim=1)
        
        loss = F.relu(hardest_pos - chosen_neg + margin)
        return loss.mean(), semi_hard_mask.sum().item()
    else: # fallback to batch hard if no semihard triplets exist in the batch
        neg_dist = dist.clone()
        neg_dist[~diff_class] = float("inf")
        hardest_neg, _ = neg_dist.min(dim=1)
        return F.relu(hardest_pos - hardest_neg + margin).mean(), 0

def apply_head_to_split( # load a cached split and run head over it, and save projected embeddings.
    head: MLPHead,
    cache_path: Path,
    out_path: Path,
    batch_size: int,
    device: str,
):
    dataset = EmbeddingDataset(cache_path)
    head.eval()
    all_projected = []

    with torch.inference_mode():
        for backbone_vecs, _ in DataLoader(dataset, batch_size=batch_size):
            backbone_vecs = backbone_vecs.to(device)
            all_projected.append(head(backbone_vecs).cpu().float().numpy())

    orig = np.load(cache_path, allow_pickle=True)
    extra = {}
    if "paths" in orig.files: 
        extra["paths"] = orig["paths"]
    np.savez_compressed(
        out_path,
        embeddings=np.concatenate(all_projected),
        labels=orig["labels"],
        head_stamp=head_stamp(head.state_dict()), # save which head projected the embeddings
        **extra,
    )
    print(f"Saved projected embeddings to {out_path}")


def evaluate_val(
    head: MLPHead,
    train_cache_path: Path,
    val_cache_path: Path,
    batch_size: int,
    device: str,
    knn_k: int = 5,
) -> dict:

    def project(cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
        dataset = EmbeddingDataset(cache_path, verbose=False)
        head.eval()
        all_projected = []
        with torch.inference_mode():
            for backbone_vecs, _ in DataLoader(dataset, batch_size=batch_size):
                backbone_vecs = backbone_vecs.to(device)
                all_projected.append(head(backbone_vecs).cpu().float().numpy())
        raw_labels = np.load(cache_path, allow_pickle=True)["labels"].astype(str)
        return np.concatenate(all_projected), raw_labels

    # proj train and val embeds thru mlp head
    train_emb, train_lbl = project(train_cache_path)
    val_emb, val_lbl = project(val_cache_path)

    return compute_metrics(val_emb, val_lbl,
                           train_embeddings=train_emb, train_labels=train_lbl,
                           knn_k=knn_k) # fit knn on train, pred using val. get f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--extractor", type=str, default=None,
                        help="Override finetune.extractor from config")
    parser.add_argument("--device", default=None,
                        help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--loss", choices=["supcon", "triplet"], default="triplet",
                        help="Loss function to use (default: triplet)")
    parser.add_argument("--apply-to", type=str, default=None,
                        help="Skip training, load saved head and apply to this split"
                             "e.g. --apply-to val")
    parser.add_argument("--train-split", choices=["gt", "val", "test"], default="gt",
                        help="Which split to TRAIN the head on (default: gt).")
    parser.add_argument("--head-tag", type=str, default=None,
                        help="Which head file to load/save. Defaults to the train split "
                             "when training. For --apply-to, set this to load a specific "
                             "head, e.g. --apply-to gt --head-tag val loads the val-trained head.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ft_cfg = cfg.get("finetune", {})
    extractor_name = args.extractor or ft_cfg.get("extractor", "dinov3_convnext_base")
    epochs       = ft_cfg.get("epochs", 50)
    batch_size   = ft_cfg.get("batch_size", 512)
    lr           = ft_cfg.get("lr", 1e-3)
    margin       = ft_cfg.get("margin", 0.5)
    temperature   = ft_cfg.get("temperature", 0.2)
    hidden_dim   = ft_cfg.get("hidden_dim", 512)
    output_dim   = ft_cfg.get("output_dim", 256)
    knn_k        = ft_cfg.get("knn_k", 5)
    save_dir     = Path(ft_cfg.get("save_dir", "results/finetuned"))
    save_dir.mkdir(parents=True, exist_ok=True)
    suffix       = args.loss

    cache_dir = Path(cfg["data"]["cache_dir"])

    group_map = build_group_map(cfg)
    grouped = group_map is not None

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Extractor: {extractor_name}")
    print(f"Loss: {args.loss}")
    if grouped:
        n_groups = len(set(group_map.values()))
        print(f"Labels: {n_groups} groups -> {sorted(set(group_map.values()))}")
    else:
        print(f"Labels: ungrouped fine classes")

    # tag head file by train split so a --train-split val run doesnt overwrite the gt trained head
    head_tag = args.head_tag or args.train_split
    head_suffix = suffix if head_tag == "gt" else f"{suffix}_trainedon_{head_tag}"
    head_path = save_dir / f"{extractor_name}_mlp_head_{head_suffix}.pt"

    # --apply-to: load saved head, apply to a val
    if args.apply_to is not None:
        split = args.apply_to
        print(f"\nApply-to mode: applying {suffix} head to '{split}' split...")

        if not head_path.exists():
            raise FileNotFoundError(
                f"No saved head at {head_path}.\n"
                f"Train first: python scripts/finetune.py --loss {suffix}"
            )

        # load head architecture from saved checkpoint
        ckpt = torch.load(head_path, map_location=device)
        head = MLPHead(
            input_dim=ckpt["input_dim"],
            hidden_dim=ckpt["hidden_dim"],
            output_dim=ckpt["output_dim"],
        ).to(device)
        head.load_state_dict(ckpt["state_dict"])
        print(f"Loaded head from {head_path}")

        # find the backbone cache for this split
        backbone_cache = cache_dir / cache_name(extractor_name, split, grouped)
        if not backbone_cache.exists():
            raise FileNotFoundError(
                f"No backbone cache at {backbone_cache}.\n"
                f"Run: python scripts/run_embeddings.py --split {split}"
            )

        out_path = cache_dir / cache_name(f"{extractor_name}_head_{head_suffix}", split, grouped)
        apply_head_to_split(head, backbone_cache, out_path, batch_size, device)
        print(f"\nAdd '{extractor_name}_head_{head_suffix}' to config.yaml "
              f"then run: python scripts/evaluate.py --split {split}")
        return

    # finetuning, train on --train-split (gt by default)
    train_split = args.train_split
    cache_path = cache_dir / cache_name(extractor_name, train_split, grouped)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No cached embeddings at {cache_path}.\n"
            f"Run: python scripts/run_embeddings.py --split {train_split} first."
        )
    if train_split != "gt":
        print(f"[swap] Training head on '{train_split}' split instead of gt.")

    dataset = EmbeddingDataset(cache_path)
    sampler = make_balanced_sampler(dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=True, 
        sampler=sampler
    )

    head = MLPHead(
        input_dim=dataset.embedding_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\nTraining for {epochs} epochs on {len(dataset)} embeddings...")

    # per epoch eval: validate on a DIFFERENT split than we train on.
    # normally train=gt so we validate on val, but if training on val, validate on gt instead
    eval_split = "val" if train_split != "val" else "gt"
    val_cache = cache_dir / cache_name(extractor_name, eval_split, grouped)
    run_val_eval = val_cache.exists()
    if not run_val_eval:
        print(f"[warn] No {eval_split} cache at {val_cache}, skipping per-epoch eval.\n"
              f"Run: python scripts/run_embeddings.py --split {eval_split}")

    # best checkpoint tracking on val F1, falls back to last epoch if no val cache
    best_val_f1    = -1.0
    best_epoch     = None
    best_state     = None

    # history for training curves
    history: dict[str, list[float]] = {"train_loss": [], "val_f1": [], "val_acc": [],
                                        "val_silhouette": [], "val_db": []}

    for epoch in range(1, epochs + 1):
        head.train()
        epoch_loss = 0.0
        n_batches = 0
        total_active_triplets = 0

        for backbone_vecs, labels in tqdm(loader, desc=f"Epoch {epoch}/{epochs}",
                                          leave=False):
            backbone_vecs = backbone_vecs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            projected = head(backbone_vecs)  

            if args.loss == "triplet":
                loss, active_triplets = batch_semi_hard_triplet_loss(projected, labels, margin=margin)
            else:
                loss = supcon_loss(projected, labels, temperature=temperature) 
                active_triplets=0 # here jic, so it doesnt crash

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            total_active_triplets += active_triplets
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        triplet_msg = f" | Active Triplets: {total_active_triplets}" if args.loss == "triplet" else ""
        print(f"Epoch {epoch:>5}/{epochs}  loss: {avg_loss:.4f}  "
              f"lr: {scheduler.get_last_lr()[0]:.6f}{triplet_msg}")
        
        history["train_loss"].append(avg_loss)

        # per-epoch val evaluation: project train and val through head, fit kNN on train, score on val, same logic as eval scipt
        if run_val_eval:
            val_metrics = evaluate_val(head, cache_path, val_cache,
                                       batch_size, device, knn_k=knn_k)
            val_f1 = val_metrics["f1_macro"]
            val_sil = val_metrics["silhouette"]
            val_db = val_metrics["davies_bouldin"]
            val_acc = val_metrics["knn_accuracy"]
            history["val_f1"].append(val_f1)
            history["val_acc"].append(val_acc)
            history["val_silhouette"].append(val_sil)
            history["val_db"].append(val_db)

            metric_msg = f"val F1: {val_f1:.4f} sil: {val_sil:.4f} db: {val_db:.4f} acc: {val_acc:.4f}"

            # checkpoint best model by val F1
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch  = epoch
                best_state  = {k: v.detach().cpu().clone()
                               for k, v in head.state_dict().items()}
                metric_msg += " ✓ best"
            print(metric_msg)

    # plot curves
    epochs_axis = list(range(1, len(history["train_loss"]) + 1))
    n_plots = 5 if run_val_eval else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    axes[0].plot(epochs_axis, history["train_loss"], label="train loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Training loss: {extractor_name} ({suffix})")
    axes[0].legend()

    if run_val_eval:
        # val F1
        best_ep = int(np.argmax(history["val_f1"])) + 1
        axes[1].plot(epochs_axis, history["val_f1"], color="tab:blue", label="val F1")
        axes[1].axvline(best_ep, color="tab:red", linestyle="--", alpha=0.6,
                        label=f"best (ep {best_ep})")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("F1 (macro)")
        axes[1].set_title("Val F1 (primary)")
        axes[1].legend()

        # val knn acc
        axes[2].plot(epochs_axis, history["val_acc"], color="tab:purple")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("kNN accuracy")
        axes[2].set_title("Val kNN accuracy")

        # silhouette (higher = better)
        axes[3].plot(epochs_axis, history["val_silhouette"], color="tab:orange")
        axes[3].set_xlabel("Epoch")
        axes[3].set_ylabel("Silhouette")
        axes[3].set_title("Val silhouette")

        # dbi (lower = better)
        axes[4].plot(epochs_axis, history["val_db"], color="tab:green")
        axes[4].set_xlabel("Epoch")
        axes[4].set_ylabel("DB index")
        axes[4].set_title("Val Davies-Bouldin")

    fig.tight_layout()
    curves_path = save_dir / f"{extractor_name}_{head_suffix}_curves.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    print(f"\nTraining curves saved to {curves_path}")

    if best_state is not None: # load best weights back into the head before saving
        head.load_state_dict(best_state)
        print(f"Restored best head (epoch {best_epoch}, val F1={best_val_f1:.4f})")

    torch.save({
        "state_dict": head.state_dict(),
        "input_dim": dataset.embedding_dim,
        "hidden_dim": hidden_dim,
        "output_dim": output_dim,
        "extractor": extractor_name,
        "loss": args.loss
    }, head_path)
    print(f"\nHead weights saved to {head_path}")

    # apply head to the training split's cache, save projected cache.
    out_path = cache_dir / cache_name(f"{extractor_name}_head_{head_suffix}", train_split, grouped)
    apply_head_to_split(head, cache_path, out_path, batch_size, device)
    print(f"\nProjected {train_split} (trained on {train_split}) saved.")
    print(f"To project other splits from this head: "
          f"python scripts/finetune.py --apply-to <split> --loss {suffix}")

if __name__ == "__main__":
    main()
