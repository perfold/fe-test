"""
finetunes a small classifier head added to DINOv3_ConvNeXt_base (backbone frozen) with triplet loss
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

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
    def __init__(self, cache_path: Path):
        data = np.load(cache_path, allow_pickle=True)
        self.embeddings = torch.from_numpy(data["embeddings"].astype(np.float32))
        raw_labels = data["labels"].astype(str)

        # encode string labels to int ids
        self.classes = sorted(set(raw_labels.tolist()))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.labels = torch.tensor(
            [self.class_to_idx[l] for l in raw_labels], dtype=torch.long
        )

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

def batch_hard_triplet_loss( # triplet loss, pulls chips of the same classes together
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:

    dist = torch.cdist(embeddings, embeddings, p=2)

    labels_col = labels.unsqueeze(1)
    same_class = labels_col == labels_col.T
    diff_class = ~same_class
    eye = torch.eye(len(embeddings), dtype=torch.bool, device=embeddings.device)

    pos_dist = dist.clone()
    pos_dist[~same_class | eye] = 0.0
    hardest_pos, _ = pos_dist.max(dim=1) # chip with same class that's furthest away

    neg_dist = dist.clone()
    neg_dist[~diff_class] = float("inf")
    hardest_neg, _ = neg_dist.min(dim=1) # chip with diff class thats closest 

    loss = F.relu(hardest_pos - hardest_neg + margin)
    return loss.mean()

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
    np.savez_compressed(
        out_path,
        embeddings=np.concatenate(all_projected),
        labels=orig["labels"],
        paths=orig["paths"],
    )
    print(f"Saved projected embeddings to {out_path}")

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
    save_dir     = Path(ft_cfg.get("save_dir", "results/finetuned"))
    save_dir.mkdir(parents=True, exist_ok=True)
    suffix       = args.loss

    cache_dir = Path(cfg["data"]["cache_dir"])

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Extractor: {extractor_name}")
    print(f"Loss: {args.loss}")

    head_path = save_dir / f"{extractor_name}_mlp_head_{suffix}.pt"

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
        backbone_cache = cache_dir / f"{extractor_name}_{split}.npz"
        if not backbone_cache.exists():
            raise FileNotFoundError(
                f"No backbone cache at {backbone_cache}.\n"
                f"Run: python scripts/run_embeddings.py --split {split}"
            )

        out_path = cache_dir / f"{extractor_name}_head_{suffix}_{split}.npz"
        apply_head_to_split(head, backbone_cache, out_path, batch_size, device)
        print(f"\nAdd '{extractor_name}_head_{suffix}_{split}' to config.yaml "
              f"then run: python scripts/evaluate.py --split {split}")
        return

    # finetuning
    cache_path = cache_dir / f"{extractor_name}_gt.npz"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No cached embeddings at {cache_path}.\n"
            f"Run: python scripts/run_embeddings.py first."
        )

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

    for epoch in range(1, epochs + 1):
        head.train()
        epoch_loss = 0.0
        n_batches = 0

        for backbone_vecs, labels in tqdm(loader, desc=f"Epoch {epoch}/{epochs}",
                                          leave=False):
            backbone_vecs = backbone_vecs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            projected = head(backbone_vecs)  

            if args.loss == "triplet":
                loss = batch_hard_triplet_loss(projected, labels, margin=margin)
            else:
                loss = supcon_loss(projected, labels, temperature=temperature) 

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        print(f"Epoch {epoch:>5}/{epochs}  loss: {avg_loss:.4f}  "
              f"lr: {scheduler.get_last_lr()[0]:.6f}")

    torch.save({
        "state_dict": head.state_dict(),
        "input_dim": dataset.embedding_dim,
        "hidden_dim": hidden_dim,
        "output_dim": output_dim,
        "extractor": extractor_name,
        "loss": args.loss
    }, head_path)
    print(f"\nHead weights saved to {head_path}")

    # apply head to all cached embeddings, save new cache
    out_path = cache_dir / f"{extractor_name}_head_{suffix}_gt.npz"
    apply_head_to_split(head, cache_path, out_path, batch_size, device)
    print(f"\nEnable '{extractor_name}_head_{suffix}' in config.yaml then run:")
    print(f"  python scripts/evaluate.py")

if __name__ == "__main__":
    main()
