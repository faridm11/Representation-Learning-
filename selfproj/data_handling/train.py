from __future__ import annotations

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch import optim
from tqdm.auto import tqdm

from data_handling.losses import SemiHardTripletLoss
from data_handling.metadata import build_oxford_pet_splits
from data_handling.model import EfficientNetEmbeddingModel
from data_handling.train_utils import (
    TrainConfig,
    build_dataloaders,
    collect_embeddings,
    recall_at_k,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train triplet representation model on Oxford-IIIT Pet")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--hard-negative-ratio", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device()

    num_workers = args.num_workers if device.type == "cuda" else 0
    config = TrainConfig(image_size=224, batch_size=args.batch_size, num_workers=num_workers)

    splits = build_oxford_pet_splits(
        data_root=args.data_root,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print("Split sizes:", {k: len(v) for k, v in splits.items()})
    print("Device:", device)

    loaders = build_dataloaders(
        train_samples=splits["train"],
        val_samples=splits["val"],
        test_samples=splits["test"],
        config=config,
        device=device,
    )

    model = EfficientNetEmbeddingModel(embedding_dim=args.embedding_dim, pretrained=True).to(device)
    criterion = SemiHardTripletLoss(margin=args.margin, hard_negative_ratio=args.hard_negative_ratio)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_r1 = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_easy_ratio = 0.0
        running_hard_ratio = 0.0
        used_steps = 0

        train_bar = tqdm(loaders["train"], desc=f"Epoch {epoch:02d}/{args.epochs}", leave=False)
        for batch in train_bar:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["class_id"].to(device, non_blocking=True)
            species = batch["species_id"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            embeddings = model(images)
            loss, mining_stats = criterion(embeddings, labels, species)

            if torch.isnan(loss) or (loss.detach().item() == 0.0 and mining_stats["anchors_used"] == 0):
                continue

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_easy_ratio += mining_stats["easy_neg_ratio"]
            running_hard_ratio += mining_stats["hard_neg_ratio"]
            used_steps += 1

            train_bar.set_postfix(loss=f"{running_loss / max(1, used_steps):.4f}")

        train_loss = running_loss / max(1, used_steps)
        easy_ratio = running_easy_ratio / max(1, used_steps)
        hard_ratio = running_hard_ratio / max(1, used_steps)

        val_pack = collect_embeddings(model, loaders["val"], device)
        val_recall = recall_at_k(val_pack["embeddings"], val_pack["labels"], ks=(1, 5, 10))

        if val_recall[1] > best_val_r1:
            best_val_r1 = val_recall[1]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d} | loss={train_loss:.4f} | "
            f"R@1={val_recall[1]:.4f} R@5={val_recall[5]:.4f} R@10={val_recall[10]:.4f} | "
            f"neg_mix easy/hard={easy_ratio:.2f}/{hard_ratio:.2f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_pack = collect_embeddings(model, loaders["test"], device)
    test_recall = recall_at_k(test_pack["embeddings"], test_pack["labels"], ks=(1, 5, 10))
    print("Final Test Recall@K:", test_recall)


if __name__ == "__main__":
    main()
