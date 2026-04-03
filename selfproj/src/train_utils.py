from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .dataset import OxfordPetDataset
from .metadata import PetSample


@dataclass
class TrainConfig:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4


def build_transforms(image_size: int = 224) -> Dict[str, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return {"train": train_tf, "eval": eval_tf}


def build_dataloaders(
    train_samples: List[PetSample],
    val_samples: List[PetSample],
    test_samples: List[PetSample],
    config: TrainConfig,
    device: torch.device | None = None,
) -> Dict[str, DataLoader]:
    tfs = build_transforms(config.image_size)

    if device is None:
        pin_memory = False
    else:
        pin_memory = device.type == "cuda"

    train_ds = OxfordPetDataset(train_samples, transform=tfs["train"])
    val_ds = OxfordPetDataset(val_samples, transform=tfs["eval"])
    test_ds = OxfordPetDataset(test_samples, transform=tfs["eval"])

    return {
        "train": DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
    }


@torch.no_grad()
def collect_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    all_embeddings: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_species: List[np.ndarray] = []

    for batch in loader:
        images = batch["image"].to(device)
        embeddings = model(images)

        all_embeddings.append(embeddings.cpu().numpy())
        all_labels.append(batch["class_id"].cpu().numpy())
        all_species.append(batch["species_id"].cpu().numpy())

    return {
        "embeddings": np.concatenate(all_embeddings, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "species": np.concatenate(all_species, axis=0),
    }


def recall_at_k(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[int, float]:
    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, -np.inf)

    max_k = max(ks)
    topk_idx = np.argpartition(-sim, kth=max_k - 1, axis=1)[:, :max_k]

    recalls: Dict[int, float] = {}
    for k in ks:
        hits = 0
        for i in range(len(labels)):
            nbr_idx = topk_idx[i]
            # Fully sort only for the K items we need.
            ordered = nbr_idx[np.argsort(-sim[i, nbr_idx])][:k]
            if np.any(labels[ordered] == labels[i]):
                hits += 1
        recalls[k] = hits / len(labels)
    return recalls


def recall_at_k_by_species(
    embeddings: np.ndarray,
    labels: np.ndarray,
    species_ids: np.ndarray,
    ks: Iterable[int] = (1, 5, 10),
) -> Dict[int, Dict[int, float]]:
    out: Dict[int, Dict[int, float]] = defaultdict(dict)
    for species in np.unique(species_ids):
        idx = np.where(species_ids == species)[0]
        species_recalls = recall_at_k(embeddings[idx], labels[idx], ks=tuple(ks))
        out[int(species)] = species_recalls
    return dict(out)
