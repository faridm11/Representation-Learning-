from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn


@dataclass
class MiningStats:
    anchors_used: int = 0
    easy_negatives: int = 0
    hard_negatives: int = 0
    semi_hard_chosen: int = 0

    def as_dict(self) -> Dict[str, float]:
        total_neg = self.easy_negatives + self.hard_negatives
        return {
            "anchors_used": float(self.anchors_used),
            "easy_neg_ratio": float(self.easy_negatives / max(1, total_neg)),
            "hard_neg_ratio": float(self.hard_negatives / max(1, total_neg)),
            "semi_hard_ratio": float(self.semi_hard_chosen / max(1, self.anchors_used)),
        }


class SemiHardTripletLoss(nn.Module):
    """Triplet loss with in-batch semi-hard mining and easy/hard negative routing."""

    def __init__(self, margin: float = 0.2, hard_negative_ratio: float = 0.7):
        super().__init__()
        if not 0.0 <= hard_negative_ratio <= 1.0:
            raise ValueError("hard_negative_ratio must be in [0, 1]")
        self.margin = margin
        self.hard_negative_ratio = hard_negative_ratio

    def _select_negative(
        self,
        dists: torch.Tensor,
        anchor_idx: int,
        positive_dist: torch.Tensor,
        labels: torch.Tensor,
        species_ids: torch.Tensor,
        stats: MiningStats,
    ) -> Tuple[torch.Tensor | None, bool]:
        same_class = labels == labels[anchor_idx]
        same_species = species_ids == species_ids[anchor_idx]

        hard_mask = (~same_class) & same_species
        easy_mask = ~same_species

        use_hard = torch.rand(1, device=dists.device).item() < self.hard_negative_ratio
        candidates_mask = hard_mask if use_hard else easy_mask

        if candidates_mask.sum() == 0:
            candidates_mask = easy_mask if use_hard else hard_mask
            use_hard = not use_hard

        if candidates_mask.sum() == 0:
            return None, False

        if use_hard:
            stats.hard_negatives += 1
        else:
            stats.easy_negatives += 1

        candidate_indices = torch.where(candidates_mask)[0]
        candidate_dists = dists[anchor_idx, candidate_indices]

        semi_hard_mask = (candidate_dists > positive_dist) & (
            candidate_dists < (positive_dist + self.margin)
        )
        if semi_hard_mask.any():
            stats.semi_hard_chosen += 1
            semi_hard_indices = candidate_indices[semi_hard_mask]
            pick = torch.randint(0, len(semi_hard_indices), size=(1,), device=dists.device)
            return dists[anchor_idx, semi_hard_indices[pick].item()], True

        # Fallback: use the closest available negative from chosen pool.
        closest_idx = torch.argmin(candidate_dists)
        return candidate_dists[closest_idx], False

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        species_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if embeddings.ndim != 2:
            raise ValueError("embeddings must have shape [batch, dim]")

        dists = torch.cdist(embeddings, embeddings, p=2)
        batch_size = embeddings.shape[0]
        losses = []
        stats = MiningStats()

        for anchor_idx in range(batch_size):
            pos_mask = labels == labels[anchor_idx]
            pos_mask[anchor_idx] = False

            if pos_mask.sum() == 0:
                continue

            pos_indices = torch.where(pos_mask)[0]
            pos_dists = dists[anchor_idx, pos_indices]
            hardest_pos = torch.max(pos_dists)

            negative_dist, _ = self._select_negative(
                dists=dists,
                anchor_idx=anchor_idx,
                positive_dist=hardest_pos,
                labels=labels,
                species_ids=species_ids,
                stats=stats,
            )
            if negative_dist is None:
                continue

            losses.append(torch.relu(hardest_pos - negative_dist + self.margin))
            stats.anchors_used += 1

        if not losses:
            zero = embeddings.new_tensor(0.0, requires_grad=True)
            return zero, stats.as_dict()

        loss = torch.stack(losses).mean()
        return loss, stats.as_dict()
