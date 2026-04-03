from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class EfficientNetEmbeddingModel(nn.Module):
    """EfficientNet-B0 backbone with projection head for embedding learning."""

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features

        backbone.classifier = nn.Identity()

        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        embeddings = self.projection(features)
        return F.normalize(embeddings, p=2, dim=1)
