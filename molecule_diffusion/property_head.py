from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import LatentHeadConfig


class LatentPropertyHead(nn.Module):
    def __init__(self, latent_dim: int, config: LatentHeadConfig) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.config = config
        self.model = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.model(latents).squeeze(-1)
        probabilities = torch.sigmoid(logits)
        return {
            "logits": logits,
            "probabilities": probabilities,
        }

    def supervised_loss(self, latents: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self(latents)
        loss = F.binary_cross_entropy_with_logits(outputs["logits"], labels)
        return {
            "loss": loss,
            "probabilities": outputs["probabilities"],
            "logits": outputs["logits"],
        }

    def distillation_loss(
        self,
        latents: torch.Tensor,
        target_probabilities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self(latents)
        loss = F.mse_loss(outputs["probabilities"], target_probabilities)
        return {
            "loss": loss,
            "probabilities": outputs["probabilities"],
            "logits": outputs["logits"],
        }
