from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import DiffusionConfig


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) * torch.arange(
        half_dim,
        device=timesteps.device,
        dtype=torch.float32,
    ) / max(half_dim - 1, 1)
    embeddings = timesteps.float().unsqueeze(1) * torch.exp(exponent).unsqueeze(0)
    embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=1)
    if dim % 2 == 1:
        embeddings = F.pad(embeddings, (0, 1))
    return embeddings


def extract(values: torch.Tensor, timesteps: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    batch = timesteps.size(0)
    selected = values.gather(0, timesteps)
    return selected.view(batch, *([1] * (len(target_shape) - 1)))


class DiffusionSchedule(nn.Module):
    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        if config.beta_schedule == "linear":
            betas = torch.linspace(config.beta_start, config.beta_end, config.num_steps)
        else:
            raise ValueError(f"Unsupported beta schedule: {config.beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(1e-8))
        self.num_steps = config.num_steps

    def q_sample(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(latents)
        alpha_bar = extract(self.alphas_cumprod, timesteps, latents.shape)
        noisy = alpha_bar.sqrt() * latents + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.norm(inputs + self.block(inputs))


class LatentDenoiser(nn.Module):
    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.config = config
        self.time_mlp = nn.Sequential(
            nn.Linear(config.time_embedding_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.input_projection = nn.Linear(config.latent_dim + config.hidden_dim, config.hidden_dim)
        self.residual_layers = nn.ModuleList(
            [ResidualBlock(config.hidden_dim, config.dropout) for _ in range(config.num_residual_layers)]
        )
        self.output_projection = nn.Linear(config.hidden_dim, config.latent_dim)

    def forward(self, noisy_latents: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time_features = timestep_embedding(timesteps, self.config.time_embedding_dim)
        time_features = self.time_mlp(time_features)
        hidden = self.input_projection(torch.cat([noisy_latents, time_features], dim=-1))
        for block in self.residual_layers:
            hidden = block(hidden)
        return self.output_projection(hidden)

    def training_loss(
        self,
        clean_latents: torch.Tensor,
        schedule: DiffusionSchedule,
    ) -> dict[str, torch.Tensor]:
        batch_size = clean_latents.size(0)
        timesteps = torch.randint(
            low=0,
            high=schedule.num_steps,
            size=(batch_size,),
            device=clean_latents.device,
            dtype=torch.long,
        )
        noisy_latents, noise = schedule.q_sample(clean_latents, timesteps)
        predicted_noise = self(noisy_latents, timesteps)
        loss = F.mse_loss(predicted_noise, noise)
        return {"loss": loss, "timesteps": timesteps}
