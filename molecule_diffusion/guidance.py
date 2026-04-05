from __future__ import annotations

import torch

from .property_head import LatentPropertyHead


def guidance_strength(
    step: int,
    total_steps: int,
    guidance_max: float,
    guidance_gamma: float,
) -> float:
    progress = 1.0 - (step / max(total_steps - 1, 1))
    return guidance_max * (progress**guidance_gamma)


def latent_guidance_gradient(
    latents: torch.Tensor,
    property_head: LatentPropertyHead,
) -> torch.Tensor:
    with torch.enable_grad():
        differentiable_latents = latents.detach().requires_grad_(True)
        logits = property_head(differentiable_latents)["logits"]
        score = logits.mean()
        gradient = torch.autograd.grad(score, differentiable_latents)[0]
    return gradient.detach()
