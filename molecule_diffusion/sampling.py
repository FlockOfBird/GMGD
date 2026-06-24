from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerBase

from .classifier import BBBPClassifier
from .config import DataConfig
from .decoder import EmbeddingToSelfiesDecoder
from .diffusion import DiffusionSchedule, LatentDenoiser, extract
from .encoder import PretrainedChemBERTaEncoder
from .evaluation import score_smiles
from .guidance import guidance_strength, latent_guidance_gradient
from .property_head import LatentPropertyHead
from .tokenizer import selfies_to_smiles
from .validation import validate_smiles


def reverse_diffusion_step(
    latents: torch.Tensor,
    step: int,
    denoiser: LatentDenoiser,
    schedule: DiffusionSchedule,
    property_head: LatentPropertyHead | None = None,
    guidance_max: float = 0.0,
    guidance_gamma: float = 1.0,
) -> torch.Tensor:
    batch_size = latents.size(0)
    timesteps = torch.full((batch_size,), step, dtype=torch.long, device=latents.device)

    with torch.no_grad():
        predicted_noise = denoiser(latents, timesteps)
        alpha = extract(schedule.alphas, timesteps, latents.shape)
        alpha_bar = extract(schedule.alphas_cumprod, timesteps, latents.shape)
        beta = extract(schedule.betas, timesteps, latents.shape)
        mean = (latents - (beta / (1.0 - alpha_bar).sqrt()) * predicted_noise) / alpha.sqrt()

    if property_head is not None and guidance_max > 0.0:
        scale = guidance_strength(step, schedule.num_steps, guidance_max, guidance_gamma)
        if scale > 0.0:
            gradient = latent_guidance_gradient(latents, property_head)
            mean = mean + scale * gradient

    if step == 0:
        return mean

    with torch.no_grad():
        variance = extract(schedule.posterior_variance, timesteps, latents.shape)
        noise = torch.randn_like(latents)
        return mean + variance.sqrt() * noise


def _rerank_candidates(
    candidate_token_ids: torch.Tensor,
    decoder: EmbeddingToSelfiesDecoder,
    chemberta_tokenizer: PreTrainedTokenizerBase,
    chemberta_encoder: PretrainedChemBERTaEncoder,
    classifier: BBBPClassifier,
    data_config: DataConfig,
    device: torch.device,
    use_bbbp_reranking: bool = True,
) -> list[dict[str, object]]:
    grouped_candidates: list[list[dict]] = []

    for candidate_group in candidate_token_ids.cpu().tolist():
        parsed_group = []
        for token_ids in candidate_group:
            selfies_text = decoder.vocabulary.decode(token_ids)
            smiles = selfies_to_smiles(selfies_text)
            validation = validate_smiles(smiles)
            parsed_group.append(
                {
                    "selfies": selfies_text,
                    "smiles": validation.canonical_smiles if validation.canonical_smiles else smiles,
                    "validation": validation,
                    "score": float("-inf"),
                }
            )
        grouped_candidates.append(parsed_group)

    if use_bbbp_reranking:
        valid_smiles = [
            candidate["smiles"]
            for group in grouped_candidates
            for candidate in group
            if candidate["validation"].is_valid and candidate["smiles"] is not None
        ]

        if valid_smiles:
            scores = score_smiles(
                valid_smiles,
                chemberta_tokenizer,
                chemberta_encoder,
                classifier,
                data_config,
                device,
            )
            score_iter = iter(scores)
            for group in grouped_candidates:
                for candidate in group:
                    if candidate["validation"].is_valid and candidate["smiles"] is not None:
                        candidate["score"] = next(score_iter)

    selected_records: list[dict[str, object]] = []
    for group in grouped_candidates:
        best = max(
            group,
            key=lambda candidate: (
                int(candidate["validation"].parse_success),
                int(candidate["validation"].sanitization_success),
                int(candidate["validation"].chemistry_consistency_success),
                candidate["score"],
            ),
        )
        selected_records.append(
            {
                "SMILES": best["smiles"] or "",
                "SELFIES": best["selfies"],
                "rdkit_valid": bool(best["validation"].is_valid),
            }
        )
    return selected_records


@torch.no_grad()
def sample_smiles(
    denoiser: LatentDenoiser,
    schedule: DiffusionSchedule,
    decoder: EmbeddingToSelfiesDecoder,
    num_samples: int,
    batch_size: int,
    chemberta_tokenizer: PreTrainedTokenizerBase,
    chemberta_encoder: PretrainedChemBERTaEncoder,
    classifier: BBBPClassifier,
    data_config: DataConfig,
    property_head: LatentPropertyHead | None = None,
    guidance_max: float = 0.0,
    guidance_gamma: float = 1.0,
    num_candidates_per_latent: int = 8,
    use_bbbp_reranking: bool = True,
    temperature: float = 1.0,
    device: torch.device | None = None,
) -> list[dict[str, object]]:
    if device is None:
        device = next(denoiser.parameters()).device

    samples: list[dict[str, object]] = []
    denoiser.eval()
    decoder.eval()
    chemberta_encoder.eval()
    classifier.eval()
    if property_head is not None:
        property_head.eval()

    while len(samples) < num_samples:
        current_batch_size = min(batch_size, num_samples - len(samples))
        latents = torch.randn(current_batch_size, denoiser.config.latent_dim, device=device)
        for step in reversed(range(schedule.num_steps)):
            latents = reverse_diffusion_step(
                latents=latents,
                step=step,
                denoiser=denoiser,
                schedule=schedule,
                property_head=property_head,
                guidance_max=guidance_max,
                guidance_gamma=guidance_gamma,
            )

        candidate_token_ids = decoder.generate_token_ids(
            latents,
            num_candidates_per_latent=num_candidates_per_latent,
            temperature=temperature,
            do_sample=num_candidates_per_latent > 1,
        )
        samples.extend(
            _rerank_candidates(
                candidate_token_ids=candidate_token_ids,
                decoder=decoder,
                chemberta_tokenizer=chemberta_tokenizer,
                chemberta_encoder=chemberta_encoder,
                classifier=classifier,
                data_config=data_config,
                device=device,
                use_bbbp_reranking=use_bbbp_reranking,
            )
        )

    return samples
