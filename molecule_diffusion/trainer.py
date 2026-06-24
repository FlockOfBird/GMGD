from __future__ import annotations

from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch import optim
from tqdm import tqdm

from .classifier import BBBPClassifier
from .config import TrainingConfig
from .decoder import EmbeddingToSelfiesDecoder
from .diffusion import DiffusionSchedule, LatentDenoiser
from .property_head import LatentPropertyHead


def _move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _run_decoder_epoch(
    model: EmbeddingToSelfiesDecoder,
    dataloader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    grad_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_clean = 0.0
    total_robust = 0.0
    total_token_accuracy = 0.0

    for batch in tqdm(dataloader, desc="decoder", leave=False):
        batch = _move_batch_to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        outputs = model.training_loss(batch["embeddings"], batch["selfies_ids"])
        loss = outputs["loss"]
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        total_loss += loss.item() * batch["embeddings"].size(0)
        total_clean += outputs["clean_loss"].item() * batch["embeddings"].size(0)
        total_robust += outputs["robust_loss"].item() * batch["embeddings"].size(0)
        total_token_accuracy += outputs["token_accuracy"].item() * batch["embeddings"].size(0)

    size = len(dataloader.dataset)
    return {
        "loss": total_loss / size,
        "clean_loss": total_clean / size,
        "robust_loss": total_robust / size,
        "token_accuracy": total_token_accuracy / size,
    }


def train_decoder(
    model: EmbeddingToSelfiesDecoder,
    train_loader,
    val_loader,
    device: torch.device,
    config: TrainingConfig,
) -> dict[str, float]:
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_state = None
    best_val = float("inf")
    history = {}

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_decoder_epoch(model, train_loader, optimizer, device, config.grad_clip_norm)
        with torch.no_grad():
            val_metrics = _run_decoder_epoch(model, val_loader, None, device, config.grad_clip_norm)
        history = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_clean_loss": train_metrics["clean_loss"],
            "train_robust_loss": train_metrics["robust_loss"],
            "train_token_accuracy": train_metrics["token_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_clean_loss": val_metrics["clean_loss"],
            "val_robust_loss": val_metrics["robust_loss"],
            "val_token_accuracy": val_metrics["token_accuracy"],
        }
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def _run_diffusion_epoch(
    model: LatentDenoiser,
    schedule: DiffusionSchedule,
    dataloader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    grad_clip_norm: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0

    for batch in tqdm(dataloader, desc="diffusion", leave=False):
        batch = _move_batch_to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        outputs = model.training_loss(batch["embeddings"], schedule)
        loss = outputs["loss"]
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        total_loss += loss.item() * batch["embeddings"].size(0)

    return total_loss / len(dataloader.dataset)


def train_diffusion(
    model: LatentDenoiser,
    schedule: DiffusionSchedule,
    train_loader,
    val_loader,
    device: torch.device,
    config: TrainingConfig,
) -> dict[str, float]:
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_state = None
    best_val = float("inf")
    history = {}

    for epoch in range(1, config.epochs + 1):
        train_loss = _run_diffusion_epoch(model, schedule, train_loader, optimizer, device, config.grad_clip_norm)
        with torch.no_grad():
            val_loss = _run_diffusion_epoch(model, schedule, val_loader, None, device, config.grad_clip_norm)
        history = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def _run_classifier_epoch(
    model: BBBPClassifier,
    dataloader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    grad_clip_norm: float,
) -> dict[str, float | None]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all = []
    probabilities_all = []

    for batch in tqdm(dataloader, desc="classifier", leave=False):
        batch = _move_batch_to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        outputs = model.loss(batch["embeddings"], batch["labels"])
        loss = outputs["loss"]
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        total_loss += loss.item() * batch["embeddings"].size(0)
        labels_all.extend(batch["labels"].detach().cpu().tolist())
        probabilities_all.extend(outputs["probabilities"].detach().cpu().tolist())

    auc = None
    if len(set(labels_all)) > 1:
        auc = roc_auc_score(labels_all, probabilities_all)

    return {
        "loss": total_loss / len(dataloader.dataset),
        "auc": auc,
    }


def train_classifier(
    model: BBBPClassifier,
    train_loader,
    val_loader,
    device: torch.device,
    config: TrainingConfig,
) -> dict[str, float | None]:
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_state = None
    best_score = float("-inf")
    history = {}

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_classifier_epoch(model, train_loader, optimizer, device, config.grad_clip_norm)
        with torch.no_grad():
            val_metrics = _run_classifier_epoch(model, val_loader, None, device, config.grad_clip_norm)
        score = val_metrics["auc"] if val_metrics["auc"] is not None else -float(val_metrics["loss"])
        history = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_metrics["loss"],
            "val_auc": val_metrics["auc"],
        }
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def _run_latent_head_epoch(
    model: LatentPropertyHead,
    dataloader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    grad_clip_norm: float,
    distill: bool,
) -> dict[str, float | None]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all = []
    probabilities_all = []

    for batch in tqdm(dataloader, desc="latent-head", leave=False):
        batch = _move_batch_to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        if distill:
            outputs = model.distillation_loss(batch["embeddings"], batch["target_probabilities"])
        else:
            outputs = model.supervised_loss(batch["embeddings"], batch["labels"])
        loss = outputs["loss"]
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        total_loss += loss.item() * batch["embeddings"].size(0)
        if "labels" in batch:
            labels_all.extend(batch["labels"].detach().cpu().tolist())
            probabilities_all.extend(outputs["probabilities"].detach().cpu().tolist())

    auc = None
    if labels_all and len(set(labels_all)) > 1:
        auc = roc_auc_score(labels_all, probabilities_all)

    return {
        "loss": total_loss / len(dataloader.dataset),
        "auc": auc,
    }


def train_latent_head(
    model: LatentPropertyHead,
    train_loader,
    val_loader,
    device: torch.device,
    config: TrainingConfig,
    distill: bool,
) -> dict[str, float | None]:
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_state = None
    best_score = float("-inf")
    history = {}

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_latent_head_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config.grad_clip_norm,
            distill,
        )
        with torch.no_grad():
            val_metrics = _run_latent_head_epoch(
                model,
                val_loader,
                None,
                device,
                config.grad_clip_norm,
                distill,
            )
        score = val_metrics["auc"] if val_metrics["auc"] is not None else -float(val_metrics["loss"])
        history = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_metrics["loss"],
            "val_auc": val_metrics["auc"],
        }
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def save_model_checkpoint(path: str | Path, model: torch.nn.Module, metadata: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_checkpoint(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)
