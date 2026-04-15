from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class DataConfig:
    dataset_path: str = "data/bbbp_properties.csv"
    smiles_column: str = "SMILES"
    label_column: str | None = "Class"
    max_length: int = 160
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    split_strategy: str = "scaffold"
    canonicalize_smiles: bool = True
    drop_invalid_smiles: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EncoderConfig:
    model_name: str = "DeepChem/ChemBERTa-100M-MLM"
    pooling: str = "mean"
    freeze_encoder: bool = True
    local_files_only: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DecoderConfig:
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dim_feedforward: int = 2048
    dropout: float = 0.1
    memory_tokens: int = 4
    label_smoothing: float = 0.0
    latent_noise_std: float = 0.1
    robust_loss_weight: float = 0.5
    max_decode_length: int = 160

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DiffusionConfig:
    latent_dim: int = 384
    hidden_dim: int = 768
    time_embedding_dim: int = 256
    num_steps: int = 500
    beta_schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    num_residual_layers: int = 4
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClassifierConfig:
    hidden_dim: int = 256
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LatentHeadConfig:
    hidden_dim: int = 256
    dropout: float = 0.1
    distill_from_classifier: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainingConfig:
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    device: str = "cuda"
    artifact_dir: str = "artifacts"
    checkpoint_dir: str = "artifacts/checkpoints"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SamplingConfig:
    num_samples: int = 64
    batch_size: int = 16
    guidance_max: float = 1.0
    guidance_gamma: float = 1.0
    num_candidates_per_latent: int = 8
    classifier_threshold: float = 0.5
    strict_threshold: float = 0.8
    temperature: float = 1.0
    output_path: str = "artifacts/samples.csv"

    def to_dict(self) -> dict:
        return asdict(self)
