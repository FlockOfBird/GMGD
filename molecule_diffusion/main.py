from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .classifier import BBBPClassifier
from .config import (
    ClassifierConfig,
    DataConfig,
    DecoderConfig,
    DiffusionConfig,
    EncoderConfig,
    LatentHeadConfig,
    SamplingConfig,
    TrainingConfig,
)
from .data import build_data_bundle, create_tensor_loader
from .decoder import EmbeddingToSelfiesDecoder
from .diffusion import DiffusionSchedule, LatentDenoiser
from .encoder import PretrainedChemBERTaEncoder, encode_splits
from .evaluation import generation_metrics
from .property_head import LatentPropertyHead
from .sampling import sample_smiles
from .tokenizer import (
    SelfiesVocabulary,
    encode_selfies_batch,
    load_chemberta_tokenizer,
    smiles_to_selfies,
)
from .trainer import (
    load_checkpoint,
    save_model_checkpoint,
    train_classifier,
    train_decoder,
    train_diffusion,
    train_latent_head,
)
from .utils import ensure_dir, resolve_device, save_json, set_seed


def artifact_paths(artifact_dir: str) -> dict[str, Path]:
    root = Path(artifact_dir)
    checkpoints = root / "checkpoints"
    return {
        "root": root,
        "checkpoints": checkpoints,
        "config": root / "run_config.json",
        "embedding_cache": root / "embedding_cache.pt",
        "generative_embedding_cache": root / "generative_embedding_cache.pt",
        "decoder": checkpoints / "decoder.pt",
        "diffusion": checkpoints / "diffusion.pt",
        "classifier": checkpoints / "classifier.pt",
        "latent_head": checkpoints / "latent_head.pt",
        "samples": root / "samples.csv",
        "metrics": root / "metrics.json",
    }


def write_metrics(paths: dict[str, Path], section: str, payload: dict) -> None:
    existing = {}
    if paths["metrics"].exists():
        try:
            existing = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[section] = payload
    save_json(paths["metrics"], existing)


def make_configs(
    args,
) -> tuple[DataConfig, EncoderConfig, DecoderConfig, DiffusionConfig, ClassifierConfig, LatentHeadConfig, TrainingConfig]:
    data_config = DataConfig(
        dataset_path=args.dataset_path,
        max_length=args.max_length,
        batch_size=args.batch_size,
        seed=args.seed,
        split_strategy=args.split_strategy,
        canonicalize_smiles=not args.disable_canonicalize,
    )
    encoder_config = EncoderConfig(
        model_name=args.encoder_name,
        pooling=args.pooling,
        freeze_encoder=not args.unfreeze_encoder,
        local_files_only=args.local_files_only,
    )
    decoder_config = DecoderConfig(
        d_model=args.decoder_d_model,
        num_layers=args.decoder_layers,
        num_heads=args.decoder_heads,
        dim_feedforward=args.decoder_ffn_dim,
        dropout=args.decoder_dropout,
        memory_tokens=args.decoder_memory_tokens,
        latent_noise_std=args.decoder_latent_noise_std,
        robust_loss_weight=args.decoder_robust_loss_weight,
        max_decode_length=args.max_length,
    )
    diffusion_config = DiffusionConfig(
        latent_dim=args.latent_dim,
        hidden_dim=args.diffusion_hidden_dim,
        time_embedding_dim=args.time_embedding_dim,
        num_steps=args.diffusion_steps,
        beta_schedule=args.beta_schedule,
        num_residual_layers=args.diffusion_layers,
        dropout=args.diffusion_dropout,
    )
    classifier_config = ClassifierConfig(
        hidden_dim=args.classifier_hidden_dim,
        dropout=args.classifier_dropout,
    )
    latent_head_config = LatentHeadConfig(
        hidden_dim=args.latent_head_hidden_dim,
        dropout=args.latent_head_dropout,
        distill_from_classifier=args.distill_latent_head,
    )
    training_config = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        device=args.device,
        artifact_dir=args.artifact_dir,
        checkpoint_dir=str(Path(args.artifact_dir) / "checkpoints"),
    )
    return (
        data_config,
        encoder_config,
        decoder_config,
        diffusion_config,
        classifier_config,
        latent_head_config,
        training_config,
    )


def make_generative_data_config(args) -> DataConfig:
    return DataConfig(
        dataset_path=args.generative_dataset_path,
        smiles_column=args.generative_smiles_column,
        label_column=None,
        max_length=args.max_length,
        batch_size=args.batch_size,
        seed=args.seed,
        split_strategy=args.generative_split_strategy,
        canonicalize_smiles=not args.disable_canonicalize,
    )


def save_run_config(paths: dict[str, Path], payload: dict) -> None:
    ensure_dir(paths["root"])
    ensure_dir(paths["checkpoints"])
    save_json(paths["config"], payload)


def prepare_embeddings(cache_path: Path, data_config: DataConfig, encoder_config: EncoderConfig, device: torch.device) -> dict:
    if cache_path.exists():
        cached_payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached_payload.get("decoder_target") == "SELFIES"
            and "selfies_vocabulary" in cached_payload
            and all("selfies_ids" in split_payload for split_payload in cached_payload.get("splits", {}).values())
            and cached_payload.get("data_config") == data_config.to_dict()
            and cached_payload.get("encoder_config") == encoder_config.to_dict()
        ):
            return cached_payload

    splits = build_data_bundle(data_config)
    split_frames = {}
    for split_name in ["train", "val", "test"]:
        frame = getattr(splits, split_name).copy()
        frame["SELFIES"] = frame[data_config.smiles_column].map(smiles_to_selfies)
        frame = frame.dropna(subset=["SELFIES"]).reset_index(drop=True)
        split_frames[split_name] = frame

    selfies_vocabulary = SelfiesVocabulary.build(
        split_frames["train"]["SELFIES"].astype(str).tolist(),
        max_length=data_config.max_length,
    )

    splits.train = split_frames["train"]
    splits.val = split_frames["val"]
    splits.test = split_frames["test"]
    tokenizer = load_chemberta_tokenizer(encoder_config)
    encoder = PretrainedChemBERTaEncoder(encoder_config).to(device)
    encoded_splits = encode_splits(splits, tokenizer, encoder, data_config, device)
    latent_dim = encoder.latent_dim
    payload = {
        "encoder_config": encoder_config.to_dict(),
        "data_config": data_config.to_dict(),
        "latent_dim": latent_dim,
        "decoder_target": "SELFIES",
        "selfies_vocabulary": {
            "tokens": selfies_vocabulary.ordered_tokens,
            "max_length": selfies_vocabulary.max_length,
        },
        "splits": {
            name: (
                {
                    "smiles": split.smiles,
                    "selfies": split_frames[name]["SELFIES"].astype(str).tolist(),
                    "input_ids": split.input_ids,
                    "attention_mask": split.attention_mask,
                    "embeddings": split.embeddings,
                    "selfies_ids": encode_selfies_batch(
                        split_frames[name]["SELFIES"].astype(str).tolist(),
                        selfies_vocabulary,
                    ),
                }
                | ({"labels": split.labels} if split.labels is not None else {})
            )
            for name, split in encoded_splits.items()
        },
    }
    torch.save(payload, cache_path)
    return payload


def prepare_property_embeddings(
    paths: dict[str, Path],
    data_config: DataConfig,
    encoder_config: EncoderConfig,
    device: torch.device,
) -> dict:
    ensure_dir(paths["root"])
    ensure_dir(paths["checkpoints"])
    return prepare_embeddings(paths["embedding_cache"], data_config, encoder_config, device)


def prepare_generative_embeddings(
    paths: dict[str, Path],
    generative_data_config: DataConfig,
    encoder_config: EncoderConfig,
    device: torch.device,
) -> dict:
    ensure_dir(paths["root"])
    ensure_dir(paths["checkpoints"])
    return prepare_embeddings(paths["generative_embedding_cache"], generative_data_config, encoder_config, device)


def instantiate_decoder(checkpoint_path: Path, device: torch.device) -> EmbeddingToSelfiesDecoder:
    checkpoint = load_checkpoint(checkpoint_path)
    metadata = checkpoint["metadata"]
    vocabulary = SelfiesVocabulary.from_tokens(
        metadata["vocabulary_tokens"],
        max_length=metadata["max_decode_length"],
    )
    model = EmbeddingToSelfiesDecoder(
        latent_dim=metadata["latent_dim"],
        vocabulary=vocabulary,
        config=DecoderConfig(**metadata["model_config"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def instantiate_diffusion(checkpoint_path: Path, device: torch.device) -> tuple[LatentDenoiser, DiffusionSchedule]:
    checkpoint = load_checkpoint(checkpoint_path)
    metadata = checkpoint["metadata"]
    config = DiffusionConfig(**metadata["model_config"])
    model = LatentDenoiser(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    schedule = DiffusionSchedule(config).to(device)
    return model, schedule


def instantiate_classifier(checkpoint_path: Path, device: torch.device) -> BBBPClassifier:
    checkpoint = load_checkpoint(checkpoint_path)
    metadata = checkpoint["metadata"]
    model = BBBPClassifier(
        latent_dim=metadata["latent_dim"],
        config=ClassifierConfig(**metadata["model_config"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def instantiate_latent_head(checkpoint_path: Path, device: torch.device) -> LatentPropertyHead:
    checkpoint = load_checkpoint(checkpoint_path)
    metadata = checkpoint["metadata"]
    model = LatentPropertyHead(
        latent_dim=metadata["latent_dim"],
        config=LatentHeadConfig(**metadata["model_config"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def split_payload_to_loader(split_payload: dict, batch_size: int, shuffle: bool, num_workers: int = 0):
    return create_tensor_loader(split_payload, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def command_prepare_embeddings(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del decoder_config, diffusion_config, classifier_config, latent_head_config
    generative_data_config = make_generative_data_config(args)
    device = resolve_device(training_config.device)
    set_seed(data_config.seed)
    paths = artifact_paths(training_config.artifact_dir)
    property_payload = prepare_property_embeddings(paths, data_config, encoder_config, device)
    generative_payload = prepare_generative_embeddings(paths, generative_data_config, encoder_config, device)
    save_run_config(
        paths,
        {
            "property_data_config": data_config.to_dict(),
            "generative_data_config": generative_data_config.to_dict(),
            "encoder_config": encoder_config.to_dict(),
            "training_config": training_config.to_dict(),
            "latent_dim": generative_payload["latent_dim"],
            "decoder_target": generative_payload["decoder_target"],
        },
    )


def command_train_decoder(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del data_config, diffusion_config, classifier_config, latent_head_config
    generative_data_config = make_generative_data_config(args)
    device = resolve_device(training_config.device)
    set_seed(generative_data_config.seed)
    paths = artifact_paths(training_config.artifact_dir)
    payload = prepare_generative_embeddings(paths, generative_data_config, encoder_config, device)
    latent_dim = int(payload["latent_dim"])
    train_loader = split_payload_to_loader(
        payload["splits"]["train"],
        generative_data_config.batch_size,
        True,
        generative_data_config.num_workers,
    )
    val_loader = split_payload_to_loader(
        payload["splits"]["val"],
        generative_data_config.batch_size,
        False,
        generative_data_config.num_workers,
    )
    selfies_vocabulary = SelfiesVocabulary.from_tokens(
        payload["selfies_vocabulary"]["tokens"],
        max_length=payload["selfies_vocabulary"]["max_length"],
    )

    model = EmbeddingToSelfiesDecoder(latent_dim, selfies_vocabulary, decoder_config).to(device)
    metrics = train_decoder(model, train_loader, val_loader, device, training_config)
    save_model_checkpoint(
        paths["decoder"],
        model,
        metadata={
            "latent_dim": latent_dim,
            "model_config": decoder_config.to_dict(),
            "encoder_model_name": encoder_config.model_name,
            "decoder_target": "SELFIES",
            "vocabulary_tokens": selfies_vocabulary.ordered_tokens,
            "max_decode_length": selfies_vocabulary.max_length,
        },
    )
    write_metrics(paths, "decoder", metrics)


def command_train_diffusion(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del data_config, decoder_config, classifier_config, latent_head_config
    generative_data_config = make_generative_data_config(args)
    device = resolve_device(training_config.device)
    set_seed(generative_data_config.seed)
    paths = artifact_paths(training_config.artifact_dir)
    payload = prepare_generative_embeddings(paths, generative_data_config, encoder_config, device)
    if not paths["decoder"].exists():
        raise FileNotFoundError("Decoder checkpoint is required before training diffusion.")
    latent_dim = int(payload["latent_dim"])
    diffusion_config.latent_dim = latent_dim
    train_loader = split_payload_to_loader(
        payload["splits"]["train"],
        generative_data_config.batch_size,
        True,
        generative_data_config.num_workers,
    )
    val_loader = split_payload_to_loader(
        payload["splits"]["val"],
        generative_data_config.batch_size,
        False,
        generative_data_config.num_workers,
    )

    model = LatentDenoiser(diffusion_config).to(device)
    schedule = DiffusionSchedule(diffusion_config).to(device)
    metrics = train_diffusion(model, schedule, train_loader, val_loader, device, training_config)
    save_model_checkpoint(
        paths["diffusion"],
        model,
        metadata={"model_config": diffusion_config.to_dict()},
    )
    write_metrics(paths, "diffusion", metrics)


def command_train_classifier(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del decoder_config, diffusion_config, latent_head_config
    device = resolve_device(training_config.device)
    set_seed(data_config.seed)
    paths = artifact_paths(training_config.artifact_dir)
    payload = prepare_property_embeddings(paths, data_config, encoder_config, device)
    latent_dim = int(payload["latent_dim"])
    train_loader = split_payload_to_loader(payload["splits"]["train"], data_config.batch_size, True, data_config.num_workers)
    val_loader = split_payload_to_loader(payload["splits"]["val"], data_config.batch_size, False, data_config.num_workers)

    model = BBBPClassifier(latent_dim=latent_dim, config=classifier_config).to(device)
    metrics = train_classifier(model, train_loader, val_loader, device, training_config)
    save_model_checkpoint(
        paths["classifier"],
        model,
        metadata={
            "latent_dim": latent_dim,
            "model_config": classifier_config.to_dict(),
        },
    )
    write_metrics(paths, "classifier", metrics)


def command_train_latent_head(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del decoder_config, diffusion_config
    device = resolve_device(training_config.device)
    set_seed(data_config.seed)
    paths = artifact_paths(training_config.artifact_dir)
    payload = prepare_property_embeddings(paths, data_config, encoder_config, device)
    latent_dim = int(payload["latent_dim"])

    if latent_head_config.distill_from_classifier:
        if not paths["classifier"].exists():
            raise FileNotFoundError("Classifier checkpoint is required before latent-head distillation.")
        classifier = instantiate_classifier(paths["classifier"], device)
        for split_name in ["train", "val"]:
            embeddings = payload["splits"][split_name]["embeddings"].to(device)
            with torch.no_grad():
                probs = classifier(embeddings)["probabilities"].cpu()
            payload["splits"][split_name]["target_probabilities"] = probs

    train_loader = split_payload_to_loader(payload["splits"]["train"], data_config.batch_size, True, data_config.num_workers)
    val_loader = split_payload_to_loader(payload["splits"]["val"], data_config.batch_size, False, data_config.num_workers)
    model = LatentPropertyHead(latent_dim=latent_dim, config=latent_head_config).to(device)
    metrics = train_latent_head(
        model,
        train_loader,
        val_loader,
        device,
        training_config,
        distill=latent_head_config.distill_from_classifier,
    )
    save_model_checkpoint(
        paths["latent_head"],
        model,
        metadata={
            "latent_dim": latent_dim,
            "model_config": latent_head_config.to_dict(),
        },
    )
    write_metrics(paths, "latent_head", metrics)


def command_train_all(args) -> None:
    command_prepare_embeddings(args)
    command_train_decoder(args)
    command_train_diffusion(args)
    command_train_classifier(args)
    command_train_latent_head(args)


def command_sample(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del decoder_config, diffusion_config, classifier_config, latent_head_config
    generative_data_config = make_generative_data_config(args)
    device = resolve_device(training_config.device)
    paths = artifact_paths(training_config.artifact_dir)
    payload = prepare_generative_embeddings(paths, generative_data_config, encoder_config, device)
    tokenizer = load_chemberta_tokenizer(encoder_config)
    encoder = PretrainedChemBERTaEncoder(encoder_config).to(device)
    decoder = instantiate_decoder(paths["decoder"], device)
    denoiser, schedule = instantiate_diffusion(paths["diffusion"], device)
    latent_head = instantiate_latent_head(paths["latent_head"], device) if paths["latent_head"].exists() else None
    classifier = instantiate_classifier(paths["classifier"], device)

    sampling_config = SamplingConfig(
        num_samples=args.num_samples,
        batch_size=args.sample_batch_size,
        guidance_max=args.guidance_max,
        guidance_gamma=args.guidance_gamma,
        num_candidates_per_latent=args.num_candidates_per_latent,
        classifier_threshold=args.classifier_threshold,
        strict_threshold=args.strict_threshold,
        temperature=args.temperature,
        output_path=str(paths["samples"]),
    )
    samples = sample_smiles(
        denoiser=denoiser,
        schedule=schedule,
        decoder=decoder,
        num_samples=sampling_config.num_samples,
        batch_size=sampling_config.batch_size,
        property_head=latent_head,
        chemberta_tokenizer=tokenizer,
        chemberta_encoder=encoder,
        classifier=classifier,
        data_config=data_config,
        guidance_max=sampling_config.guidance_max,
        guidance_gamma=sampling_config.guidance_gamma,
        num_candidates_per_latent=sampling_config.num_candidates_per_latent,
        use_bbbp_reranking=not args.disable_bbbp_reranking,
        temperature=sampling_config.temperature,
        device=device,
    )
    pd.DataFrame(samples).to_csv(paths["samples"], index=False)

    smiles_list = [sample["SMILES"] for sample in samples]
    metrics = generation_metrics(
        smiles_list=smiles_list,
        training_smiles=payload["splits"]["train"]["smiles"],
        tokenizer=tokenizer,
        encoder=encoder,
        classifier=classifier,
        data_config=data_config,
        threshold=args.classifier_threshold,
        strict_threshold=args.strict_threshold,
        device=device,
    )
    write_metrics(paths, "evaluation", metrics)


def command_evaluate(args) -> None:
    configs = make_configs(args)
    data_config, encoder_config, decoder_config, diffusion_config, classifier_config, latent_head_config, training_config = configs
    del decoder_config, diffusion_config, latent_head_config
    generative_data_config = make_generative_data_config(args)
    device = resolve_device(training_config.device)
    paths = artifact_paths(training_config.artifact_dir)
    payload = prepare_generative_embeddings(paths, generative_data_config, encoder_config, device)
    tokenizer = load_chemberta_tokenizer(encoder_config)
    encoder = PretrainedChemBERTaEncoder(encoder_config).to(device)
    classifier = instantiate_classifier(paths["classifier"], device)
    sample_path = Path(args.samples_path) if args.samples_path else paths["samples"]
    smiles_list = pd.read_csv(sample_path)["SMILES"].astype(str).tolist()
    metrics = generation_metrics(
        smiles_list=smiles_list,
        training_smiles=payload["splits"]["train"]["smiles"],
        tokenizer=tokenizer,
        encoder=encoder,
        classifier=classifier,
        data_config=data_config,
        threshold=args.classifier_threshold,
        strict_threshold=args.strict_threshold,
        device=device,
    )
    write_metrics(paths, "evaluation", metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ChemBERTa latent diffusion with decoder for BBBP-guided generation.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_arguments(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--dataset-path", default="data/bbbp_properties.csv")
        subparser.add_argument("--generative-dataset-path", default="data/250k_zinc_clean.csv")
        subparser.add_argument("--artifact-dir", default="artifacts")
        subparser.add_argument("--device", default="cuda")
        subparser.add_argument("--epochs", type=int, default=10)
        subparser.add_argument("--batch-size", type=int, default=32)
        subparser.add_argument("--learning-rate", type=float, default=1e-4)
        subparser.add_argument("--weight-decay", type=float, default=1e-5)
        subparser.add_argument("--grad-clip-norm", type=float, default=1.0)
        subparser.add_argument("--max-length", type=int, default=160)
        subparser.add_argument("--seed", type=int, default=42)
        subparser.add_argument("--split-strategy", default="scaffold", choices=["scaffold", "stratified"])
        subparser.add_argument("--disable-canonicalize", action="store_true")
        subparser.add_argument("--generative-smiles-column", default="smiles")
        subparser.add_argument("--generative-split-strategy", default="scaffold", choices=["scaffold"])

        subparser.add_argument("--encoder-name", default="DeepChem/ChemBERTa-100M-MLM")
        subparser.add_argument("--pooling", default="mean", choices=["mean", "cls"])
        subparser.add_argument("--unfreeze-encoder", action="store_true")
        subparser.add_argument("--local-files-only", action="store_true")

        subparser.add_argument("--latent-dim", type=int, default=384)
        subparser.add_argument("--decoder-d-model", type=int, default=512)
        subparser.add_argument("--decoder-layers", type=int, default=4)
        subparser.add_argument("--decoder-heads", type=int, default=8)
        subparser.add_argument("--decoder-ffn-dim", type=int, default=2048)
        subparser.add_argument("--decoder-dropout", type=float, default=0.1)
        subparser.add_argument("--decoder-memory-tokens", type=int, default=4)
        subparser.add_argument("--decoder-latent-noise-std", type=float, default=0.1)
        subparser.add_argument("--decoder-robust-loss-weight", type=float, default=0.5)

        subparser.add_argument("--diffusion-steps", type=int, default=500)
        subparser.add_argument("--diffusion-hidden-dim", type=int, default=768)
        subparser.add_argument("--diffusion-layers", type=int, default=4)
        subparser.add_argument("--diffusion-dropout", type=float, default=0.1)
        subparser.add_argument("--time-embedding-dim", type=int, default=256)
        subparser.add_argument("--beta-schedule", default="linear", choices=["linear"])

        subparser.add_argument("--classifier-hidden-dim", type=int, default=256)
        subparser.add_argument("--classifier-dropout", type=float, default=0.1)
        subparser.add_argument("--latent-head-hidden-dim", type=int, default=256)
        subparser.add_argument("--latent-head-dropout", type=float, default=0.1)
        subparser.add_argument("--distill-latent-head", action="store_true")

    for name in [
        "prepare-embeddings",
        "train-decoder",
        "train-diffusion",
        "train-classifier",
        "train-latent-head",
        "train-all",
    ]:
        subparser = subparsers.add_parser(name)
        add_shared_arguments(subparser)

    sample_parser = subparsers.add_parser("sample")
    add_shared_arguments(sample_parser)
    sample_parser.add_argument("--num-samples", type=int, default=64)
    sample_parser.add_argument("--sample-batch-size", type=int, default=16)
    sample_parser.add_argument("--guidance-max", type=float, default=1.0)
    sample_parser.add_argument("--guidance-gamma", type=float, default=1.0)
    sample_parser.add_argument("--num-candidates-per-latent", type=int, default=8)
    sample_parser.add_argument("--disable-bbbp-reranking", action="store_true")
    sample_parser.add_argument("--classifier-threshold", type=float, default=0.5)
    sample_parser.add_argument("--strict-threshold", type=float, default=0.8)
    sample_parser.add_argument("--temperature", type=float, default=1.0)

    evaluate_parser = subparsers.add_parser("evaluate")
    add_shared_arguments(evaluate_parser)
    evaluate_parser.add_argument("--samples-path", default="")
    evaluate_parser.add_argument("--classifier-threshold", type=float, default=0.5)
    evaluate_parser.add_argument("--strict-threshold", type=float, default=0.8)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    command_map = {
        "prepare-embeddings": command_prepare_embeddings,
        "train-decoder": command_train_decoder,
        "train-diffusion": command_train_diffusion,
        "train-classifier": command_train_classifier,
        "train-latent-head": command_train_latent_head,
        "train-all": command_train_all,
        "sample": command_sample,
        "evaluate": command_evaluate,
    }
    command_map[args.command](args)


if __name__ == "__main__":
    main()
