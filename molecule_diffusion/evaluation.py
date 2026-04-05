from __future__ import annotations

from collections import Counter

import torch
from transformers import PreTrainedTokenizerBase

from .classifier import BBBPClassifier
from .config import DataConfig
from .encoder import PretrainedChemBERTaEncoder
from .tokenizer import tokenize_smiles
from .validation import validate_smiles
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def _scaffold(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)


@torch.no_grad()
def score_smiles(
    smiles_list: list[str],
    tokenizer: PreTrainedTokenizerBase,
    encoder: PretrainedChemBERTaEncoder,
    classifier: BBBPClassifier,
    data_config: DataConfig,
    device: torch.device,
) -> list[float]:
    if not smiles_list:
        return []
    tokenized = tokenize_smiles(smiles_list, tokenizer, data_config)
    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)
    embeddings = encoder(input_ids=input_ids, attention_mask=attention_mask)
    probabilities = classifier(embeddings)["probabilities"]
    return probabilities.cpu().tolist()


def generation_metrics(
    smiles_list: list[str],
    training_smiles: list[str],
    tokenizer: PreTrainedTokenizerBase,
    encoder: PretrainedChemBERTaEncoder,
    classifier: BBBPClassifier,
    data_config: DataConfig,
    threshold: float,
    strict_threshold: float,
    device: torch.device,
) -> dict[str, float | int | None | list]:
    total = len(smiles_list)
    validation_results = [validate_smiles(smiles) for smiles in smiles_list]
    valid_smiles = [result.canonical_smiles for result in validation_results if result.is_valid and result.canonical_smiles]
    unique_valid_smiles = set(valid_smiles)
    training_set = set(training_smiles)

    probabilities = score_smiles(valid_smiles, tokenizer, encoder, classifier, data_config, device)
    success_rate = sum(prob > threshold for prob in probabilities) / max(len(valid_smiles), 1)
    strict_success_rate = sum(prob > strict_threshold for prob in probabilities) / max(len(valid_smiles), 1)
    mean_probability = sum(probabilities) / max(len(valid_smiles), 1)

    scaffolds = [_scaffold(smiles) for smiles in valid_smiles]
    scaffolds = [scaffold for scaffold in scaffolds if scaffold]
    scaffold_diversity = len(set(scaffolds)) / len(scaffolds) if scaffolds else 0.0

    return {
        "num_samples": total,
        "validity": len(valid_smiles) / max(total, 1),
        "uniqueness": len(unique_valid_smiles) / max(len(valid_smiles), 1),
        "novelty": sum(smiles not in training_set for smiles in unique_valid_smiles) / max(len(unique_valid_smiles), 1),
        "success_rate": success_rate,
        "strict_success_rate": strict_success_rate,
        "mean_property_score": mean_probability,
        "scaffold_diversity": scaffold_diversity,
        "top_scaffolds": Counter(scaffolds).most_common(5),
    }
