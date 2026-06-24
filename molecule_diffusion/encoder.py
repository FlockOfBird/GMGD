from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoModel, PreTrainedTokenizerBase

from .config import DataConfig, EncoderConfig
from .data import DatasetSplit
from .tokenizer import tokenize_smiles
from .utils import masked_mean


class PretrainedChemBERTaEncoder(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.model = AutoModel.from_pretrained(
            config.model_name,
            local_files_only=config.local_files_only,
        )
        self.latent_dim = int(self.model.config.hidden_size)
        if config.freeze_encoder:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        if self.config.pooling == "cls":
            return hidden_states[:, 0]
        if self.config.pooling == "mean":
            return masked_mean(hidden_states, attention_mask)
        raise ValueError(f"Unsupported pooling strategy: {self.config.pooling}")


@dataclass
class EncodedSplit:
    smiles: list[str]
    labels: torch.Tensor | None
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    embeddings: torch.Tensor


def encode_dataframe(
    dataframe,
    tokenizer: PreTrainedTokenizerBase,
    encoder: PretrainedChemBERTaEncoder,
    data_config: DataConfig,
    device: torch.device,
) -> EncodedSplit:
    smiles = dataframe[data_config.smiles_column].astype(str).tolist()
    labels = None
    if data_config.label_column is not None:
        labels = torch.tensor(dataframe[data_config.label_column].astype(float).tolist(), dtype=torch.float32)
    tokenized = tokenize_smiles(smiles, tokenizer, data_config)
    all_embeddings: list[torch.Tensor] = []
    encoder.eval()

    batch_size = max(1, data_config.batch_size)
    with torch.no_grad():
        for start in range(0, len(smiles), batch_size):
            end = start + batch_size
            input_ids = tokenized["input_ids"][start:end].to(device)
            attention_mask = tokenized["attention_mask"][start:end].to(device)
            embeddings = encoder(input_ids=input_ids, attention_mask=attention_mask)
            all_embeddings.append(embeddings.cpu())

    return EncodedSplit(
        smiles=smiles,
        labels=labels,
        input_ids=tokenized["input_ids"],
        attention_mask=tokenized["attention_mask"],
        embeddings=torch.cat(all_embeddings, dim=0),
    )


def encode_splits(
    splits: DatasetSplit,
    tokenizer: PreTrainedTokenizerBase,
    encoder: PretrainedChemBERTaEncoder,
    data_config: DataConfig,
    device: torch.device,
) -> dict[str, EncodedSplit]:
    return {
        "train": encode_dataframe(splits.train, tokenizer, encoder, data_config, device),
        "val": encode_dataframe(splits.val, tokenizer, encoder, data_config, device),
        "test": encode_dataframe(splits.test, tokenizer, encoder, data_config, device),
    }
