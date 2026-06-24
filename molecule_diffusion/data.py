from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import DataConfig


@dataclass
class DatasetSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def _normalize_smiles(smiles: str, canonicalize: bool) -> str | None:
    smiles = str(smiles).strip()
    if not smiles:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    if canonicalize:
        return Chem.MolToSmiles(molecule, canonical=True)
    return smiles


def _scaffold_key(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return smiles
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
    return scaffold or smiles


def load_smiles_dataframe(config: DataConfig) -> pd.DataFrame:
    dataframe = pd.read_csv(Path(config.dataset_path))
    required_columns = [config.smiles_column]
    if config.label_column is not None:
        if config.label_column not in dataframe.columns:
            raise KeyError(f"Label column '{config.label_column}' not found in {config.dataset_path}")
        required_columns.append(config.label_column)

    dataframe = dataframe[required_columns].copy()
    if config.label_column is not None:
        dataframe = dataframe.dropna(subset=[config.smiles_column, config.label_column])
        dataframe[config.label_column] = dataframe[config.label_column].astype(float)
    else:
        dataframe = dataframe.dropna(subset=[config.smiles_column])

    cleaned_smiles = [
        _normalize_smiles(smiles, canonicalize=config.canonicalize_smiles)
        for smiles in dataframe[config.smiles_column].tolist()
    ]
    dataframe[config.smiles_column] = cleaned_smiles
    if config.drop_invalid_smiles:
        dataframe = dataframe.dropna(subset=[config.smiles_column])
    dataframe = dataframe[dataframe[config.smiles_column].astype(str).str.len() > 0]
    dataframe = dataframe.drop_duplicates(subset=[config.smiles_column]).reset_index(drop=True)
    return dataframe


def _stratified_split(dataframe: pd.DataFrame, config: DataConfig) -> DatasetSplit:
    if config.label_column is None:
        raise ValueError("Stratified splitting requires a label column.")
    train_df, temp_df = train_test_split(
        dataframe,
        test_size=1.0 - config.train_fraction,
        stratify=dataframe[config.label_column],
        random_state=config.seed,
    )
    relative_val_fraction = config.val_fraction / (1.0 - config.train_fraction)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1.0 - relative_val_fraction,
        stratify=temp_df[config.label_column],
        random_state=config.seed,
    )
    return DatasetSplit(
        train=train_df.reset_index(drop=True),
        val=val_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def _scaffold_split(dataframe: pd.DataFrame, config: DataConfig) -> DatasetSplit:
    scaffold_groups: dict[str, list[int]] = defaultdict(list)
    for index, smiles in enumerate(dataframe[config.smiles_column].tolist()):
        scaffold_groups[_scaffold_key(smiles)].append(index)

    ordered_groups = sorted(scaffold_groups.values(), key=len, reverse=True)
    total = len(dataframe)
    train_target = int(total * config.train_fraction)
    val_target = int(total * config.val_fraction)

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for group in ordered_groups:
        if len(train_indices) + len(group) <= train_target:
            train_indices.extend(group)
        elif len(val_indices) + len(group) <= val_target:
            val_indices.extend(group)
        else:
            test_indices.extend(group)

    unassigned = set(range(total)) - set(train_indices) - set(val_indices) - set(test_indices)
    test_indices.extend(sorted(unassigned))

    return DatasetSplit(
        train=dataframe.iloc[sorted(train_indices)].reset_index(drop=True),
        val=dataframe.iloc[sorted(val_indices)].reset_index(drop=True),
        test=dataframe.iloc[sorted(test_indices)].reset_index(drop=True),
    )


def split_dataframe(dataframe: pd.DataFrame, config: DataConfig) -> DatasetSplit:
    if config.split_strategy == "scaffold":
        return _scaffold_split(dataframe, config)
    return _stratified_split(dataframe, config)


class TensorDataset(Dataset):
    def __init__(self, payload: dict[str, torch.Tensor | list[str]]) -> None:
        self.payload = payload
        self.size = len(payload["smiles"])

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = {}
        for key, value in self.payload.items():
            if isinstance(value, torch.Tensor):
                item[key] = value[index]
            else:
                item[key] = value[index]
        return item


def create_tensor_loader(
    payload: dict[str, torch.Tensor | list[str]],
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        TensorDataset(payload),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_data_bundle(config: DataConfig) -> DatasetSplit:
    dataframe = load_smiles_dataframe(config)
    return split_dataframe(dataframe, config)
