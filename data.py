"""Dataset loading, feature transformations, and deterministic splits.

Supports:
- TUDataset benchmarks (e.g., MUTAG, PROTEINS, IMDB-BINARY) with stratified k-fold CV
- Optional OGB datasets (e.g., ogbg-molhiv) using the official scaffold split
"""

from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree


def _apply_feature_mode(data: Data, feature_mode: str) -> Data:
    """Apply the selected feature mode to a cloned graph object."""
    d = data.clone()
    num_nodes = d.num_nodes

    if feature_mode == "original":
        if d.x is None:
            # Some TUDatasets (e.g., IMDB-BINARY) do not provide node features
            d.x = torch.ones((num_nodes, 1), dtype=torch.float)
        else:
            d.x = d.x.float()
    elif feature_mode == "none":
        # Remove all node features -> constant 1.0 (pure graph topology)
        d.x = torch.ones((num_nodes, 1), dtype=torch.float)
    elif feature_mode == "degree":
        # Log-scaled node degree as a simple structural feature
        if d.edge_index is not None and d.edge_index.numel() > 0:
            deg = degree(d.edge_index[0], num_nodes=num_nodes, dtype=torch.float)
        else:
            deg = torch.zeros(num_nodes, dtype=torch.float)
        d.x = torch.log1p(deg).unsqueeze(1)
    else:
        raise ValueError(
            f"Unknown feature_mode '{feature_mode}'. "
            "Allowed: 'original', 'none', 'degree'."
        )

    return d


def load_dataset(
    dataset_name: str,
    feature_mode: str = "original",
    data_dir: str = "data",
) -> Tuple[List[Data], Dict]:
    """Load a graph dataset and return (list of Data objects, metadata dict)."""
    if dataset_name.startswith("ogbg-"):
        try:
            from ogb.graphproppred import PygGraphPropPredDataset
        except ImportError as exc:
            raise ImportError(
                "Using OGB datasets requires installing 'ogb': pip install ogb"
            ) from exc

        raw_dataset = PygGraphPropPredDataset(name=dataset_name, root=data_dir)
        raw_split = raw_dataset.get_idx_split()
        had_original_features = raw_dataset[0].x is not None
        data_list = [_apply_feature_mode(d, feature_mode) for d in raw_dataset]

        meta = {
            "dataset_name": dataset_name,
            "source": "ogb",
            "task_type": "binary_rocauc",
            "in_channels": int(data_list[0].x.size(-1)),
            "out_channels": int(raw_dataset.num_tasks),
            "num_graphs": len(data_list),
            "had_original_features": had_original_features,
            "official_split": {
                "train": raw_split["train"].tolist(),
                "val": raw_split["valid"].tolist(),
                "test": raw_split["test"].tolist(),
            },
        }
        return data_list, meta

    # Default: TUDataset (e.g., MUTAG, PROTEINS, IMDB-BINARY)
    raw_dataset = TUDataset(root=f"{data_dir}/TUDataset", name=dataset_name)
    had_original_features = raw_dataset[0].x is not None
    if feature_mode == "original" and not had_original_features:
        print(
            f"[data.py] Note: '{dataset_name}' has no native node features; "
            "falling back to constant 1.0 features (use feature_mode='degree' for structural features)."
        )

    data_list = [_apply_feature_mode(d, feature_mode) for d in raw_dataset]
    meta = {
        "dataset_name": dataset_name,
        "source": "tudataset",
        "task_type": "multiclass_acc",
        "in_channels": int(data_list[0].x.size(-1)),
        "out_channels": int(raw_dataset.num_classes),
        "num_graphs": len(data_list),
        "had_original_features": had_original_features,
        "official_split": None,
    }
    return data_list, meta


def get_splits(
    data_list: List[Data],
    meta: Dict,
    num_folds: int = 5,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Generate deterministic (train_idx, val_idx, test_idx) splits.

    - TUDataset: Stratified k-fold CV (outer test fold + inner stratified val split).
    - OGB: Official train/val/test split repeated `num_folds` times across seeds.
    """
    if meta["official_split"] is not None:
        split = meta["official_split"]
        return [
            (split["train"], split["val"], split["test"])
            for _ in range(num_folds)
        ]

    labels = np.array([int(d.y.item()) for d in data_list])
    outer_cv = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)

    splits: List[Tuple[List[int], List[int], List[int]]] = []
    for fold_idx, (trainval_idx, test_idx) in enumerate(outer_cv.split(np.zeros(len(labels)), labels)):
        inner_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_ratio,
            random_state=seed + fold_idx,
        )
        train_rel, val_rel = next(inner_splitter.split(trainval_idx, labels[trainval_idx]))
        train_idx = trainval_idx[train_rel].tolist()
        val_idx = trainval_idx[val_rel].tolist()
        splits.append((train_idx, val_idx, test_idx.tolist()))

    return splits


def make_dataloaders(
    data_list: List[Data],
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyG DataLoaders with deterministic training batch shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        [data_list[i] for i in train_idx],
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_idx) % batch_size == 1),
        generator=generator,
    )
    val_loader = DataLoader(
        [data_list[i] for i in val_idx],
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        [data_list[i] for i in test_idx],
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader
