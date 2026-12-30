"""Central default configuration for all experiments and ablations.

All runs start from DEFAULT_CONFIG and override only targeted parameters so
results across models and ablations remain directly comparable.
"""

from copy import deepcopy
from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    # Dataset & features
    "dataset": "PROTEINS",          # TUDataset: "MUTAG", "PROTEINS", "IMDB-BINARY" | OGB: "ogbg-molhiv"
    "feature_mode": "original",     # "original" | "none" (constant ones) | "degree" (log node degree)

    # Model & architecture
    "model": "gcn",                 # "gcn" | "sage" | "gin"
    "num_layers": 3,                # e.g. 2, 3, 5 (Depth ablation)
    "hidden_dim": 64,               # e.g. 32, 64, 128 (Capacity ablation)
    "pooling": "mean",              # "mean" | "sum" | "max" | "attention" (Pooling ablation)

    # Regularization
    "dropout": 0.3,                 # e.g. 0.0, 0.3, 0.5
    "use_bn": True,                 # Batch normalization after GNN layers
    "use_residual": False,          # Residual / skip connections between layers

    # Training & evaluation (kept constant for fair comparisons)
    "lr": 0.001,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "epochs": 150,
    "patience": 25,                 # Early stopping on validation loss (0 = disabled)
    "num_folds": 5,                 # Stratified k-fold CV for TUDataset (or seeds for OGB)
    "val_ratio": 0.15,              # Fraction of train fold held out for validation
    "seed": 42,

    # System & output
    "device": "auto",               # "auto" (cuda if available, else cpu) | "cpu" | "cuda" | "mps"
    "data_dir": "data",
    "results_dir": "results",
}


def get_config(**overrides: Any) -> Dict[str, Any]:
    """Return a copy of DEFAULT_CONFIG updated with optional overrides."""
    cfg = deepcopy(DEFAULT_CONFIG)
    unknown = set(overrides.keys()) - set(cfg.keys())
    if unknown:
        raise ValueError(
            f"Unknown config parameter(s): {sorted(unknown)}. "
            f"Allowed keys: {sorted(cfg.keys())}"
        )
    cfg.update(overrides)
    return cfg
