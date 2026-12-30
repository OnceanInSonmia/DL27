"""Depth & capacity ablation: compare numbers of GNN layers (2/3/5) and hidden sizes."""

from copy import deepcopy
from typing import Any, Dict, List, Tuple


def get_variants(base_config: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Vary GNN depth (num_layers) and width (hidden_dim) one factor at a time."""
    default_layers = base_config["num_layers"]
    default_hidden = base_config["hidden_dim"]

    pairs = [
        (2, default_hidden),
        (3, default_hidden),
        (5, default_hidden),
        (default_layers, 32),
        (default_layers, 64),
        (default_layers, 128),
    ]

    variants: List[Tuple[str, Dict[str, Any]]] = []
    seen = set()
    for num_layers, hidden_dim in pairs:
        if (num_layers, hidden_dim) in seen:
            continue
        seen.add((num_layers, hidden_dim))
        cfg = deepcopy(base_config)
        cfg["num_layers"] = num_layers
        cfg["hidden_dim"] = hidden_dim
        variants.append((f"layers={num_layers}_hidden={hidden_dim}", cfg))

    return variants
