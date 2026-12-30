"""Pooling ablation: compare global mean, sum, max, and attention pooling."""

from copy import deepcopy
from typing import Any, Dict, List, Tuple


def get_variants(base_config: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Return a list of (variant_name, config) pairs for the pooling ablation."""
    pooling_modes = ["mean", "sum", "max", "attention"]

    variants: List[Tuple[str, Dict[str, Any]]] = []
    for mode in pooling_modes:
        cfg = deepcopy(base_config)
        cfg["pooling"] = mode
        variants.append((f"pooling={mode}", cfg))

    return variants
