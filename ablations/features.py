"""Feature ablation: compare node features vs. no node features vs. node degree."""

from copy import deepcopy
from typing import Any, Dict, List, Tuple


def get_variants(base_config: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Compare native node features against constant and structural-only features."""
    feature_modes = ["original", "none", "degree"]

    variants: List[Tuple[str, Dict[str, Any]]] = []
    for mode in feature_modes:
        cfg = deepcopy(base_config)
        cfg["feature_mode"] = mode
        variants.append((f"features={mode}", cfg))

    return variants
