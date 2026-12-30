"""Regularization ablation: impact of dropout, batch norm, and residual connections."""

from copy import deepcopy
from typing import Any, Dict, List, Tuple


def get_variants(base_config: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Compare regularization settings to analyze their effect on overfitting."""
    # (variant_name, dropout, use_bn, use_residual)
    settings = [
        ("none", 0.0, False, False),
        ("dropout=0.3", 0.3, False, False),
        ("dropout=0.5", 0.5, False, False),
        ("bn_only", 0.0, True, False),
        ("bn+dropout=0.3", 0.3, True, False),
        ("bn+dropout=0.5", 0.5, True, False),
        ("bn+dropout=0.3+residual", 0.3, True, True),
        ("bn+residual", 0.0, True, True),
    ]

    variants: List[Tuple[str, Dict[str, Any]]] = []
    for name, dropout, use_bn, use_residual in settings:
        cfg = deepcopy(base_config)
        cfg["dropout"] = dropout
        cfg["use_bn"] = use_bn
        cfg["use_residual"] = use_residual
        variants.append((name, cfg))

    return variants
