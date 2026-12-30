"""Ablation registry mapping ablation names to config generators."""

from typing import Any, Callable, Dict, List, Tuple

from ablations import depth, features, pooling, regularization

AblationFn = Callable[[Dict[str, Any]], List[Tuple[str, Dict[str, Any]]]]

ABLATION_REGISTRY: Dict[str, AblationFn] = {
    "pooling": pooling.get_variants,
    "depth": depth.get_variants,
    "features": features.get_variants,
    "regularization": regularization.get_variants,
}


def get_ablation_configs(
    ablation_name: str,
    base_config: Dict[str, Any],
) -> List[Tuple[str, Dict[str, Any]]]:
    """Return all (variant_name, config) pairs for a registered ablation."""
    key = ablation_name.lower()
    if key not in ABLATION_REGISTRY:
        raise ValueError(
            f"Unknown ablation '{ablation_name}'. "
            f"Available: {sorted(ABLATION_REGISTRY.keys())}"
        )
    return ABLATION_REGISTRY[key](base_config)
