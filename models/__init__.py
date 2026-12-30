"""Model registry mapping config names to model classes."""

from typing import Any, Dict, Type

import torch.nn as nn

from models.gcn import GCN
from models.gin import GIN
from models.graphsage import GraphSAGE

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "gcn": GCN,
    "sage": GraphSAGE,
    "gin": GIN,
}


def build_model(
    model_name: str,
    in_channels: int,
    out_channels: int,
    config: Dict[str, Any],
) -> nn.Module:
    """Instantiate a registered model by name."""
    key = model_name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {sorted(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[key](in_channels, out_channels, config)
