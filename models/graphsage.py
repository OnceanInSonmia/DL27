"""GraphSAGE model template for graph classification.

Expected interface for `run.py`:
- `__init__(self, in_channels: int, out_channels: int, config: dict)`
  Config keys to support: num_layers, hidden_dim, pooling (via GlobalPooling),
  dropout, use_bn, use_residual.
- `forward(self, x, edge_index, batch) -> Tensor` of shape [batch_size, out_channels].
"""

from typing import Any, Dict

import torch
import torch.nn as nn
# from torch_geometric.nn import SAGEConv
# from pooling import GlobalPooling


class GraphSAGE(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, config: Dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO: Implement GraphSAGE in models/graphsage.py")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError
