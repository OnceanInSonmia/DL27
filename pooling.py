"""Shared global pooling layer used by all GNN models.

This is a reusable building block (not a standalone model) that aggregates
node embeddings into a single graph-level representation.

Supported modes:
- "mean":      global_mean_pool
- "sum":       global_add_pool
- "max":       global_max_pool
- "attention": AttentionalAggregation (learnable gated attention pooling)
"""

import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.nn.aggr import AttentionalAggregation


class GlobalPooling(nn.Module):
    """Unified global pooling layer for graph-level classification."""

    def __init__(self, pooling: str, hidden_dim: int) -> None:
        super().__init__()
        self.pooling = pooling.lower()

        if self.pooling in ("mean", "sum", "max"):
            self.att_pool = None
        elif self.pooling == "attention":
            gate_nn = nn.Sequential(
                nn.Linear(hidden_dim, max(hidden_dim // 2, 1)),
                nn.ReLU(),
                nn.Linear(max(hidden_dim // 2, 1), 1),
            )
            self.att_pool = AttentionalAggregation(gate_nn=gate_nn)
        else:
            raise ValueError(
                f"Unknown pooling mode '{pooling}'. "
                "Allowed: 'mean', 'sum', 'max', 'attention'."
            )

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return global_mean_pool(x, batch)
        if self.pooling == "sum":
            return global_add_pool(x, batch)
        if self.pooling == "max":
            return global_max_pool(x, batch)
        return self.att_pool(x, batch)
