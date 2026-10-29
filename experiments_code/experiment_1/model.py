"""Relation-aware GNN variants used only after semantic data validation."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv, HeteroConv, SAGEConv

from graph import FEATURE_DIM


class _HeteroRiskModel(nn.Module):
    """Shared residual relation-aware encoder and binary policy classifier.

    The graph includes ``Allow`` and ``Deny`` statements as separate node
    features.  Neither encoder is allowed to implement IAM precedence rules:
    those rules stay solely in :mod:`semantics`, which creates the labels.
    """

    model_name = "base"

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        hidden_dim: int = 64,
        dropout: float = 0.2,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        node_types, edge_types = metadata
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")
        self.dropout = nn.Dropout(dropout)
        self.input_projections = nn.ModuleDict({node_type: nn.Linear(FEATURE_DIM, hidden_dim) for node_type in node_types})
        self.convs = self._make_convs(edge_types, hidden_dim, num_layers)
        self.norms = nn.ModuleList(
            [nn.ModuleDict({node_type: nn.LayerNorm(hidden_dim) for node_type in node_types}) for _ in range(num_layers)]
        )
        self.classifier = nn.Linear(hidden_dim, 2)
        # The auxiliary head learns which statement is a recorded mutation.
        # It is used to generate explanations, while policy classification
        # remains the primary task and its output head is unchanged.
        self.statement_classifier = nn.Linear(hidden_dim, 1)

    def _make_convs(self, edge_types: list[tuple[str, str, str]], hidden_dim: int, num_layers: int) -> nn.ModuleList:
        raise NotImplementedError

    def encode(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        x_dict = {node_type: projection(x_dict[node_type]).relu() for node_type, projection in self.input_projections.items()}
        for conv, norms in zip(self.convs, self.norms):
            messages = conv(x_dict, edge_index_dict)
            x_dict = {
                node_type: self.dropout(norms[node_type](messages.get(node_type, torch.zeros_like(value)) + value).relu())
                for node_type, value in x_dict.items()
            }
        return x_dict

    def forward(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict[tuple[str, str, str], torch.Tensor]) -> torch.Tensor:
        """Return policy-risk logits for backward-compatible classification."""
        return self.classifier(self.encode(x_dict, edge_index_dict)["policy"])

    def forward_with_evidence(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return policy logits and one evidence logit for every statement."""
        embeddings = self.encode(x_dict, edge_index_dict)
        return self.classifier(embeddings["policy"]), self.statement_classifier(embeddings["statement"]).squeeze(-1)


class HeteroRiskGNN(_HeteroRiskModel):
    """GraphSAGE baseline with one dedicated convolution per edge relation."""

    model_name = "sage"

    def _make_convs(self, edge_types: list[tuple[str, str, str]], hidden_dim: int, num_layers: int) -> nn.ModuleList:
        return nn.ModuleList(
            [
                HeteroConv({edge_type: SAGEConv((hidden_dim, hidden_dim), hidden_dim) for edge_type in edge_types}, aggr="sum")
                for _ in range(num_layers)
            ]
        )


class HeteroRiskGAT(_HeteroRiskModel):
    """Relation-specific graph attention variant.

    ``concat=False`` preserves ``hidden_dim`` after two attention heads; self
    loops are disabled because every relation is bipartite in the heterogeneous
    representation and explicit reverse relations already exist.
    """

    model_name = "gat"

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        hidden_dim: int = 64,
        dropout: float = 0.2,
        heads: int = 2,
        num_layers: int = 3,
    ) -> None:
        self.heads = heads
        super().__init__(metadata, hidden_dim=hidden_dim, dropout=dropout, num_layers=num_layers)

    def _gat(self, in_channels: tuple[int, int] | tuple[int, int] | tuple[object, object], hidden_dim: int) -> GATConv:
        return GATConv(in_channels, hidden_dim, heads=self.heads, concat=False, dropout=self.dropout.p, add_self_loops=False)

    def _make_convs(self, edge_types: list[tuple[str, str, str]], hidden_dim: int, num_layers: int) -> nn.ModuleList:
        return nn.ModuleList(
            [HeteroConv({edge_type: self._gat((hidden_dim, hidden_dim), hidden_dim) for edge_type in edge_types}, aggr="sum") for _ in range(num_layers)]
        )


def build_model(
    name: str,
    metadata: tuple[list[str], list[tuple[str, str, str]]],
    *,
    hidden_dim: int = 64,
    dropout: float = 0.2,
    heads: int = 2,
    num_layers: int = 3,
) -> _HeteroRiskModel:
    """Create a supported architecture without changing the data protocol."""
    if name == "sage":
        return HeteroRiskGNN(metadata, hidden_dim=hidden_dim, dropout=dropout, num_layers=num_layers)
    if name == "gat":
        return HeteroRiskGAT(metadata, hidden_dim=hidden_dim, dropout=dropout, heads=heads, num_layers=num_layers)
    raise ValueError(f"Unsupported model {name!r}; choose 'sage' or 'gat'")
