"""Relation-aware GNN variants used only after semantic data validation."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, GraphConv, HeteroConv, SAGEConv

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


class HeteroRiskRGCN(_HeteroRiskModel):
    """Relation-aware baseline without attention (R-GCN style).

    Each relation has its own weight matrix and neighbours are mean-aggregated
    uniformly, so the comparison with :class:`HeteroRiskGAT` isolates the
    contribution of attention.  Relation outputs are summed, as in R-GCN.
    """

    model_name = "rgcn"

    def _make_convs(self, edge_types: list[tuple[str, str, str]], hidden_dim: int, num_layers: int) -> nn.ModuleList:
        return nn.ModuleList(
            [
                HeteroConv({edge_type: GraphConv((hidden_dim, hidden_dim), hidden_dim, aggr="mean") for edge_type in edge_types}, aggr="sum")
                for _ in range(num_layers)
            ]
        )


class HomogeneousRiskGCN(_HeteroRiskModel):
    """Relation-agnostic baseline: one shared GCN over the flattened graph.

    Node types stay visible through the one-hot block of the input features,
    but every edge type shares the same weights and the same symmetric
    degree normalisation.  This isolates the value of relation-specific
    parameters.
    """

    model_name = "gcn"

    def _make_convs(self, edge_types: list[tuple[str, str, str]], hidden_dim: int, num_layers: int) -> nn.ModuleList:
        return nn.ModuleList([GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True) for _ in range(num_layers)])

    def encode(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        node_types = list(self.input_projections.keys())
        offsets: dict[str, int] = {}
        total = 0
        for node_type in node_types:
            offsets[node_type] = total
            total += x_dict[node_type].size(0)
        projected = [self.input_projections[node_type](x_dict[node_type]).relu() for node_type in node_types]
        h = torch.cat(projected, dim=0)
        edges = [
            torch.stack([index[0] + offsets[source], index[1] + offsets[target]])
            for (source, _, target), index in edge_index_dict.items()
            if index.numel()
        ]
        edge_index = torch.cat(edges, dim=1) if edges else torch.empty((2, 0), dtype=torch.long, device=h.device)
        type_of_node = torch.cat(
            [torch.full((x_dict[node_type].size(0),), position, device=h.device) for position, node_type in enumerate(node_types)]
        )
        for conv, norms in zip(self.convs, self.norms):
            messages = conv(h, edge_index)
            updated = messages + h
            normalised = torch.empty_like(updated)
            for position, node_type in enumerate(node_types):
                mask = type_of_node == position
                normalised[mask] = norms[node_type](updated[mask])
            h = self.dropout(normalised.relu())
        return {node_type: h[offsets[node_type]: offsets[node_type] + x_dict[node_type].size(0)] for node_type in node_types}


class PolicySetModel(nn.Module):
    """Non-relational neural baseline (DeepSets over the statements of a policy).

    Each statement is encoded from its own 24 flags concatenated with the
    mean flags of its actions, resources and conditions (information local
    to the statement).  Statements are pooled per policy with mean and max;
    a policy sees **only its own statements** -- no principal, trust policy,
    other policy or Deny elsewhere in the account.  The evidence head scores
    each statement from its own encoding and its policy's pooled context,
    so both heads match the interface of the graph models.
    """

    model_name = "deepsets"

    def __init__(self, metadata, hidden_dim: int = 64, dropout: float = 0.2, num_layers: int = 3) -> None:
        super().__init__()
        self.statement_mlp = nn.Sequential(
            nn.Linear(4 * FEATURE_DIM, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.policy_mlp = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(hidden_dim, 2)
        self.statement_classifier = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    @staticmethod
    def _neighbour_mean(x_target: torch.Tensor, edge_index: torch.Tensor, num_statements: int) -> torch.Tensor:
        out = torch.zeros(num_statements, x_target.size(1), device=x_target.device)
        count = torch.zeros(num_statements, 1, device=x_target.device)
        if edge_index.numel():
            out.index_add_(0, edge_index[0], x_target[edge_index[1]])
            count.index_add_(0, edge_index[0], torch.ones(edge_index.size(1), 1, device=x_target.device))
        return out / count.clamp(min=1)

    def _encode(self, x_dict, edge_index_dict):
        n_statements = x_dict["statement"].size(0)
        parts = [x_dict["statement"]]
        for relation, node_type in (
            (("statement", "uses_action", "action"), "action"),
            (("statement", "targets", "resource"), "resource"),
            (("statement", "requires", "condition"), "condition"),
        ):
            parts.append(self._neighbour_mean(x_dict[node_type], edge_index_dict.get(relation, torch.empty((2, 0), dtype=torch.long)), n_statements))
        statements = self.statement_mlp(torch.cat(parts, dim=1))
        contains = edge_index_dict[("policy", "contains", "statement")]
        n_policies = x_dict["policy"].size(0)
        hidden = statements.size(1)
        policy_of = torch.full((n_statements,), -1, dtype=torch.long, device=statements.device)
        policy_of[contains[1]] = contains[0]
        summed = torch.zeros(n_policies, hidden, device=statements.device).index_add_(0, contains[0], statements[contains[1]])
        counts = torch.zeros(n_policies, 1, device=statements.device).index_add_(0, contains[0], torch.ones(contains.size(1), 1, device=statements.device))
        mean = summed / counts.clamp(min=1)
        maximum = torch.full((n_policies, hidden), -1e9, device=statements.device)
        maximum = maximum.scatter_reduce(0, contains[0].unsqueeze(1).expand(-1, hidden), statements[contains[1]], reduce="amax", include_self=True)
        maximum = torch.where(counts > 0, maximum, torch.zeros_like(maximum))
        policies = self.policy_mlp(torch.cat([mean, maximum], dim=1))
        context = torch.zeros_like(statements)
        has_policy = policy_of >= 0
        context[has_policy] = policies[policy_of[has_policy]]
        return policies, statements, context

    def encode(self, x_dict, edge_index_dict):
        policies, statements, _ = self._encode(x_dict, edge_index_dict)
        return {"policy": policies, "statement": statements}

    def forward(self, x_dict, edge_index_dict):
        return self.classifier(self._encode(x_dict, edge_index_dict)[0])

    def forward_with_evidence(self, x_dict, edge_index_dict):
        policies, statements, context = self._encode(x_dict, edge_index_dict)
        return self.classifier(policies), self.statement_classifier(torch.cat([statements, context], dim=1)).squeeze(-1)


MODEL_NAMES = ("gat", "sage", "rgcn", "gcn", "deepsets")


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
    if name == "rgcn":
        return HeteroRiskRGCN(metadata, hidden_dim=hidden_dim, dropout=dropout, num_layers=num_layers)
    if name == "gcn":
        return HomogeneousRiskGCN(metadata, hidden_dim=hidden_dim, dropout=dropout, num_layers=num_layers)
    if name == "deepsets":
        return PolicySetModel(metadata, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unsupported model {name!r}; choose one of {MODEL_NAMES}")
