from __future__ import annotations
import torch
from .schema import GraphMetadata


def build_typed_adjacency(meta: GraphMetadata, add_self_loops: bool = True, homogeneous: bool = False) -> torch.Tensor:
    n = meta.num_nodes; r_count = 1 if homogeneous else meta.num_relations
    adj = torch.zeros((r_count, n, n), dtype=torch.float32)
    if meta.edge_index.numel():
        src = meta.edge_index[0].long(); dst = meta.edge_index[1].long()
        et = torch.zeros_like(meta.edge_type) if homogeneous else meta.edge_type.long()
        adj[et, dst, src] = 1.0
    if add_self_loops:
        eye = torch.eye(n, dtype=torch.float32)
        for r in range(r_count): adj[r] = torch.maximum(adj[r], eye)
    return adj


def incoming_row_normalize(adj: torch.Tensor) -> torch.Tensor:
    deg = adj.sum(dim=-1, keepdim=True)
    deg_safe = torch.where(deg <= 0, torch.ones_like(deg), deg)
    out = adj / deg_safe
    return torch.where((deg <= 0).expand_as(out), torch.zeros_like(out), out)


def weighted_semantic_adjacency(typed_adj: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = torch.softmax(logits, dim=0)
    return torch.einsum('r,rji->ji', alpha, typed_adj.to(logits.device)), alpha
