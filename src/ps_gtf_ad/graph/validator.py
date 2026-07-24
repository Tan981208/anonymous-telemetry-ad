from __future__ import annotations
from .schema import GraphMetadata
from .normalization import build_typed_adjacency


def validate_graph_metadata(meta: GraphMetadata) -> None:
    n = meta.num_nodes
    if n <= 0: raise ValueError('GraphMetadata must contain at least one node')
    for name, tensor in [('layer_ids', meta.layer_ids), ('category_ids', meta.category_ids), ('adjustability_ids', meta.adjustability_ids)]:
        if tuple(tensor.shape) != (n,): raise ValueError(f'{name} must have shape [N], got {tuple(tensor.shape)}')
    if meta.edge_index.ndim != 2 or meta.edge_index.shape[0] != 2: raise ValueError('edge_index must have shape [2,E]')
    if tuple(meta.edge_type.shape) != (meta.edge_index.shape[1],): raise ValueError('edge_type must have shape [E]')
    if meta.num_edges and (int(meta.edge_index.min()) < 0 or int(meta.edge_index.max()) >= n): raise ValueError('edge_index out of range')


def assert_incoming_direction(meta: GraphMetadata, src: int, dst: int, rel: int) -> None:
    adj = build_typed_adjacency(meta, add_self_loops=False)
    assert float(adj[rel, dst, src]) == 1.0
    if src != dst: assert float(adj[rel, src, dst]) == 0.0
