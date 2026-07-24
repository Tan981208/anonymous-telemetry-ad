from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch

LAYER_NAMES = ["Transport", "SDAP", "PDCP", "RLC", "MAC", "PHY"]
CATEGORY_NAMES = ["throughput", "power", "resource_utilization", "scheduling", "protocol_metric", "other"]
ADJUSTABILITY_NAMES = ["non_adjustable", "adjustable", "unknown"]
RELATION_NAMES = ["causal", "explicit", "implicit"]

@dataclass
class GraphMetadata:
    node_names: List[str]
    layer_ids: torch.LongTensor
    category_ids: torch.LongTensor
    adjustability_ids: torch.LongTensor
    edge_index: torch.LongTensor
    edge_type: torch.LongTensor
    relation_names: List[str]
    @property
    def num_nodes(self) -> int: return len(self.node_names)
    @property
    def num_relations(self) -> int: return len(self.relation_names)
    @property
    def num_edges(self) -> int: return int(self.edge_index.shape[1]) if self.edge_index.numel() else 0
    def to_dict(self) -> dict:
        return {'node_names': self.node_names, 'layer_ids': self.layer_ids.cpu().tolist(), 'category_ids': self.category_ids.cpu().tolist(), 'adjustability_ids': self.adjustability_ids.cpu().tolist(), 'edge_index': self.edge_index.cpu().tolist(), 'edge_type': self.edge_type.cpu().tolist(), 'relation_names': self.relation_names}
