from __future__ import annotations
from ps_gtf_ad.graph.schema import GraphMetadata, LAYER_NAMES

def layer_scores(node_raw, meta: GraphMetadata):
    ids=meta.layer_ids.cpu().numpy(); return {name: float(node_raw[ids==i].mean()) if (ids==i).any() else 0.0 for i,name in enumerate(LAYER_NAMES)}
