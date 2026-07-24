import torch
from ps_gtf_ad.graph.schema import GraphMetadata, RELATION_NAMES
from ps_gtf_ad.graph.normalization import build_typed_adjacency, incoming_row_normalize
from ps_gtf_ad.graph.validator import assert_incoming_direction

def test_incoming_adjacency_direction():
    meta=GraphMetadata(['a','b'],torch.tensor([0,1]),torch.tensor([0,1]),torch.tensor([0,1]),torch.tensor([[0],[1]]),torch.tensor([2]),RELATION_NAMES)
    adj=build_typed_adjacency(meta,False); assert adj[2,1,0]==1; assert adj[2,0,1]==0; assert_incoming_direction(meta,0,1,2); assert incoming_row_normalize(adj)[2,1,0]==1
