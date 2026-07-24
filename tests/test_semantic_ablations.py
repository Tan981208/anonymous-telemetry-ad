import torch
from ps_gtf_ad.data.synthetic import make_synthetic_graph
from ps_gtf_ad.models.semantic_gcae import SemanticGCAE

def test_semantic_ablations_disable_modules():
    meta=make_synthetic_graph(4); q=torch.randn(2,4,12)
    assert not SemanticGCAE(4,12,meta,{'ablation':'no_node_semantics','d_obs':8,'d_hidden':12,'d_graph':5}).use_node_semantics
    out=SemanticGCAE(4,12,meta,{'ablation':'no_relation_preservation','d_obs':8,'d_hidden':12,'d_graph':5})(q); assert out['relation_loss'].item()==0.0
    assert SemanticGCAE(4,12,meta,{'ablation':'homogeneous_gcae','d_obs':8,'d_hidden':12,'d_graph':5}).typed_adj.shape[0]==1
