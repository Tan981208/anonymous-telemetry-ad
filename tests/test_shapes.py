import torch
from ps_gtf_ad.data.synthetic import make_synthetic_graph
from ps_gtf_ad.models.semantic_gcae import SemanticGCAE

def test_gcae_shapes_and_flatten_contract():
    B,N,L,dg=2,5,16,7; meta=make_synthetic_graph(N); model=SemanticGCAE(N,L,meta,{'d_graph':dg,'d_obs':8,'d_hidden':12,'num_layers':2})
    out=model(torch.randn(B,N,L)); assert out['z'].shape==(B,N,dg); assert out['z'].reshape(B,N*dg).shape[1]==N*dg; assert out['q_hat'].shape==(B,N,L)
