import torch
from ps_gtf_ad.models.temporal_transformer import TemporalTransformer

def test_causal_transformer_no_future_leakage_eval():
    torch.manual_seed(0); m=TemporalTransformer(5,d_model=8,num_layers=1,num_heads=2,dim_feedforward=16); m.eval(); x=torch.randn(1,6,5); y=x.clone(); y[:,4:,:]+=100.0
    with torch.no_grad(): hx=m.encode(x); hy=m.encode(y)
    assert torch.allclose(hx[:,:4,:],hy[:,:4,:],atol=1e-5)
