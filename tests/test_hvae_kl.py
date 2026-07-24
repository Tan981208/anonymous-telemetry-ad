import torch
from ps_gtf_ad.models.hvae import gaussian_kl, HierarchicalVAE

def test_hvae_kl_nonnegative_finite():
    kl=gaussian_kl(torch.zeros(3,4),torch.zeros(3,4)); assert torch.all(kl>=-1e-7)
    out=HierarchicalVAE(6,10,4,2)(torch.randn(3,6))
    for k in ['score','reconstruction_nll','kl_z1','kl_z2']: assert torch.isfinite(out[k]).all()
    assert torch.all(out['kl_z1']>=-1e-6); assert torch.all(out['kl_z2']>=-1e-6)
