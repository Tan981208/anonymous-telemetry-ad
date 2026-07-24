import torch
from ps_gtf_ad.models.spectral_branch import spectral_energy_q

def test_rfft_irfft_roundtrip():
    x=torch.randn(2,9,4); fc,q=spectral_energy_q(x); y=torch.fft.irfft(fc,n=x.shape[1],dim=1)
    assert y.shape==x.shape; assert torch.allclose(x,y,atol=1e-5); assert q.shape==(2,5); assert torch.allclose(q.sum(dim=1),torch.ones(2),atol=1e-5)
