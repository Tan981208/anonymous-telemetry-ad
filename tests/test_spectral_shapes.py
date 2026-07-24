import numpy as np, torch
from ps_gtf_ad.models.spectral_branch import SpectralBranch

def test_spectral_kf_truncation_and_shapes():
    x=np.random.randn(6,7,5).astype('float32'); m=SpectralBranch({'num_regimes':2,'dominant_frequencies':30}); m.fit_regimes(x); assert all(len(o)<=4 for o in m.bank.omega)
    out=m(torch.tensor(x[:3])); assert out['frequency_score_raw'].shape==(3,); assert out['all_regime_scores'].shape[0]==3; assert torch.isfinite(out['frequency_score_raw']).all()
