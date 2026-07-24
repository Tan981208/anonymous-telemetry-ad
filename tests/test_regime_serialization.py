import numpy as np
from ps_gtf_ad.models.spectral_regime import SpectralRegimeBank

def test_regime_bank_serialization():
    q=np.abs(np.random.randn(8,5)).astype('float32'); q=q/q.sum(1,keepdims=True); d=SpectralRegimeBank(2,3).fit(q).to_dict(); assert d['num_regimes']==2; assert len(d['omega'])==2
