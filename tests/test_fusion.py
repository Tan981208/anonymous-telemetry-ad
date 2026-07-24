import numpy as np
from ps_gtf_ad.models.fusion import FusionCalibrator

def test_fusion_singular_covariance_safe_and_no_test_labels():
    f=FusionCalibrator().fit(np.ones(10),np.ones(10)); out=f.score(np.array([1.0,2.0]),np.array([1.0,2.0])); assert np.isfinite(out).all(); assert 'threshold' in f.to_dict()
