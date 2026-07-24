import numpy as np
from ps_gtf_ad.data.synthetic import make_synthetic_graph
from ps_gtf_ad.diagnosis.report import generate_diagnosis

def test_diagnosis_only_anomalous(tmp_path):
    meta=make_synthetic_graph(4); q=np.random.randn(3,4,8).astype('float32'); reps=generate_diagnosis(q,q+0.1,np.array([0.1,2.0,0.2]),1.0,meta,tmp_path,3,3,2,3)
    assert len(reps)==1; assert reps[0]['window_index']==1; assert (tmp_path/'diagnostic_report.json').exists()
