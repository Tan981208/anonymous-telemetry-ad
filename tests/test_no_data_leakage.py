import numpy as np
from ps_gtf_ad.data.window_dataset import standardize_from_train, make_windows

def test_scaler_uses_train_only_and_windows_do_not_cross_split():
    train=np.zeros((20,2),dtype='float32'); val=np.ones((20,2),dtype='float32')*10; (tr,va),sc=standardize_from_train(train,train,val); assert abs(tr.mean())<1e-6; assert va.mean()>1
    w,ends=make_windows(train,5,2); assert ends.max()<len(train)
