from __future__ import annotations
import numpy as np

def precision_recall_f1(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred=(scores>threshold).astype(np.int64); labels=labels.astype(np.int64); tp=int(((pred==1)&(labels==1)).sum()); fp=int(((pred==1)&(labels==0)).sum()); fn=int(((pred==0)&(labels==1)).sum())
    p=tp/(tp+fp+1e-12); r=tp/(tp+fn+1e-12); f1=2*p*r/(p+r+1e-12); return {'precision':p,'recall':r,'f1':f1,'tp':tp,'fp':fp,'fn':fn,'threshold':float(threshold)}
