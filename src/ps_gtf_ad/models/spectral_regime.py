from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans

class SpectralRegimeBank:
    def __init__(self, num_regimes:int, dominant_frequencies:int, seed:int=42):
        self.num_regimes=num_regimes; self.dominant_frequencies=dominant_frequencies; self.seed=seed; self.kmeans=None; self.omega=[]
    def fit(self,q:np.ndarray):
        if q.ndim!=2: raise ValueError('q must be [samples,F]')
        k=min(self.num_regimes,len(q)); self.kmeans=KMeans(n_clusters=k,n_init=10,random_state=self.seed).fit(q); self.num_regimes=k; self.omega=[]; kf=min(self.dominant_frequencies,q.shape[1])
        for c in self.kmeans.cluster_centers_: self.omega.append(np.argsort(-c)[:kf].astype(np.int64))
        return self
    def predict(self,q:np.ndarray)->np.ndarray:
        if self.kmeans is None: raise RuntimeError('Regime bank is not fitted')
        return self.kmeans.predict(q)
    def to_dict(self):
        return {'num_regimes':self.num_regimes,'dominant_frequencies':self.dominant_frequencies,'omega':[x.tolist() for x in self.omega],'centers':None if self.kmeans is None else self.kmeans.cluster_centers_.tolist()}
