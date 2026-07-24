from __future__ import annotations
import numpy as np

class FusionCalibrator:
    def __init__(self,alpha=0.1,gamma=0.5,threshold_quantile=0.995,eps=1e-5):
        self.alpha=alpha; self.gamma=gamma; self.threshold_quantile=threshold_quantile; self.eps=eps
    def fit(self,temp_val:np.ndarray,freq_val:np.ndarray):
        self.temp_mean=float(np.mean(temp_val)); self.temp_std=float(np.std(temp_val) or 1.0); self.freq_mean=float(np.mean(freq_val)); self.freq_std=float(np.std(freq_val) or 1.0)
        st=self.standardize(temp_val,freq_val); self.joint_mean=st.mean(axis=0); cov=np.cov(st.T) if len(st)>1 else np.eye(2); self.joint_covariance=cov+self.eps*np.eye(2); self.joint_pinv=np.linalg.pinv(self.joint_covariance); self.threshold=float(np.quantile(self.score(temp_val,freq_val),self.threshold_quantile)); return self
    def standardize(self,temp,freq): return np.stack([(np.asarray(temp)-self.temp_mean)/(self.temp_std+self.eps),(np.asarray(freq)-self.freq_mean)/(self.freq_std+self.eps)],axis=-1)
    def score(self,temp,freq):
        st=self.standardize(temp,freq); scomp=np.maximum(st[:,0],st[:,1])+self.alpha*np.abs(st[:,0]-st[:,1]); d=st-self.joint_mean; smaha=np.einsum('bi,ij,bj->b',d,self.joint_pinv,d); out=self.gamma*scomp+(1-self.gamma)*smaha
        if not np.isfinite(out).all(): raise FloatingPointError('Fusion produced non-finite score')
        return out
    def to_dict(self): return {'temp_mean':self.temp_mean,'temp_std':self.temp_std,'freq_mean':self.freq_mean,'freq_std':self.freq_std,'joint_mean':self.joint_mean.tolist(),'joint_covariance':self.joint_covariance.tolist(),'alpha':self.alpha,'gamma':self.gamma,'threshold':self.threshold,'threshold_quantile':self.threshold_quantile,'calibration_mode':'fixed'}
