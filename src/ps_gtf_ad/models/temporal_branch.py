from __future__ import annotations
from torch import nn
import torch.nn.functional as F
from .temporal_transformer import TemporalTransformer
from .hvae import HierarchicalVAE

class TemporalBranch(nn.Module):
    def __init__(self,input_dim:int,cfg:dict):
        super().__init__(); self.lambda_pred=float(cfg.get('lambda_pred',1.0)); self.lambda_hvae=float(cfg.get('lambda_hvae',1.0)); d=int(cfg.get('d_model',128))
        self.transformer=TemporalTransformer(input_dim,d,int(cfg.get('num_layers',2)),int(cfg.get('num_heads',4)),int(cfg.get('dim_feedforward',256)))
        self.hvae=HierarchicalVAE(d,d,int(cfg.get('z1_dim',32)),int(cfg.get('z2_dim',16)),float(cfg.get('beta1',1.0)),float(cfg.get('beta2',1.0)))
    def forward(self,o):
        tout=self.transformer(o); pred_loss=F.mse_loss(tout['prediction'],tout['target']); hv=self.hvae(tout['h'].mean(1)); loss=self.lambda_pred*pred_loss+self.lambda_hvae*hv['score'].mean()
        return {'loss':loss,'prediction_loss':pred_loss,'temporal_score':hv['score'],'reconstruction_nll':hv['reconstruction_nll'],'kl_z1':hv['kl_z1'],'kl_z2':hv['kl_z2'],'h':tout['h']}
