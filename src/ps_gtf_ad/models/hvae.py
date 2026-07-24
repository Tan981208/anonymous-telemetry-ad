from __future__ import annotations
import torch
from torch import nn


def gaussian_kl(mu_q, logvar_q, mu_p=None, logvar_p=None):
    if mu_p is None: mu_p=torch.zeros_like(mu_q)
    if logvar_p is None: logvar_p=torch.zeros_like(logvar_q)
    return 0.5*(logvar_p-logvar_q+(logvar_q.exp()+(mu_q-mu_p).pow(2))/logvar_p.exp()-1).sum(dim=-1)

class HierarchicalVAE(nn.Module):
    def __init__(self,input_dim:int,hidden:int,z1_dim:int,z2_dim:int,beta1=1.0,beta2=1.0):
        super().__init__(); self.beta1=beta1; self.beta2=beta2
        self.q1=nn.Sequential(nn.Linear(input_dim,hidden),nn.GELU()); self.q1_mu=nn.Linear(hidden,z1_dim); self.q1_lv=nn.Linear(hidden,z1_dim)
        self.q2=nn.Sequential(nn.Linear(z1_dim+input_dim,hidden),nn.GELU()); self.q2_mu=nn.Linear(hidden,z2_dim); self.q2_lv=nn.Linear(hidden,z2_dim)
        self.p1=nn.Sequential(nn.Linear(z2_dim,hidden),nn.GELU()); self.p1_mu=nn.Linear(hidden,z1_dim); self.p1_lv=nn.Linear(hidden,z1_dim)
        self.ph=nn.Sequential(nn.Linear(z1_dim,hidden),nn.GELU()); self.ph_mu=nn.Linear(hidden,input_dim); self.ph_lv=nn.Linear(hidden,input_dim)
    @staticmethod
    def reparam(mu,lv): return mu + torch.randn_like(mu)*torch.exp(0.5*lv)
    def forward(self,h):
        a=self.q1(h); mu1=self.q1_mu(a); lv1=self.q1_lv(a).clamp(-8,8); z1=self.reparam(mu1,lv1)
        b=self.q2(torch.cat([z1,h],-1)); mu2=self.q2_mu(b); lv2=self.q2_lv(b).clamp(-8,8); z2=self.reparam(mu2,lv2)
        c=self.p1(z2); p1_mu=self.p1_mu(c); p1_lv=self.p1_lv(c).clamp(-8,8); d=self.ph(z1); h_mu=self.ph_mu(d); h_lv=self.ph_lv(d).clamp(-8,8)
        recon=0.5*(((h-h_mu).pow(2)/h_lv.exp())+h_lv).sum(-1); kl1=gaussian_kl(mu1,lv1,p1_mu,p1_lv); kl2=gaussian_kl(mu2,lv2); score=recon+self.beta1*kl1+self.beta2*kl2
        return {'score':score,'reconstruction_nll':recon,'kl_z1':kl1,'kl_z2':kl2,'h_mu':h_mu}
