from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .spectral_regime import SpectralRegimeBank
from .spectral_autoencoder import SpectralAutoencoder


def spectral_energy_q(o: torch.Tensor, eps=1e-8):
    # [ENGINEERING] Some Windows/CUDA builds fail to JIT complex FFT kernels for
    # newer GPU architectures. The spectral branch consumes frozen graph
    # embeddings, so FFT gradients w.r.t. the input are not required.
    if o.is_cuda:
        try:
            fc = torch.fft.rfft(o, dim=1)
        except RuntimeError as exc:
            if "nvrtc" not in str(exc).lower() and "gpu-architecture" not in str(exc).lower():
                raise
            fc = torch.fft.rfft(o.detach().cpu(), dim=1).to(o.device)
    else:
        fc = torch.fft.rfft(o, dim=1)
    power = fc.abs().pow(2).sum(dim=2)
    q = power / (power.sum(dim=1, keepdim=True) + eps)
    return fc, q

class SpectralBranch(nn.Module):
    def __init__(self,cfg:dict,seed:int=42):
        super().__init__(); self.cfg=cfg; self.bank=SpectralRegimeBank(int(cfg.get('num_regimes',3)),int(cfg.get('dominant_frequencies',30)),seed); self.autoencoders=nn.ModuleList(); self.lambda_c=float(cfg.get('lambda_c',1.0)); self.lambda_r=float(cfg.get('lambda_r',1.0))
    def fit_regimes(self,train_o:np.ndarray):
        with torch.no_grad(): _,q=spectral_energy_q(torch.as_tensor(train_o,dtype=torch.float32))
        self.bank.fit(q.cpu().numpy()); self.autoencoders=nn.ModuleList([SpectralAutoencoder() for _ in range(self.bank.num_regimes)])
    def _selected_input(self,fc,idx):
        sel=fc[:,idx,:].permute(0,2,1); return torch.stack([sel.abs(),sel.real,sel.imag],dim=1).float(), sel
    def score_all_regimes(self,o):
        fc,q=spectral_energy_q(o); b,t,m=o.shape; f=fc.shape[1]; scores=[]; recons=[]; confs=[]
        for p,idx in enumerate(self.bank.omega):
            x,target=self._selected_input(fc,idx); pred=self.autoencoders[p](x); chat=torch.complex(pred[:,0],pred[:,1]); full=torch.zeros((b,m,f),dtype=torch.complex64,device=o.device); full[:,:,torch.as_tensor(idx,device=o.device)]=chat
            full[:,:,0]=torch.complex(full[:,:,0].real,torch.zeros_like(full[:,:,0].real))
            if t%2==0: full[:,:,-1]=torch.complex(full[:,:,-1].real,torch.zeros_like(full[:,:,-1].real))
            recon=torch.fft.irfft(full.permute(0,2,1),n=t,dim=1); rfreq=(o-recon).pow(2).mean(dim=(1,2)); conf=q[:,torch.as_tensor(idx,device=o.device)].sum(dim=1); score=self.lambda_c*(-torch.log(conf+1e-8))+self.lambda_r*rfreq
            scores.append(score); recons.append(rfreq); confs.append(conf)
        all_scores=torch.stack(scores,dim=1)
        return {'frequency_score_raw':all_scores.min(dim=1).values,'all_regime_scores':all_scores,'all_reconstruction_errors':torch.stack(recons,dim=1),'all_confidences':torch.stack(confs,dim=1),'selected_regime':all_scores.argmin(dim=1)}
    def training_loss(self, o: torch.Tensor) -> torch.Tensor:
        fc, q = spectral_energy_q(o)
        assignments = torch.as_tensor(self.bank.predict(q.detach().cpu().numpy()), dtype=torch.long, device=o.device)
        losses = []
        for p, idx in enumerate(self.bank.omega):
            mask = assignments == p
            if not bool(mask.any()):
                continue
            x, target = self._selected_input(fc[mask], idx)
            pred = self.autoencoders[p](x)
            losses.append((pred[:, 0].sub(target.real.float()).pow(2).mean() + pred[:, 1].sub(target.imag.float()).pow(2).mean()))
        if not losses:
            raise RuntimeError('No spectral regime received samples in this batch')
        return torch.stack(losses).mean()

    def forward(self,o): return self.score_all_regimes(o)



