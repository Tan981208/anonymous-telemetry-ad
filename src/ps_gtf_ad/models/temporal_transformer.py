from __future__ import annotations
import torch
from torch import nn


def causal_mask(length: int, device=None) -> torch.Tensor:
    mask = torch.zeros(length, length, device=device)
    mask = mask.masked_fill(torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1), float('-inf'))
    return mask

class TemporalTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model=128, num_layers=2, num_heads=4, dim_feedforward=256, max_len=512):
        super().__init__(); self.input_dim=input_dim; self.in_proj=nn.Linear(input_dim,d_model); self.pos=nn.Parameter(torch.zeros(1,max_len,d_model))
        enc=nn.TransformerEncoderLayer(d_model=d_model,nhead=num_heads,dim_feedforward=dim_feedforward,batch_first=True,activation='gelu',dropout=0.0)
        self.encoder=nn.TransformerEncoder(enc,num_layers=num_layers); dec=nn.TransformerDecoderLayer(d_model=d_model,nhead=num_heads,dim_feedforward=dim_feedforward,batch_first=True,activation='gelu',dropout=0.0)
        self.decoder=nn.TransformerDecoder(dec,num_layers=1); self.out_proj=nn.Linear(d_model,input_dim)
    def encode(self,x:torch.Tensor,padding_mask:torch.Tensor|None=None)->torch.Tensor:
        b,t,m=x.shape; u=self.in_proj(x)+self.pos[:,:t,:]
        # Disable old PyTorch eval fast path that misinterprets batch_first masks.
        was_training = self.encoder.training
        self.encoder.train(True)
        out = self.encoder(u, mask=causal_mask(t,x.device), src_key_padding_mask=padding_mask)
        self.encoder.train(was_training)
        return out
    def predict_next(self,x:torch.Tensor):
        memory=self.encode(x); tgt_in=x[:,:-1,:]; tgt=self.in_proj(tgt_in)+self.pos[:,:tgt_in.shape[1],:]
        was_training = self.decoder.training
        self.decoder.train(True)
        dec=self.decoder(tgt,memory[:,:-1,:],tgt_mask=causal_mask(tgt.shape[1],x.device),memory_mask=causal_mask(tgt.shape[1],x.device))
        self.decoder.train(was_training)
        return self.out_proj(dec), x[:,1:,:]
    def forward(self,x:torch.Tensor):
        h=self.encode(x); pred,target=self.predict_next(x); return {'h':h,'prediction':pred,'target':target}
