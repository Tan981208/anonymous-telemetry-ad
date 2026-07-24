from __future__ import annotations
from torch import nn

class SpectralAutoencoder(nn.Module):
    def __init__(self, hidden:int=16):
        super().__init__(); mid=max(4,hidden//2); self.net=nn.Sequential(nn.Conv2d(3,hidden,3,padding=1),nn.GELU(),nn.Conv2d(hidden,mid,3,padding=1),nn.GELU(),nn.Conv2d(mid,hidden,3,padding=1),nn.GELU(),nn.Conv2d(hidden,2,3,padding=1))
    def forward(self,x): return self.net(x)
