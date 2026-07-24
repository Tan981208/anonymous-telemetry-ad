from __future__ import annotations
import numpy as np
import torch


def encode_windows(model, windows: np.ndarray, batch_size:int=64, device:str='cpu') -> np.ndarray:
    model.eval(); outs=[]
    with torch.no_grad():
        for i in range(0,len(windows),batch_size):
            q=torch.as_tensor(windows[i:i+batch_size],dtype=torch.float32,device=device); z=model.encode(q); b,n,d=z.shape; outs.append(z.reshape(b,n*d).cpu().numpy())
    return np.concatenate(outs,axis=0).astype(np.float32)
