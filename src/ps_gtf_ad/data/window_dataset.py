from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset


def standardize_from_train(train: np.ndarray, *arrays: np.ndarray, eps: float = 1e-8):
    mean = train.mean(axis=0, keepdims=True); std = train.std(axis=0, keepdims=True); const = std < eps
    std = np.where(const, 1.0, std); return [(a - mean) / std for a in arrays], {'mean': mean.squeeze(0), 'std': std.squeeze(0), 'constant_feature': const.squeeze(0)}


def make_windows(values: np.ndarray, length: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    if values.ndim != 2: raise ValueError(f'values must be [T,N], got {values.shape}')
    t,n = values.shape
    if t < length: raise ValueError(f'not enough time points T={t} for window length {length}')
    starts = np.arange(0, t-length+1, stride, dtype=np.int64)
    windows = np.stack([values[s:s+length].T for s in starts], axis=0).astype(np.float32)
    return windows, starts + length - 1


def make_window_labels(point_labels: np.ndarray, ends: np.ndarray, length: int, alignment: str = 'endpoint') -> np.ndarray:
    out=[]
    for e in ends:
        s=max(0, int(e)-length+1)
        if alignment == 'endpoint': out.append(int(point_labels[int(e)]))
        elif alignment == 'any_in_window': out.append(int(point_labels[s:int(e)+1].max()))
        elif alignment == 'majority': out.append(int(point_labels[s:int(e)+1].mean() >= 0.5))
        else: raise ValueError(f'Unknown label_alignment: {alignment}')
    return np.asarray(out, dtype=np.int64)

class WindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, labels: np.ndarray | None = None):
        self.windows = torch.as_tensor(windows, dtype=torch.float32); self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long)
    def __len__(self): return self.windows.shape[0]
    def __getitem__(self, idx): return self.windows[idx] if self.labels is None else (self.windows[idx], self.labels[idx])
