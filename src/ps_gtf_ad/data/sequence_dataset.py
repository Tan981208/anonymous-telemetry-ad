from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset


def make_embedding_sequences(embeddings: np.ndarray, context: int, labels: np.ndarray | None = None, ends: np.ndarray | None = None):
    if embeddings.ndim != 2: raise ValueError(f'embeddings must be [num_windows,M], got {embeddings.shape}')
    if len(embeddings) < context: raise ValueError('not enough embeddings for temporal context')
    starts = np.arange(0, len(embeddings)-context+1, dtype=np.int64)
    seqs = np.stack([embeddings[s:s+context] for s in starts], axis=0).astype(np.float32)
    y = None if labels is None else np.asarray([labels[s+context-1] for s in starts], dtype=np.int64)
    seq_ends = None if ends is None else np.asarray([ends[s+context-1] for s in starts], dtype=np.int64)
    return seqs, y, seq_ends

class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels: np.ndarray | None = None):
        self.sequences = torch.as_tensor(sequences, dtype=torch.float32); self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long)
    def __len__(self): return self.sequences.shape[0]
    def __getitem__(self, idx): return self.sequences[idx] if self.labels is None else (self.sequences[idx], self.labels[idx])
