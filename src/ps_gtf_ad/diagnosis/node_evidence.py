from __future__ import annotations
import numpy as np

def node_scores(q: np.ndarray, q_hat: np.ndarray):
    diff=q-q_hat; return np.linalg.norm(diff,axis=-1), (diff**2).mean(axis=-1)
