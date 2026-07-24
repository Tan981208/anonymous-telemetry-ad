from __future__ import annotations
import numpy as np

def zscore_stats(values: np.ndarray): return {'mean': float(np.mean(values)), 'std': float(np.std(values) or 1.0)}
def apply_zscore(values: np.ndarray, stats: dict, eps=1e-8): return (values - stats['mean']) / (stats['std'] + eps)
def quantile_threshold(normal_scores: np.ndarray, q: float):
    if normal_scores.size == 0: raise ValueError('normal_scores is empty')
    return float(np.quantile(normal_scores, q))
