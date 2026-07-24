from __future__ import annotations
import numpy as np

def endpoint_scores_to_points(sequence_scores: np.ndarray, sequence_ends: np.ndarray, total_length:int) -> np.ndarray:
    out=np.zeros(total_length,dtype=np.float32); count=np.zeros(total_length,dtype=np.float32)
    for s,e in zip(sequence_scores,sequence_ends):
        if 0 <= e < total_length: out[e]+=s; count[e]+=1
    mask=count>0; out[mask]/=count[mask]; return out
