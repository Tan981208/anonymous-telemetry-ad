from __future__ import annotations
import numpy as np
from ps_gtf_ad.graph.schema import GraphMetadata

def edge_scores(q: np.ndarray, q_hat: np.ndarray, meta: GraphMetadata, omega: np.ndarray | None = None):
    src=meta.edge_index[0].cpu().numpy(); dst=meta.edge_index[1].cpu().numpy(); et=meta.edge_type.cpu().numpy(); omega=np.ones(meta.num_relations,dtype=np.float32) if omega is None else omega; scores=[]
    for s,d,r in zip(src,dst,et): scores.append(omega[r]*np.linalg.norm((q[d]-q[s])-(q_hat[d]-q_hat[s])))
    return np.asarray(scores,dtype=np.float32)
