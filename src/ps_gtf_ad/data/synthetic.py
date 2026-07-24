from __future__ import annotations
import numpy as np
import torch
from .base import TelemetryData
from ps_gtf_ad.graph.schema import GraphMetadata, RELATION_NAMES


def make_synthetic_graph(num_nodes: int) -> GraphMetadata:
    return GraphMetadata(
        [f'node_{i}' for i in range(num_nodes)],
        torch.arange(num_nodes) % 6,
        torch.arange(num_nodes) % 6,
        torch.arange(num_nodes) % 3,
        torch.tensor([[i for i in range(num_nodes)], [(i + 1) % num_nodes for i in range(num_nodes)]], dtype=torch.long),
        torch.arange(num_nodes, dtype=torch.long) % 3,
        RELATION_NAMES,
    )


def generate_synthetic_dataset(train_points=320, val_points=180, test_points=220, num_nodes=6, seed=42) -> TelemetryData:
    rng = np.random.default_rng(seed); total = train_points + val_points + test_points
    t = np.arange(total, dtype=np.float32); base = np.sin(2*np.pi*t/48.0); vals=[]
    for i in range(num_nodes):
        vals.append(np.sin(2*np.pi*t/(32+3*i)+0.3*i) + 0.3*base + 0.05*rng.normal(size=total))
    arr = np.stack(vals, axis=1).astype(np.float32)
    labels = np.zeros(test_points, dtype=np.int64); test_start = train_points + val_points
    for start in [test_points//3, test_points//2]:
        end = min(test_points, start + 24); arr[test_start+start:test_start+end, 1] += 3.0; arr[test_start+start:test_start+end, 2] -= 2.0; labels[start:end] = 1
    return TelemetryData(arr[:train_points], arr[train_points:test_start], arr[test_start:], labels, [f'node_{i}' for i in range(num_nodes)], make_synthetic_graph(num_nodes), np.arange(test_points), 'synthetic', True)
