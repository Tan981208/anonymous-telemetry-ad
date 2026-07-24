from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .base import TelemetryData
from ps_gtf_ad.graph.loader import load_graph_metadata


def _read_values(path):
    p = Path(path)
    if p.suffix.lower() == '.npy':
        return np.load(p).astype(np.float32)
    if p.suffix.lower() == '.npz':
        return np.load(p)['values'].astype(np.float32)
    return pd.read_csv(p, header=None).to_numpy(dtype=np.float32)


def _read_labels(path):
    p = Path(path)
    if p.suffix.lower() == '.npy':
        return np.load(p).astype(np.int64)
    if p.suffix.lower() == '.npz':
        arr = np.load(p)
        return (arr['labels'] if 'labels' in arr else arr['values']).astype(np.int64)
    return pd.read_csv(p, header=None).iloc[:, -1].to_numpy(dtype=np.int64)


def load_smd(cfg: dict) -> TelemetryData:
    meta = load_graph_metadata(cfg.get('graph_path'))
    data_root = cfg.get('data_root')
    machine_id = cfg.get('machine_id')
    if data_root and machine_id:
        base = Path(data_root)
        train_path = base / 'train' / f'{machine_id}.txt'
        test_path = base / 'test' / f'{machine_id}.txt'
        label_path = base / 'test_label' / f'{machine_id}.txt'
        if not train_path.exists() or not test_path.exists() or not label_path.exists():
            raise FileNotFoundError(f'SMD official files not found for machine_id={machine_id} under {base}')
        train_all = _read_values(train_path)
        ratio = float(cfg.get('validation_ratio', 0.2))
        split = int(round(len(train_all) * (1.0 - ratio)))
        if split <= 0 or split >= len(train_all):
            raise ValueError(f'Invalid SMD validation_ratio={ratio}; train length={len(train_all)}')
        train, val = train_all[:split], train_all[split:]
        test = _read_values(test_path)
        labels = _read_labels(label_path)
    else:
        train_path, val_path, test_path, label_path = cfg.get('train_path'), cfg.get('val_path'), cfg.get('test_path'), cfg.get('label_path')
        if not train_path or not val_path or not test_path or not label_path:
            raise FileNotFoundError('smd loader requires either data_root+machine_id or train_path, val_path, test_path, label_path, and graph_path. No random graph is created for real data.')
        train, val, test = _read_values(train_path), _read_values(val_path), _read_values(test_path)
        labels = _read_labels(label_path)
    if train.shape[1] != meta.num_nodes or val.shape[1] != meta.num_nodes or test.shape[1] != meta.num_nodes:
        raise ValueError(f'Feature count must match graph metadata node count: train={train.shape}, val={val.shape}, test={test.shape}, graph_nodes={meta.num_nodes}')
    if len(labels) != len(test):
        raise ValueError(f'SMD label length {len(labels)} does not match test length {len(test)}')
    return TelemetryData(train, val, test, labels, meta.node_names, meta, dataset_name=f'smd:{machine_id or "custom"}', synthetic=False)