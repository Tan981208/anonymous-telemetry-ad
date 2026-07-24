from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .base import TelemetryData
from ps_gtf_ad.graph.loader import load_graph_metadata


def _read_values(path, cfg: dict):
    p = Path(path)
    if p.suffix.lower() == '.npy':
        return np.load(p).astype(np.float32)
    if p.suffix.lower() == '.npz':
        return np.load(p)['values'].astype(np.float32)
    df = pd.read_csv(p)
    feature_columns = cfg.get('feature_columns')
    label_column = cfg.get('label_column', 'label')
    time_column = cfg.get('time_column', 't_stamp')
    drop = {label_column, time_column}
    if feature_columns:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f'Configured SWaT feature columns missing: {missing[:10]}')
        use = df[feature_columns]
    else:
        use = df.drop(columns=[c for c in drop if c in df.columns], errors='ignore').select_dtypes(include=['number'])
    if label_column in use.columns:
        raise ValueError('SWaT label column is still present in input features')
    return use.to_numpy(dtype=np.float32)


def _read_labels(path, cfg: dict):
    p = Path(path)
    if p.suffix.lower() == '.npy':
        return np.load(p).astype(np.int64)
    if p.suffix.lower() == '.npz':
        arr = np.load(p)
        return (arr['labels'] if 'labels' in arr else arr['values']).astype(np.int64)
    label_column = cfg.get('label_column', 'label')
    df = pd.read_csv(p)
    if label_column in df.columns:
        return df[label_column].to_numpy(dtype=np.int64)
    return df.iloc[:, -1].to_numpy(dtype=np.int64)


def load_swat(cfg: dict) -> TelemetryData:
    meta = load_graph_metadata(cfg.get('graph_path'))
    data_path = cfg.get('data_path')
    if data_path:
        values = _read_values(data_path, cfg)
        labels_all = _read_labels(data_path, cfg)
        train_start = int(cfg.get('train_row_start', 0)); train_end = int(cfg.get('train_row_end', 0))
        test_start = int(cfg.get('test_row_start', train_end)); test_end = int(cfg.get('test_row_end', len(values)))
        if not (0 <= train_start < train_end <= test_start < test_end <= len(values)):
            raise ValueError(f'Invalid SWaT row split: train=({train_start},{train_end}), test=({test_start},{test_end}), len={len(values)}')
        train_all = values[train_start:train_end]
        ratio = float(cfg.get('validation_ratio', 0.2))
        split = int(round(len(train_all) * (1.0 - ratio)))
        if split <= 0 or split >= len(train_all):
            raise ValueError(f'Invalid validation_ratio={ratio}; train length={len(train_all)}')
        train, val = train_all[:split], train_all[split:]
        test = values[test_start:test_end]
        labels = labels_all[test_start:test_end]
    else:
        train_path, val_path, test_path, label_path = cfg.get('train_path'), cfg.get('val_path'), cfg.get('test_path'), cfg.get('label_path')
        if not train_path or not val_path or not test_path or not label_path:
            raise FileNotFoundError('swat loader requires data_path+row splits or train_path, val_path, test_path, label_path, and graph_path. No random graph is created for real data.')
        train, val, test = _read_values(train_path, cfg), _read_values(val_path, cfg), _read_values(test_path, cfg)
        labels = _read_labels(label_path, cfg)
    if train.shape[1] != meta.num_nodes or val.shape[1] != meta.num_nodes or test.shape[1] != meta.num_nodes:
        raise ValueError(f'Feature count must match graph metadata node count: train={train.shape}, val={val.shape}, test={test.shape}, graph_nodes={meta.num_nodes}')
    if len(labels) != len(test):
        raise ValueError(f'SWaT label length {len(labels)} does not match test length {len(test)}')
    return TelemetryData(train, val, test, labels, meta.node_names, meta, dataset_name=cfg.get('dataset_id','swat'), synthetic=False)