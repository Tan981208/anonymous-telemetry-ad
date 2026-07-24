from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .base import TelemetryData
from ps_gtf_ad.graph.loader import load_graph_metadata


def load_wcd(cfg: dict) -> TelemetryData:
    meta = load_graph_metadata(cfg.get('graph_path'))
    train_path, val_path, test_path, label_path = cfg.get('train_path'), cfg.get('val_path'), cfg.get('test_path'), cfg.get('label_path')
    if not train_path or not val_path or not test_path or not label_path:
        raise FileNotFoundError('wcd loader requires train_path, val_path, test_path, label_path, and graph_path. No random graph is created for real data.')
    def read_values(path):
        p=Path(path)
        if p.suffix.lower()=='.npy': return np.load(p).astype(np.float32)
        if p.suffix.lower()=='.npz': return np.load(p)['values'].astype(np.float32)
        df = pd.read_csv(p)
        feature_columns = cfg.get('feature_columns')
        drop_columns = set(cfg.get('drop_columns') or [])
        label_column = cfg.get('label_column') or cfg.get('stalling_label_column')
        if label_column:
            drop_columns.add(label_column)
        if feature_columns:
            missing = [c for c in feature_columns if c not in df.columns]
            if missing:
                raise ValueError(f'Configured WCD feature columns missing: {missing}')
            use = df[feature_columns]
        else:
            use = df.drop(columns=[c for c in drop_columns if c in df.columns], errors='ignore').select_dtypes(include=['number'])
        if label_column and label_column in use.columns:
            raise ValueError('WCD stalling label column is still present in input features')
        return use.to_numpy(dtype=np.float32)
    train, val, test = read_values(train_path), read_values(val_path), read_values(test_path)
    labels = np.load(label_path).astype(np.int64) if str(label_path).lower().endswith('.npy') else pd.read_csv(label_path).iloc[:, -1].to_numpy(dtype=np.int64)
    if train.shape[1] != meta.num_nodes or val.shape[1] != meta.num_nodes or test.shape[1] != meta.num_nodes: raise ValueError('Feature count must match graph metadata node count')
    return TelemetryData(train, val, test, labels, meta.node_names, meta, dataset_name='wcd', synthetic=False)

