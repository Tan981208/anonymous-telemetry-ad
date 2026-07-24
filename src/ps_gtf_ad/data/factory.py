from __future__ import annotations
from .synthetic import generate_synthetic_dataset


def load_dataset(cfg: dict, seed: int = 42):
    name = cfg.get('dataset', 'synthetic')
    if name == 'synthetic':
        return generate_synthetic_dataset(cfg.get('train_points',320), cfg.get('val_points',180), cfg.get('test_points',220), cfg.get('num_nodes',6), seed)
    if name == 'wcd':
        from .wcd import load_wcd
        return load_wcd(cfg)
    if name == 'smd':
        from .smd import load_smd
        return load_smd(cfg)
    if name == 'swat':
        from .swat import load_swat
        return load_swat(cfg)
    raise ValueError(f'Unknown dataset: {name}')
