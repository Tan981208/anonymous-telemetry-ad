from __future__ import annotations
from pathlib import Path
from typing import Any
import copy


def _parse_scalar(v: str):
    v = v.strip()
    if v in {'null', 'None', '~'}: return None
    if v in {'true', 'True'}: return True
    if v in {'false', 'False'}: return False
    if v.startswith('[') and v.endswith(']'):
        inner = v[1:-1].strip()
        return [] if not inner else [x.strip().strip('"\'') for x in inner.split(',')]
    try:
        if any(c in v for c in ['.', 'e', 'E']): return float(v)
        return int(v)
    except ValueError:
        return v.strip('"\'')


def _simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}; stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith('#'): continue
        indent = len(raw) - len(raw.lstrip(' ')); line = raw.strip()
        if ':' not in line: continue
        key, val = line.split(':', 1); key = key.strip().lstrip('﻿'); val = val.strip()
        while stack and indent <= stack[-1][0]: stack.pop()
        parent = stack[-1][1]
        if val == '':
            parent[key] = {}; stack.append((indent, parent[key]))
        else:
            parent[key] = _parse_scalar(val)
    return root


def _load_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding='utf-8')
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ModuleNotFoundError:
        return _simple_yaml(text)


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict): out[k] = deep_update(out[k], v)
        else: out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path); cfg = _load_yaml(path); include = cfg.pop('include', None)
    if include: return deep_update(load_config((path.parent / include).resolve()), cfg)
    return cfg


def resolve_device(device: str) -> str:
    if device == 'auto':
        import torch
        if not torch.cuda.is_available():
            return 'cpu'
        try:
            probe = torch.randn(2, 8, 4, device='cuda')
            fc = torch.fft.rfft(probe, dim=1)
            _ = fc.abs().pow(2).sum()
            return 'cuda'
        except RuntimeError:
            return 'cpu'
    return device



