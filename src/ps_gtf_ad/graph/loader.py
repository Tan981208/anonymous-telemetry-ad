from __future__ import annotations
from pathlib import Path
import torch
from .schema import GraphMetadata, LAYER_NAMES, CATEGORY_NAMES, ADJUSTABILITY_NAMES, RELATION_NAMES
from .validator import validate_graph_metadata


def _simple_yaml(text: str) -> dict:
    data = {'nodes': [], 'edges': []}; current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'): continue
        if line.startswith('relation_names:'):
            inner = line.split(':',1)[1].strip().strip('[]')
            data['relation_names'] = [x.strip() for x in inner.split(',') if x.strip()]
        elif line == 'nodes:': current = 'nodes'
        elif line == 'edges:': current = 'edges'
        elif line.startswith('-') and current:
            item = line[1:].strip().strip('{}')
            row = {}
            for part in item.split(','):
                if ':' in part:
                    k,v = part.split(':',1); row[k.strip()] = v.strip()
            data[current].append(row)
    return data


def _load_yaml(path: Path) -> dict:
    text = path.read_text(encoding='utf-8')
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ModuleNotFoundError:
        return _simple_yaml(text)


def _id(name: str, names: list[str]) -> int:
    if name not in names: raise ValueError(f'Unknown metadata value {name!r}; expected one of {names}')
    return names.index(name)


def load_graph_metadata(path: str | Path) -> GraphMetadata:
    path = Path(path)
    if not path.exists(): raise FileNotFoundError(f'Graph metadata file not found: {path}. Real datasets require explicit graph metadata.')
    data = _load_yaml(path); rels = list(data.get('relation_names', RELATION_NAMES)); nodes = data.get('nodes', [])
    names = [n['name'] for n in nodes]; name_to_i = {n:i for i,n in enumerate(names)}
    layer = torch.tensor([_id(n.get('layer','Transport'), LAYER_NAMES) for n in nodes], dtype=torch.long)
    cat = torch.tensor([_id(n.get('category','other'), CATEGORY_NAMES) for n in nodes], dtype=torch.long)
    adj = torch.tensor([_id(n.get('adjustability','unknown'), ADJUSTABILITY_NAMES) for n in nodes], dtype=torch.long)
    pairs=[]; types=[]
    for e in data.get('edges', []):
        pairs.append([name_to_i[e['source']], name_to_i[e['target']]]); types.append(_id(e['type'], rels))
    edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous() if pairs else torch.empty((2,0), dtype=torch.long)
    edge_type = torch.tensor(types, dtype=torch.long) if types else torch.empty((0,), dtype=torch.long)
    meta = GraphMetadata(names, layer, cat, adj, edge_index, edge_type, rels); validate_graph_metadata(meta); return meta
