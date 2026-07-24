from __future__ import annotations
from pathlib import Path
import json, hashlib


def ensure_dir(path: str | Path) -> Path:
    p = Path(path); p.mkdir(parents=True, exist_ok=True); return p


def save_json(obj, path: str | Path) -> None:
    path = Path(path); ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as f: json.dump(obj, f, indent=2, ensure_ascii=False)


def save_yaml(obj, path: str | Path) -> None:
    path = Path(path); ensure_dir(path.parent)
    try:
        import yaml  # type: ignore
        text = yaml.safe_dump(obj, sort_keys=False)
    except ModuleNotFoundError:
        text = json.dumps(obj, indent=2, ensure_ascii=False)
    path.write_text(text, encoding='utf-8')


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode('utf-8')).hexdigest()
