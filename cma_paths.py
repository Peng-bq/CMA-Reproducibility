"""Filesystem plumbing only; experiment/model/statistical code stays in its source modules."""
from __future__ import annotations
import json
import os
from functools import lru_cache
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent

def workspace_root() -> Path:
    return Path(os.environ.get('CMA_WORKSPACE_ROOT', CODE_ROOT / 'workspace')).expanduser().resolve()

@lru_cache(maxsize=8)
def _prefixes(workspace: str, mapping: str):
    p = Path(mapping) if mapping else Path(workspace) / 'local_paths.json'
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding='utf-8'))
    return sorted(data.get('prefixes', {}).items(), key=lambda x: -len(x[0]))

def resolve_asset_path(value) -> Path:
    root = workspace_root()
    text = os.fspath(value).replace('${CMA_WORKSPACE}', str(root))
    normalized = text.replace('\\', '/')
    for old, new in _prefixes(str(root), os.environ.get('CMA_PATH_MAP', '')):
        old = old.replace('\\', '/').rstrip('/')
        if normalized == old or normalized.startswith(old + '/'):
            text = new.replace('${CMA_WORKSPACE}', str(root)) + normalized[len(old):]
            break
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = root / path
    # Sources/configuration are read from this checkout; experiment I/O goes
    # to the selected workspace. A staged exact config takes precedence.
    try:
        relative = path.relative_to(root)
    except ValueError:
        return path
    if relative.parts and relative.parts[0] in {'scripts', 'src', 'configs'}:
        source = CODE_ROOT / relative
        if source.exists() and (relative.parts[0] != 'configs' or not path.exists()):
            return source
    return path

def external_root(variable: str, fallback_relative: str) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else workspace_root() / fallback_relative
