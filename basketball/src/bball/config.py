from __future__ import annotations

from pathlib import Path

import yaml

from . import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pipeline.yaml"


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the basketball/ folder."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Load a YAML config. A top-level `base: other.yaml` (relative to this file) is loaded
    first and this file's keys are deep-merged over it."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    return _merge(load_config(path.parent / base), cfg) if base else cfg
