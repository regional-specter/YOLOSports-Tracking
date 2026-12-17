from __future__ import annotations

from pathlib import Path

import yaml

from . import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pipeline.yaml"


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the basketball/ folder."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
