"""Configuration loader and OTTO domain constants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

TYPE_TO_ID: dict[str, int] = {
    "clicks": 0,
    "carts": 1,
    "orders": 2,
}
ID_TO_TYPE: dict[int, str] = {v: k for k, v in TYPE_TO_ID.items()}

METRIC_WEIGHTS: dict[str, float] = {
    "clicks": 0.10,
    "carts": 0.30,
    "orders": 0.60,
}


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
