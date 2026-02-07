"""
Config loader for dev/prod YAML files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from src.utils import env_or_default, get_project_root, load_yaml


@dataclass(frozen=True)
class AppConfig:
    env: str
    raw: Dict[str, Any]
    path: Path


def load_app_config() -> AppConfig:
    env = (env_or_default("APP_ENV", "dev") or "dev").strip().lower()
    root = get_project_root()
    cfg_path = root / "config" / f"{env}.yaml"
    raw = load_yaml(cfg_path)
    return AppConfig(env=env, raw=raw, path=cfg_path)
