"""
Utility helpers for the retail demand forecasting project.

Keep this module small and reusable:
- Config loading
- Paths
- Logging
- Metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import os
import random

import numpy as np
import pandas as pd
import yaml


def get_project_root() -> Path:
    """
    Return the project root folder (assumes this file lives under <root>/src).
    """
    return Path(__file__).resolve().parents[1]


def ensure_dir(path: str | Path) -> Path:
    """
    Create directory if it doesn't exist and return Path.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """
    Load a YAML file and return a dict.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"YAML config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def env_or_default(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Read an environment variable or return default.
    """
    return os.getenv(name, default)



def log(msg: str) -> None:
    """
    Minimal logger (prints). Keep simple for a technical test.
    """
    print(f"[INFO] {msg}")



def set_seed(seed: int = 4022026) -> None:
    """
    Set seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def wape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """
    Weighted Absolute Percentage Error (WAPE).

    WAPE = sum(|y - yhat|) / sum(y)

    Notes:
    - Requires y_true sum > 0
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    denom = np.sum(y_true_arr)
    if denom <= 0:
        raise ValueError("WAPE undefined: sum(y_true) must be > 0")

    return float(np.sum(np.abs(y_true_arr - y_pred_arr)) / denom)



def save_csv(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    """
    Save a DataFrame to CSV (ensures directory).
    """
    p = Path(path)
    ensure_dir(p.parent)
    df.to_csv(p, index=index)
    log(f"Saved CSV: {p}")


def save_parquet(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    """
    Save a DataFrame to parquet (ensures directory).
    """
    p = Path(path)
    ensure_dir(p.parent)
    df.to_parquet(p, index=index)
    log(f"Saved parquet: {p}")
