"""
Minimal training pipeline tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils import wape


def test_wape_basic() -> None:
    y_true = np.array([10, 20, 30], dtype=float)
    y_pred = np.array([10, 10, 40], dtype=float)
    expected = (0 + 10 + 10) / (10 + 20 + 30)
    assert abs(wape(y_true, y_pred) - expected) < 1e-12


def test_wape_raises_on_zero_denom() -> None:
    y_true = np.array([0, 0], dtype=float)
    y_pred = np.array([0, 0], dtype=float)
    with pytest.raises(ValueError):
        wape(y_true, y_pred)
