"""
Feature engineering pipeline:
- Load clean daily fact table
- Build calendar, cyclical, lag and rolling features
- Save modeling dataset
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.utils import get_project_root, log, save_parquet, set_seed
from src.config_loader import load_app_config

@dataclass(frozen=True)
class FeatureConfig:
    input_path: str
    output_path: str
    lags: List[int]
    rolling_windows: List[int]
    seed: int = 42


class FeatureEngineeringPipeline:
    def __init__(self, cfg: FeatureConfig) -> None:
        self.cfg = cfg
        self.root = get_project_root()

    def run(self) -> pd.DataFrame:
        set_seed(self.cfg.seed)

        in_path = Path(self.root, self.cfg.input_path)
        out_path = Path(self.root, self.cfg.output_path)

        df = pd.read_parquet(in_path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["ProductID", "StoreID", "Date"]).reset_index(drop=True)

        required = {"ProductID", "StoreID", "Quantity", "Price_avg"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df = self._add_calendar_features(df)
        df = self._add_lags(df, self.cfg.lags)
        df = self._add_rolling(df, self.cfg.rolling_windows)

        save_parquet(df, out_path, index=False)

        log(f"Feature dataset shape: {df.shape}")
        log(f"Date range: {df['Date'].min()} -> {df['Date'].max()}")
        return df

    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["dow"] = df["Date"].dt.dayofweek
        df["month"] = df["Date"].dt.month
        df["year"] = df["Date"].dt.year
        df["dayofyear"] = df["Date"].dt.dayofyear
        df["is_weekend"] = (df["dow"] >= 5).astype(int)

        doy = df["dayofyear"].astype(float)
        df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        return df

    def _add_lags(self, df: pd.DataFrame, lags: List[int]) -> pd.DataFrame:
        df = df.copy()
        gb = df.groupby(["ProductID", "StoreID"], sort=False)["Quantity"]
        for lag in lags:
            df[f"lag_{lag}"] = gb.shift(lag)
        return df

    def _add_rolling(self, df: pd.DataFrame, windows: List[int]) -> pd.DataFrame:
        df = df.copy()
        gb = df.groupby(["ProductID", "StoreID"], sort=False)["Quantity"]
        for w in windows:
            df[f"rmean_{w}"] = gb.transform(lambda s: s.shift(1).rolling(w, min_periods=w).mean())
            df[f"rstd_{w}"] = gb.transform(lambda s: s.shift(1).rolling(w, min_periods=w).std())
        return df


def main() -> None:
    app = load_app_config()
    d = app.raw["dataset"]
    i= app.raw["inference"]
    cfg = FeatureConfig(
        input_path=d["fact_output_path"],
        output_path=i["modeling_input_path"],
        lags=[1, 7, 14],
        rolling_windows=[7, 14],
        seed=42,
    )
    FeatureEngineeringPipeline(cfg).run()


if __name__ == "__main__":
    main()
