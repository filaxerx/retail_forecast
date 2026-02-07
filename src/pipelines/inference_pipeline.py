"""
Inference pipeline:
- Load trained LightGBM model
- Load modeling dataset (to get last state per series)
- Produce recursive daily forecast for 2026 (ProductID-StoreID-Day)
- Save forecast outputs
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.utils import get_project_root, log, save_csv, save_parquet


@dataclass(frozen=True)
class InferenceConfig:
    modeling_input_path: str
    model_path: str
    forecast_parquet_path: str
    forecast_csv_path: str
    start_date: str = "2026-01-01"
    end_date: str = "2026-12-31"
    annual_inflation: float = 0.03
    feature_cols: Tuple[str, ...] = (
        "Price_avg",
        "dow",
        "month",
        "dayofyear",
        "is_weekend",
        "doy_sin",
        "doy_cos",
        "lag_1",
        "lag_7",
        "lag_14",
        "rmean_7",
        "rstd_7",
        "rmean_14",
        "rstd_14",
    )


def _calendar_row(d: pd.Timestamp) -> Dict[str, float]:
    dow = d.dayofweek
    dayofyear = d.timetuple().tm_yday
    return {
        "dow": float(dow),
        "month": float(d.month),
        "dayofyear": float(dayofyear),
        "is_weekend": float(int(dow >= 5)),
        "doy_sin": float(np.sin(2 * np.pi * dayofyear / 365.25)),
        "doy_cos": float(np.cos(2 * np.pi * dayofyear / 365.25)),
    }


def run_inference(cfg: InferenceConfig) -> pd.DataFrame:
    root = get_project_root()
    model_path = Path(root, cfg.model_path)
    data_path = Path(root, cfg.modeling_input_path)

    model = lgb.Booster(model_file=str(model_path))
    df = pd.read_parquet(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["ProductID", "StoreID", "Date"]).reset_index(drop=True)

    last_state = (
        df.groupby(["ProductID", "StoreID"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    forecast_dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    daily_inflation = (1 + cfg.annual_inflation) ** (1 / 365) - 1

    rows = []
    for _, r in last_state.iterrows():
        state = {
            "ProductID": r["ProductID"],
            "StoreID": r["StoreID"],
            "Quantity": float(r["Quantity"]),
            "Price_avg": float(r["Price_avg"]),
            "lag_7": float(r.get("lag_7", np.nan)),
            "lag_14": float(r.get("lag_14", np.nan)),
            "rmean_7": float(r.get("rmean_7", np.nan)),
            "rstd_7": float(r.get("rstd_7", np.nan)),
            "rmean_14": float(r.get("rmean_14", np.nan)),
            "rstd_14": float(r.get("rstd_14", np.nan)),
        }

        for d in forecast_dates:
            cal = _calendar_row(d)
            price = state["Price_avg"] * (1 + daily_inflation)

            x = {
                "Price_avg": float(price),
                "lag_1": float(state["Quantity"]),
                "lag_7": float(state["lag_7"]),
                "lag_14": float(state["lag_14"]),
                "rmean_7": float(state["rmean_7"]),
                "rstd_7": float(state["rstd_7"]),
                "rmean_14": float(state["rmean_14"]),
                "rstd_14": float(state["rstd_14"]),
                **cal,
            }

            X_row = pd.DataFrame([x], columns=list(cfg.feature_cols)).astype(float)
            yhat = float(model.predict(X_row)[0])
            yhat = max(yhat, 0.0)

            rows.append(
                {
                    "Date": d,
                    "ProductID": state["ProductID"],
                    "StoreID": state["StoreID"],
                    "Quantity_forecast": yhat,
                    "Price_forecast": float(price),
                    "model": "LightGBM",
                }
            )

            state["lag_14"] = state["lag_7"]
            state["lag_7"] = state["Quantity"]
            state["Quantity"] = yhat
            state["Price_avg"] = price

            if np.isfinite(state["rmean_7"]):
                state["rmean_7"] = state["rmean_7"]
            if np.isfinite(state["rstd_7"]):
                state["rstd_7"] = state["rstd_7"]
            if np.isfinite(state["rmean_14"]):
                state["rmean_14"] = state["rmean_14"]
            if np.isfinite(state["rstd_14"]):
                state["rstd_14"] = state["rstd_14"]

    forecast = pd.DataFrame(rows)
    save_parquet(forecast, Path(root, cfg.forecast_parquet_path), index=False)
    save_csv(forecast, Path(root, cfg.forecast_csv_path), index=False)

    log(f"Forecast shape: {forecast.shape}")
    log(f"Forecast range: {forecast['Date'].min()} -> {forecast['Date'].max()}")

    return forecast