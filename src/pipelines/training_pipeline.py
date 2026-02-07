"""
Training pipeline:
- Load modeling dataset
- Time-based train/validation split
- Baselines (lag7, rmean7)
- Train LightGBM with early stopping
- Evaluate WAPE
- Save model, predictions, and metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.utils import get_project_root, log, save_csv, save_parquet, set_seed, wape


@dataclass(frozen=True)
class TrainingConfig:
    input_path: str
    model_output_path: str
    valid_pred_output_path: str
    metrics_output_path: str
    baseline_output_path: str
    train_end_date: str
    valid_start_date: str
    valid_end_date: str
    target_col: str = "Quantity"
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
    seed: int = 42
    num_boost_round: int = 500
    early_stopping_rounds: int = 50


def _split_time(
    df: pd.DataFrame,
    train_end: pd.Timestamp,
    valid_start: pd.Timestamp,
    valid_end: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[(df["Date"] <= train_end)].copy()
    valid_df = df[(df["Date"] >= valid_start) & (df["Date"] <= valid_end)].copy()
    return train_df, valid_df


def _baseline_lag7(valid_df: pd.DataFrame) -> Tuple[pd.Series, float]:
    dfv = valid_df.dropna(subset=["lag_7", "Quantity"]).copy()
    pred = dfv["lag_7"].astype(float)
    score = wape(dfv["Quantity"].astype(float), pred)
    return pred, score


def _baseline_rmean7(valid_df: pd.DataFrame) -> Tuple[pd.Series, float]:
    dfv = valid_df.dropna(subset=["rmean_7", "Quantity"]).copy()
    pred = dfv["rmean_7"].astype(float)
    score = wape(dfv["Quantity"].astype(float), pred)
    return pred, score


def _make_lgb_datasets(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: Tuple[str, ...],
    target_col: str,
) -> Tuple[lgb.Dataset, lgb.Dataset, np.ndarray, np.ndarray]:
    X_train = train_df.loc[:, feature_cols].astype(float)
    y_train = train_df[target_col].astype(float).values
    X_valid = valid_df.loc[:, feature_cols].astype(float)
    y_valid = valid_df[target_col].astype(float).values

    lgb_train = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
    lgb_valid = lgb.Dataset(X_valid, label=y_valid, free_raw_data=False)
    return lgb_train, lgb_valid, y_train, y_valid


def run_training(cfg: TrainingConfig) -> Dict[str, float]:
    set_seed(cfg.seed)

    root = get_project_root()
    in_path = Path(root, cfg.input_path)

    df = pd.read_parquet(in_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["ProductID", "StoreID", "Date"]).reset_index(drop=True)

    train_end = pd.Timestamp(cfg.train_end_date)
    valid_start = pd.Timestamp(cfg.valid_start_date)
    valid_end = pd.Timestamp(cfg.valid_end_date)

    train_df, valid_df = _split_time(df, train_end, valid_start, valid_end)

    log(f"Train rows: {len(train_df)} | Valid rows: {len(valid_df)}")
    log(f"Train range: {train_df['Date'].min()} -> {train_df['Date'].max()}")
    log(f"Valid range: {valid_df['Date'].min()} -> {valid_df['Date'].max()}")

    _, wape_lag7 = _baseline_lag7(valid_df)
    _, wape_rmean7 = _baseline_rmean7(valid_df)

    baseline_df = pd.DataFrame(
        [
            {"model": "Lag 7 (same weekday)", "wape": wape_lag7},
            {"model": "Rolling Mean 7 (rmean_7)", "wape": wape_rmean7},
        ]
    )
    save_csv(baseline_df, Path(root, cfg.baseline_output_path), index=False)

    subset_cols = list(cfg.feature_cols) + [cfg.target_col]

    train_df_model = train_df.dropna(subset=subset_cols).copy()
    valid_df_model = valid_df.dropna(subset=subset_cols).copy()

    lgb_train, lgb_valid, _, y_valid = _make_lgb_datasets(
        train_df_model, valid_df_model, cfg.feature_cols, cfg.target_col
    )

    params = {
        "objective": "regression",
        "metric": "l2",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": cfg.seed,
        "verbosity": -1,
    }

    model = lgb.train(
        params=params,
        train_set=lgb_train,
        num_boost_round=cfg.num_boost_round,
        valid_sets=[lgb_train, lgb_valid],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds),
            lgb.log_evaluation(period=50),
        ],
    )

    y_pred_valid = model.predict(valid_df_model.loc[:, cfg.feature_cols].astype(float), num_iteration=model.best_iteration)
    wape_lgb = wape(y_valid, y_pred_valid)

    improvement_vs_rmean7 = (wape_rmean7 - wape_lgb) / wape_rmean7 if wape_rmean7 > 0 else np.nan

    metrics = {
        "wape_lag7": float(wape_lag7),
        "wape_rmean7": float(wape_rmean7),
        "wape_lgb": float(wape_lgb),
        "improvement_vs_rmean7": float(improvement_vs_rmean7),
        "best_iteration": float(model.best_iteration),
    }

    metrics_df = pd.DataFrame(
        [
            {"model": "Lag 7 (same weekday)", "wape": metrics["wape_lag7"], "improvement_vs_rmean7": metrics["wape_lag7"] - metrics["wape_rmean7"]},
            {"model": "Rolling Mean 7 (rmean_7)", "wape": metrics["wape_rmean7"], "improvement_vs_rmean7": 0.0},
            {"model": f"LightGBM (best_iter={int(metrics['best_iteration'])})", "wape": metrics["wape_lgb"], "improvement_vs_rmean7": metrics["improvement_vs_rmean7"]},
        ]
    )
    save_csv(metrics_df, Path(root, cfg.metrics_output_path), index=False)

    valid_pred = valid_df_model.loc[:, ["Date", "ProductID", "StoreID"]].copy()
    valid_pred["Quantity_real"] = valid_df_model[cfg.target_col].astype(float).values
    valid_pred["Quantity_pred"] = y_pred_valid.astype(float)
    valid_pred["set_type"] = "validation"
    valid_pred["model"] = "LightGBM"
    save_parquet(valid_pred, Path(root, cfg.valid_pred_output_path), index=False)

    model_path = Path(root, cfg.model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    log(f"Saved model: {model_path}")
    log(f"LightGBM WAPE: {metrics['wape_lgb']:.4f}")

    return metrics