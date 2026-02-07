"""
Dataset creation pipeline:
- Load raw transactional data
- Clean and type columns
- Aggregate to daily ProductID-StoreID level
- Build dimension tables
- Save preprocessed artifacts
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils import get_project_root, log, save_csv, save_parquet


@dataclass(frozen=True)
class DatasetConfig:
    raw_input_path: str
    fact_output_path: str
    dim_product_path: str
    dim_store_path: str
    dim_calendar_path: str


class MakeDatasetPipeline:
    def __init__(self, cfg: DatasetConfig) -> None:
        self.cfg = cfg
        self.root = get_project_root()

    def run(self) -> pd.DataFrame:
        df = self._load_raw()
        fact = self._build_fact(df)
        self._build_dims(fact)
        return fact

    def _load_raw(self) -> pd.DataFrame:
        path = Path(self.root, self.cfg.raw_input_path)
        df = pd.read_csv(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df["Quantity"] = df["Quantity"].astype(float)
        df["Price"] = df["Price"].astype(float)
        return df

    def _build_fact(self, df: pd.DataFrame) -> pd.DataFrame:
        fact = (
            df.groupby(
                ["Date", "ProductID", "StoreID", "ProductName"],
                as_index=False,
            )
            .agg(
                Quantity=("Quantity", "sum"),
                Revenue=("Price", lambda x: (x * df.loc[x.index, "Quantity"]).sum()),
                TxnRows=("Quantity", "count"),
                Price_avg=("Price", "mean"),
            )
        )

        fact = fact.sort_values(["ProductID", "StoreID", "Date"]).reset_index(drop=True)

        out_path = Path(self.root, self.cfg.fact_output_path)
        save_parquet(fact, out_path, index=False)

        log(f"Fact shape: {fact.shape}")
        log(f"Fact date range: {fact['Date'].min()} -> {fact['Date'].max()}")

        return fact

    def _build_dims(self, fact: pd.DataFrame) -> None:
        dim_product = (
            fact[["ProductID", "ProductName"]]
            .drop_duplicates()
            .sort_values("ProductID")
            .reset_index(drop=True)
        )

        dim_store = (
            fact[["StoreID"]]
            .drop_duplicates()
            .sort_values("StoreID")
            .reset_index(drop=True)
        )

        calendar = (
            fact[["Date"]]
            .drop_duplicates()
            .sort_values("Date")
            .assign(
                dow=lambda d: d["Date"].dt.dayofweek,
                week=lambda d: d["Date"].dt.isocalendar().week.astype(int),
                month=lambda d: d["Date"].dt.month,
                year=lambda d: d["Date"].dt.year,
                dayofyear=lambda d: d["Date"].dt.dayofyear,
            )
            .reset_index(drop=True)
        )

        save_csv(dim_product, Path(self.root, self.cfg.dim_product_path), index=False)
        save_csv(dim_store, Path(self.root, self.cfg.dim_store_path), index=False)
        save_csv(calendar, Path(self.root, self.cfg.dim_calendar_path), index=False)

        log("Dimension tables saved")