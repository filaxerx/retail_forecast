"""
Entrypoint for dataset creation pipeline.
"""

from __future__ import annotations

from src.config_loader import load_app_config
from src.pipelines.make_dataset_pipeline import DatasetConfig, MakeDatasetPipeline


def main() -> None:
    app = load_app_config()
    c = app.raw["dataset"]

    cfg = DatasetConfig(
        raw_input_path=c["raw_input_path"],
        fact_output_path=c["fact_output_path"],
        dim_product_path=c["dim_product_path"],
        dim_store_path=c["dim_store_path"],
        dim_calendar_path=c["dim_calendar_path"],
    )

    MakeDatasetPipeline(cfg).run()


if __name__ == "__main__":
    main()
