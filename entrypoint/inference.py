"""
Entrypoint for inference pipeline execution.
"""

from __future__ import annotations

from src.config_loader import load_app_config
from src.pipelines.inference_pipeline import InferenceConfig, run_inference


def main() -> None:
    app = load_app_config()
    c = app.raw["inference"]

    cfg = InferenceConfig(
        modeling_input_path=c["modeling_input_path"],
        model_path=c["model_path"],
        forecast_parquet_path=c["forecast_parquet_path"],
        forecast_csv_path=c["forecast_csv_path"],
        start_date=c.get("start_date", "2026-01-01"),
        end_date=c.get("end_date", "2026-12-31"),
        annual_inflation=c.get("annual_inflation", 0.03),
    )
    run_inference(cfg)


if __name__ == "__main__":
    main()
