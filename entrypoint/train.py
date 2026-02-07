"""
Entrypoint for training pipeline execution.
"""

from __future__ import annotations

from src.config_loader import load_app_config
from src.pipelines.training_pipeline import TrainingConfig, run_training


def main() -> None:
    app = load_app_config()
    c = app.raw["training"]

    cfg = TrainingConfig(
        input_path=c["input_path"],
        model_output_path=c["model_output_path"],
        valid_pred_output_path=c["valid_pred_output_path"],
        metrics_output_path=c["metrics_output_path"],
        baseline_output_path=c["baseline_output_path"],
        train_end_date=c["train_end_date"],
        valid_start_date=c["valid_start_date"],
        valid_end_date=c["valid_end_date"],
        seed=c.get("seed", 42),
        num_boost_round=c.get("num_boost_round", 500),
        early_stopping_rounds=c.get("early_stopping_rounds", 50),
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
