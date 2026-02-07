# Retail Demand Forecasting – 2026

## Project Overview

This project implements an **end-to-end demand forecasting solution** for a multinational food retail company operating in the United States.
The objective is to **anticipate daily demand at ProductID–StoreID level with a 12-month horizon (2026)** to support **production, inventory, and logistics planning**.

The solution is fully **reproducible**, **environment-driven**, and designed with **production-ready pipelines** rather than ad-hoc notebooks.

## Business Problem

* Forecast daily demand for all products and stores
* Horizon: **12 months (2026)**
* Granularity: **Date × ProductID × StoreID**
* Prices assumed in USD
* Inflation considered during forecast generation
* Outputs must support **Business Intelligence (Power BI)** consumption


## Solution Summary

The project delivers:

* Cleaned and aggregated daily sales data
* Feature-engineered modeling dataset
* Baseline models for benchmarking
* A LightGBM forecasting model with improved accuracy
* Historical validation predictions
* Full 2026 daily forecasts
* A BI-ready dataset for visualization
* Reproducible pipelines with environment-based configuration

## Repository Structure

```
.
├── config/
│   ├── dev.yaml
│   └── prod.yaml
│
├── data/
│   ├── 01_raw/
│   ├── 02_preprocessed/
│   ├── 03_features/
│   ├── 04_predictions/
│   ├── 05_bi/
│   └── 06_metrics/
│
├── entrypoint/
│   ├── dataset.py
│   ├── train.py
│   └── inference.py
│
├── src/
│   ├── utils.py
│   ├── config_loader.py
│   └── pipelines/
│       ├── make_dataset_pipeline.py
│       ├── feature_eng_pipeline.py
│       ├── training_pipeline.py
│       ├── inference_pipeline.py
│       └── __init__.py
│
├── tests/
│   └── test_training.py
│
├── notebooks/
│   ├── 01_eda_cleaning.ipynb
│   ├── 02_validation_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling_forecast.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```
## Data Description

**Input (Raw):**

* `Date`: transaction date
* `ProductID`: unique product identifier
* `StoreID`: unique store identifier
* `ProductName`: product name
* `Quantity`: units sold
* `Price`: unit price (USD)

**Derived:**

* Daily aggregation per ProductID–StoreID
* Revenue, average price, transaction count
* Calendar features (dow, month, seasonality)
* Lag and rolling statistics

## Modeling Approach

### Baselines

* Lag-7 (same weekday)
* Rolling Mean 7

### Final Model

* **LightGBM regression**
* Trained with temporal split
* Features:

  * Calendar & seasonality
  * Lagged demand
  * Rolling statistics
  * Price-related variables

### Evaluation Metric

* **WAPE (Weighted Absolute Percentage Error)**
  Chosen for robustness under high-volume retail scenarios.

### Results (Validation)

| Model          | WAPE      |
| -------------- | --------- |
| Lag 7          | ~0.45     |
| Rolling Mean 7 | ~0.38     |
| LightGBM       | **~0.32** |

## BI Output

A unified dataset is generated for visualization:

* Historical data
* Validation predictions
* 2026 forecasts

**Filters supported:**

* Date
* ProductID
* ProductName
* StoreID

This dataset is directly consumable by **Power BI**.

## How to Run the Project (From Scratch)

### 1. Environment Setup

Python version: **3.12.12**

```bash
conda create -n retail_forecast_312 python=3.12.12 -y
conda activate retail_forecast_312
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline

Set environment:

```powershell
$env:APP_ENV="dev"
```

Execute:

```bash
python -m entrypoint.dataset
python -m src.pipelines.feature_eng_pipeline
python -m entrypoint.train
python -m entrypoint.inference
pytest -q
```

## Configuration & Environments

All paths and parameters are defined in YAML files:

* `config/dev.yaml`
* `config/prod.yaml`

Pipelines are **environment-agnostic** and receive configuration via entrypoints.

## Testing

Minimal but meaningful tests are included:

* Metric correctness (WAPE)
* Edge-case validation

```bash
pytest -q
```


## Scalability Considerations

If the dataset were **1,000× larger**, the following changes would be applied:

* Distributed feature generation (Spark / BigQuery)
* Partitioned training by product clusters
* Online inference with batch scheduling
* Model registry & versioning
* Orchestration via Airflow / Cloud Composer


## Deployment Architecture (Proposed)

* Cloud Storage / Data Lake for raw & processed data
* Scheduled pipelines (Cloud Run / Airflow)
* Model registry (MLflow or Vertex AI)
* BI consumption via Power BI or Looker
* Monitoring with automated retraining triggers


## Key Design Decisions

* No zero-padding at preprocessing stage to avoid bias
* Temporal validation to prevent leakage
* Environment-driven configuration
* Pipelines over notebooks for reproducibility
* BI-first data modeling


## Compatibility

* **Python 3.12.12**
* **LightGBM ≥ 4.6 (official wheels)**
* Fully reproducible from raw data to BI outputs

## Data Access Note

The raw transactional dataset is not included in this repository for security reasons.
All pipelines are fully reproducible assuming access to the original data source.

## Author Notes

This project was designed to demonstrate **end-to-end Data Science ownership**, covering:

* Data engineering
* Feature engineering
* Modeling & evaluation
* BI integration
* Production-oriented architecture

## References & Bibliography

The following sources were consulted to guide modeling decisions, evaluation metrics, and best practices for retail demand forecasting and production-ready machine learning pipelines:

1. **LightGBM Documentation**
   [https://lightgbm.readthedocs.io/](https://lightgbm.readthedocs.io/)

   > Official documentation used for model training, early stopping, and production usage.

2. **scikit-learn Documentation – Model Evaluation**
   [https://scikit-learn.org/stable/modules/model_evaluation.html](https://scikit-learn.org/stable/modules/model_evaluation.html)

   > Reference for evaluation metrics, validation strategies, and best practices.

3. **Google Cloud – Retail Demand Forecasting Best Practices**
   [https://cloud.google.com/architecture/retail-demand-forecasting](https://cloud.google.com/architecture/retail-demand-forecasting)

   > High-level architectural patterns for scalable demand forecasting systems.

4. **Microsoft Power BI Documentation**
   [https://learn.microsoft.com/power-bi/](https://learn.microsoft.com/power-bi/)

   > Guidelines for building BI-ready datasets and designing interactive dashboards.

5. **Kaggle – Retail Sales Forecasting Discussions**
   [https://www.kaggle.com/](https://www.kaggle.com/)

   > Practical insights on feature engineering, lagged variables, and rolling statistics in retail data.


