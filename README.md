# HybridBoost Weather Forecasting Platform

A production-style pipeline for collecting Yerevan weather history, transforming it into features, retraining HybridBoost temperature models, and serving interactive analytics through FastAPI and Apache Superset. Apache Airflow orchestrates ingestion, transformation, and model refresh jobs, while dbt materializes warehouse features. This repository contains everything needed to run the workflow locally with Docker and deploy the inference web app to AWS.

![Airflow Orchestrator](docs/images/airflow-dag.png)
![Superset Dashboard](docs/images/superset-dashboard.png)
![HybridBoost Web App](docs/images/hybridboost-web.png)

> 📸 Replace the image placeholders above with your own exported screenshots. Drop `airflow-dag.png`, `superset-dashboard.png`, and `hybridboost-web.png` (or any names you prefer) into `docs/images/` and commit them.

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [End-to-End Pipeline](#end-to-end-pipeline)
  - [1. Raw Data Ingestion](#1-raw-data-ingestion)
  - [2. Warehouse Transformations (dbt)](#2-warehouse-transformations-dbt)
  - [3. HybridBoost Model Refresh](#3-hybridboost-model-refresh)
  - [4. Serving & Visualization](#4-serving--visualization)
- [Data Sources & Schemas](#data-sources--schemas)
- [Airflow DAG Reference](#airflow-dag-reference)
- [Modeling Strategy](#modeling-strategy)
  - [Prophet Seasonal Baseline](#prophet-seasonal-baseline)
  - [Bidirectional LSTM Sequence Model](#bidirectional-lstm-sequence-model)
  - [Gradient Boost Stacker](#gradient-boost-stacker)
  - [HybridBoost Blending Logic](#hybridboost-blending-logic)
  - [Feature Engineering Summary](#feature-engineering-summary)
  - [Training Cadence & Caching](#training-cadence--caching)
  - [Evaluation & Validation](#evaluation--validation)
- [Dashboards & Monitoring](#dashboards--monitoring)
- [API Contract](#api-contract)
- [Local Development](#local-development)
  - [Prerequisites](#prerequisites)
  - [One-Command Stack](#one-command-stack)
  - [Running the FastAPI App Only](#running-the-fastapi-app-only)
- [Project Layout](#project-layout)
- [Configuration & Secrets](#configuration--secrets)
- [AWS Deployment](#aws-deployment)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

---

## Architecture Overview

```
Open-Meteo API ---> Airflow (insert_last_3_days DAG) ---> PostgreSQL (warehouse)
                                                          |
                                                          v
                                                      dbt models (features_yerevan_weather)
                                                          |
                                                          v
                                 HybridBoost pipeline (Prophet + LSTM + Gradient Boosting)
                                                          |
                                +-------------------------+---------------------------+
                                |                                                         |
                         weather_predictions table                                FastAPI web app (/forecast)
                                |                                                         |
                                v                                                         v
                       Apache Superset dashboards                           HybridBoost Forecast Console
```

Key components:
- **Airflow (Dockerized)**: Two DAGs orchestrate ingestion (`orchastrator`) and scheduled retraining (`hybridboost_retrain`).
- **PostgreSQL**: Central warehouse (see `docker/postgres-init`) storing historical raw weather and forecast outputs.
- **dbt**: Builds analytic features (seasonal signals, rolling stats) consumed by modeling.
- **HybridBoost modeling**: Blends Prophet, LSTM, and gradient boosting predictions (`main.py`).
- **FastAPI**: Serves an HTML UI (`index.html`, `web_app.py`) and `/forecast` endpoint for inference.
- **Superset**: Hosts dashboards for monitoring observed vs predicted conditions.

---

## End-to-End Pipeline

### 1. Raw Data Ingestion
- Script: `api-request/insert_last_3_days.py`.
- Source: [Open-Meteo Archive API](https://open-meteo.com/).
- Process:
  1. Insert placeholder rows for the day before yesterday into `public.yerevan_weather_expanded`.
  2. Fetch actual measurements for that date.
  3. Update placeholders with real metrics (max/min temps, precipitation, wind, radiation, weather code).
- Scheduler: Airflow DAG `dags/orchastrator.py` runs daily at 12:00 UTC.
- Implementation: `PythonOperator` executes the ingestion script with logging, followed by a `BashOperator` to trigger dbt (next stage).

### 2. Warehouse Transformations (dbt)
- Model: `dbt/my_project/models/features_yerevan_weather.sql` (incremental).
- Inputs: `public.yerevan_weather_expanded` (raw table).
- Outputs: Derived features such as 7-day rolling max temp average, sin/cos seasonal encodings, and precipitation flags.
- Airflow triggers `dbt run --select features_yerevan_weather` immediately after each ingestion run to keep features fresh.

### 3. HybridBoost Model Refresh
- DAG: `dags/hybridboost_retrain.py` (runs every 10 days, can be triggered manually).
- Steps:
  1. Pull weather history from Postgres (restricted to the current training window).
  2. Refresh the in-memory modeling pipeline (`main.pipeline.refresh()`) using Prophet + LSTM ensembles and gradient boosting.
  3. Generate 10-day forecasts starting the day after the DAG run.
  4. Upsert forecasts into `weather_predictions` (Postgres) using a conflict-aware insert.
- Modeling internals (`main.py`):
  - Prophet uses regressors (precipitation, wind, radiation, weather code).
  - LSTM models temperature sequences with lagged features and StandardScaler normalization.
  - Gradient boosting blends Prophet/LSTM outputs plus engineered features.
  - Results are cached in `model_cache/` and `web_models/` for quick reloads.

### 4. Serving & Visualization
- **FastAPI (`web_app.py`)**
  - `/` serves the responsive `index.html` UI.
  - `/forecast` accepts a start date (form POST), runs `forecast_hybrid`, and returns hybrid/prophet/lstm/blend stats for each day.
  - `ANALYTICS_DB_URL` environment variable points to the warehouse for shared models.
- **Superset (`docker-compose.yaml` / `docker/superset_config.py`)**
  - Connects to the shared Postgres instance for curated dashboards.
  - Use it to visualize `yerevan_weather_expanded`, dbt features, and `weather_predictions` outputs.
- Dashboards and charts can be exported as PNGs for reporting.

- Dashboards and charts can be exported as PNGs for reporting.

## Data Sources & Schemas

### Raw Warehouse Table: `public.yerevan_weather_expanded`
| Column | Type | Description | Origin |
| ------ | ---- | ----------- | ------ |
| `time` | `date` | Primary key, Yerevan local date. | Inserted as placeholder then updated in ingestion script. |
| `temperature_2m_max` | `float` | Daily maximum 2m temperature (°C). | Open-Meteo archive (`temperature_2m_max`). |
| `temperature_2m_min` | `float` | Daily minimum 2m temperature (°C). | Open-Meteo archive (`temperature_2m_min`). |
| `precipitation_sum` | `float` | Total precipitation (mm). | Open-Meteo (`precipitation_sum`). |
| `rain_sum` | `float` | Total rain accumulation (mm). | Open-Meteo (`rain_sum`). |
| `snowfall_sum` | `float` | Snowfall accumulation (cm). | Open-Meteo (`snowfall_sum`). |
| `windspeed_10m_max` | `float` | Maximum windspeed at 10m (km/h). | Open-Meteo (`windspeed_10m_max`). |
| `windgusts_10m_max` | `float` | Max gust at 10m (km/h). | Open-Meteo (`windgusts_10m_max`). |
| `winddirection_10m_dominant` | `float` | Dominant wind direction (degrees). | Open-Meteo (`winddirection_10m_dominant`). |
| `shortwave_radiation_sum` | `float` | Shortwave radiation (MJ/m²). | Open-Meteo (`shortwave_radiation_sum`). |
| `weathercode` | `float` | WMO weather code for qualitative conditions. | Open-Meteo (`weathercode`). |

**Indexes & constraints**
- `time` is declared unique to prevent duplicate ingestion.
- Airflow inserts placeholders (`INSERT ... ON CONFLICT DO NOTHING`) so late-arriving data can overwrite the same row safely.

### Feature Table: `<dbt target>.features_yerevan_weather`
| Column | Description |
| ------ | ----------- |
| `time` | Primary key (date). |
| `temperature_2m_max` / `temperature_2m_min` | Carried forward from the raw table for convenience. |
| `temperature_2m_avg` | Midpoint of max/min, rounded to 2 decimals. |
| `precipitation_sum` | Same as raw column. |
| `temp_max_7d_avg` | Rolling 7-day average of max temperature (window on current + 6 preceding days). |
| `sin_day`, `cos_day` | Annual seasonal encoding using day-of-year. |
| `rain_flag` | Boolean indicator for any precipitation. |
| `is_heavy_rain` | Boolean indicator for >20mm precipitation. |

> dbt writes to whichever schema your profile targets (the Docker image defaults to `analytics`). Adjust `profiles.yml` if you want a different schema.

### Forecast Table: `public.weather_predictions`
| Column | Type | Description |
| ------ | ---- | ----------- |
| `years` | `date` | Forecast target date (name retained from legacy schema). |
| `max_temp` | `integer` | Rounded HybridBoost maximum temperature forecast. |
| `min_temp` | `integer` | Rounded HybridBoost minimum temperature forecast. |
| `avg_temp` | `integer` | Rounded HybridBoost mean temperature forecast. |

Rows are upserted by the `hybridboost_retrain` DAG so re-runs overwrite the same `years` value. Downstream dashboards can safely join on `years` without accumulating duplicates.

## Airflow DAG Reference

| DAG ID | Schedule | Tasks | Outputs |
| ------ | -------- | ----- | ------- |
| `orchastrator` | `0 12 * * *` (daily at 12:00 UTC) | `insert_last_3_days_task` → `run_dbt_features` | Updates `yerevan_weather_expanded` and refreshes dbt features. |
| `hybridboost_retrain` | Every 10 days (`timedelta(days=10)`) | `retrain_and_forecast` | Retrains HybridBoost models and upserts `weather_predictions`. |

### `orchastrator` DAG
- **Purpose**: Keep the warehouse synchronized with the Open-Meteo archive and maintain the feature table.
- **Python task**: Executes `api-request/insert_last_3_days.py`, which inserts placeholders and then hydrates every column using the archive API.
- **dbt task**: Runs within the Airflow container (`cd /opt/airflow/dbt/my_project && dbt run --select features_yerevan_weather`).
- **Failure recovery**: Because placeholders are idempotent, you can safely re-run the DAG for missed days; dbt’s incremental model de-duplicates on `time`.

### `hybridboost_retrain` DAG
- **Purpose**: Periodically rebuild Prophet + LSTM + gradient boosting models and persist a 10-day forecast horizon.
- **Runtime assumptions**: Requires TensorFlow CPU libs (bundled in the image). Uses the same Postgres warehouse as ingestion.
- **Outputs**: Upserts forecasts into `weather_predictions` and refreshes the on-disk caches in `model_cache/` and `web_models/`.
- **Triggering**: Scheduled every ten days, but you can click “Trigger DAG” in Airflow whenever you need a new forecast window.

## Modeling Strategy

### Prophet Seasonal Baseline
- Uses Prophet with both yearly and daily seasonality enabled to capture long-term climate signals.
- Adds all physical regressors (`precipitation_sum`, `rain_sum`, `shortwave_radiation_sum`, etc.) so the model responds to exogenous weather drivers.
- Provides fast extrapolations used to backfill gaps and as a stable baseline for the ensemble.

### Bidirectional LSTM Sequence Model
- Architecture: `Bidirectional(LSTM(32, return_sequences=True))` → BatchNorm → Dropout(0.15) → `LSTM(32)` → BatchNorm → Dropout(0.15) → Dense(1).
- Input window: last 5 days of the target temperature plus contemporaneous regressors.
- Training: early stopping with patience 4 on a 10% validation split, 22 epochs max, batch size 32.
- Scaling: `StandardScaler` applied separately to features (`sX`) and target (`sY`), persisted in `model_cache/` to avoid retraining on each startup.

### Gradient Boost Stacker
- Implemented with `sklearn.ensemble.HistGradientBoostingRegressor` (350 iterations, depth 6, learning rate 0.05, L2 regularization 0.05).
- Feature set combines raw regressors, Prophet and LSTM predictions, rolling statistics (mean/std/min/max over 3/7/14 days), differenced values, and harmonic time encodings.
- Learns non-linear residual corrections and interactions that are hard for either base learner to capture individually.

### HybridBoost Blending Logic
- For each horizon day, the stacker predicts the final hybrid value while also exposing Prophet, LSTM, and a simple 50/50 blend for transparency.
- Predictions are generated iteratively, feeding the hybrid output back into the lagged feature stack so future steps condition on previous hybrid expectations.
- The FastAPI response includes all four series, allowing the UI and dashboards to compare baselines against the hybrid consensus.

### Feature Engineering Summary
- Core regressors: precipitation, rain, snowfall, windspeed, gust, wind direction, shortwave radiation, and weather code.
- Lag features: `lag_1` … `lag_5` for temperatures, enabling autoregressive context for both LSTM and the gradient booster.
- Rolling windows: means, stds, mins, and maxes over 3, 7, and 14-day windows (configurable via `HYBRID_ROLL_WINDOWS`).
- Change metrics: day-over-day and week-over-week differences plus percentage changes.
- Time features: month, ISO week number, and harmonic sine/cosine pairs for both day-of-year and week-of-year.
- Ensemble signals: Prophet (`prophet_yhat`) and LSTM (`lstm_pred`) predictions are fed into the booster as meta-features.

### Training Cadence & Caching
- `pipeline.refresh()` reloads history, retrains Prophet models, warms or retrains LSTMs, and fits new gradient boosters.
- The pipeline refresh runs on demand (FastAPI startup, Airflow DAG) if more than `PIPELINE_REFRESH_SECONDS` (1 hour) has elapsed.
- Model artifacts are persisted under `model_cache/` and `web_models/`. Delete these folders to force a full retrain.
- Cached data frame `_history_cache` avoids hammering Postgres; the TTL is 900 seconds.

### Evaluation & Validation
- Exploratory evaluation lives in `model.ipynb`, where you can backtest forecasts on historical slices and compute metrics (RMSE/MAE by horizon).
- To run a full offline validation:
  1. Export a holdout slice from Postgres (e.g., last 90 days) into `expanded_weather_data.csv`.
  2. In the notebook, load the CSV, call `pipeline.refresh()`, and roll forecasts forward while comparing against ground truth.
  3. Record metrics in `docs/metrics/` (create the folder) so they can be versioned alongside code.
- Airflow logs for `hybridboost_retrain` include the number of rows ingested and can be extended to emit custom metrics to your monitoring system.

## Dashboards & Monitoring
- Superset connects to the same warehouse and can visualize:
  - Actual vs forecast temperatures (line charts by horizon).
  - Precipitation intensity heatmaps and rain flags from dbt features.
  - Model error breakdowns if you log evaluation outputs to a table.
- Suggested dashboard layout:
  1. Overview KPI cards (latest max/min/avg, error deltas).
  2. Trend chart comparing HybridBoost with Prophet/LSTM baselines.
  3. Seasonal context chart using `sin_day`/`cos_day` encodings.
  4. Table of `weather_predictions` to audit recent forecast batches.
- Export dashboard screenshots (`… > Export > as PNG`) and save them to `docs/images/` so they render in this README.

## API Contract

| Endpoint | Method | Description |
| -------- | ------ | ----------- |
| `/` | `GET` | Serves the responsive HTML console (`index.html`). |
| `/forecast` | `POST` (`application/x-www-form-urlencoded`) | Returns HybridBoost forecasts given a `date` (YYYY-MM-DD) representing day 1 of the window. |

### Request
```bash
curl -X POST http://localhost:8000/forecast \
  -H 'Accept: application/json' \
  -d 'date=2025-09-18'
```

### Successful Response (values illustrative)
```json
{
  "ok": true,
  "rows": [
    {
      "date": "2025-09-18",
      "hybrid": {"max": 31.2, "min": 18.4, "avg": 24.6},
      "prophet": {"max": 30.4, "min": 17.8, "avg": 24.1},
      "lstm": {"max": 32.0, "min": 18.1, "avg": 24.5},
      "blend": {"max": 31.2, "min": 18.0, "avg": 24.3}
    },
    { "date": "2025-09-19", "hybrid": {"max": 30.7, "min": 18.2, "avg": 24.1}, … }
  ],
  "meta": {
    "horizon": 5,
    "trained_at": "2025-09-17T08:05:02Z"
  }
}
```

### Error Response
```json
{
  "ok": false,
  "error": "Forecast failed"
}
```
- Typical failure causes: invalid date, pipeline not warmed (check server logs), or database connectivity issues. The UI surfaces these errors via status pills.

---

## Local Development

### Prerequisites
- Docker & Docker Compose v2
- Make sure port `8080` (Airflow), `8088` (Superset), and `5433` (Postgres forward) are available on your machine.
- Optional: Python 3.11 environment if you want to run FastAPI outside Docker.

### One-Command Stack

Bring up Airflow + Superset + Postgres + Redis:
```bash
docker compose up -d
```
Services exposed locally:
- Airflow Webserver: http://localhost:8080
- Superset: http://localhost:8088
- Postgres: `localhost:5433` (user: `airflow`, pass: `airflow`, DBs: `airflow_db`, `superset_db`)

#### First Run Checklist
0. `cp .env.example .env` and fill in `ANALYTICS_DB_URL` (and optional secrets).
1. `docker compose run --rm airflow-init` (only once) to initialize Airflow metadata and admin user.
2. Log into Airflow (`admin` / `admin` by default) and trigger `orchastrator` & `hybridboost_retrain` to populate data.
3. Log into Superset (same credentials from `superset-init` service) and import/create dashboards.

### Running the FastAPI App Only

If you prefer to run the web app locally without the full stack:
```bash
pip install -r requirements.txt
export ANALYTICS_DB_URL="postgresql+psycopg2://USER:PASSWORD@HOST:5432/analytics_db"
uvicorn web_app:app --reload --port 8000
```
Or via Docker:
```bash
docker build -f Dockerfile.web -t weather-forecasting-web:latest .
docker run --rm -p 8000:8000 \
  -e ANALYTICS_DB_URL="your-postgres-connection-string" \
  weather-forecasting-web:latest
```
Visit http://localhost:8000 to use the responsive HybridBoost console.

---

## Project Layout

```
├── api-request/                # Open-Meteo ingestion scripts
├── dags/                       # Airflow DAG definitions
├── dbt/my_project/             # dbt models + schema tests
├── docker/                     # Superset bootstrap/config scripts
├── docker-compose.yaml         # Airflow + Superset + Postgres stack
├── Dockerfile.airflow          # Extends the official Airflow image with dbt
├── Dockerfile.web              # Minimal image for FastAPI deployment
├── index.html                  # Responsive UI for forecasts
├── main.py                     # HybridBoost modeling pipeline
├── web_app.py                  # FastAPI entry point
├── model_cache/, web_models/   # Cached models/scalers for warm starts
├── docs/images/                # Place screenshots for README
├── requirements.txt            # Python deps for FastAPI/modeling
├── DEPLOYMENT.md               # AWS deployment walkthrough
└── README.md                   # You are here
```

---

## Configuration & Secrets

| Variable | Location | Purpose |
|----------|----------|---------|
| `ANALYTICS_DB_URL` | Environment variable | PostgreSQL connection used by Airflow, dbt, and FastAPI. Must be provided via `.env` or your deployment secrets store. |
| `SUPERSET_SECRET_KEY` | `docker/.env` | Superset session secret—replace with a secure value before deployment. |
| `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN` | `docker-compose.yaml` | Airflow metadata DB connection string. |
| `MAPBOX_API_KEY` | `docker/.env` | Optional, for Superset map visualizations. |

Sensitive values should be stored in `.env` files that are NOT committed to Git, or in a secrets manager when running on AWS. See `.gitignore` for current exclusions (`logs/`, `venv*/`, `.ipynb_checkpoints/`, etc.).
Copy `.env.example` to `.env` and fill in the real connection strings before starting Docker or running the app locally; Docker Compose and the Python services read `ANALYTICS_DB_URL` from that file.

---

## AWS Deployment

The FastAPI service is ready to run as a container. Follow [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step guidance on building the image, pushing to Amazon ECR, and running it on ECS Fargate, App Runner, or EC2. Key points:
- Override `ANALYTICS_DB_URL` with an RDS or Aurora endpoint.
- Attach IAM permissions if the service needs to access Secrets Manager or other AWS resources.
- Front the service with an Application Load Balancer and enable HTTPS via ACM.

Superset and Airflow can also be containerized for AWS (ECS or EKS). Reuse `docker-compose.yaml` as a blueprint for task definitions or Kubernetes manifests.

---

## Troubleshooting

- **Airflow Webserver fails to start**: Ensure `logs/` exists on the host before running `docker compose up`. (This repo includes the folder; don’t delete it.)
- **Database connection errors**: Verify Postgres is healthy (`docker compose ps postgres`) and that hostname `postgres` resolves inside containers.
- **Superset slow/blank**: Run `docker compose logs superset` and confirm `superset-init` completed successfully.
- **Model not refreshing**: Trigger `hybridboost_retrain` manually. Check container logs for TensorFlow or Prophet errors; rebuild `model_cache/` if artifacts became incompatible.

---

## Contributing

1. Create a feature branch.
2. Make your changes and run formatting/tests as needed.
3. Commit without committing large generated artifacts (model checkpoints, logs).
4. Open a pull request summarizing the change, screenshots welcome!

---

Happy forecasting! 🌤️
