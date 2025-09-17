from __future__ import annotations

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import os
import sys
import logging
import time

DAGS_DIR = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_PATHS = [
    os.getenv("WF_REPO_PATH"),
    os.path.abspath(os.path.join(DAGS_DIR, "..")),
    os.path.abspath(os.path.join(DAGS_DIR, "../..")),
    "/opt/airflow",
    "/opt/airflow/app",
]
for path in CANDIDATE_PATHS:
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)

TARGET_TABLE = "weather_predictions"
TRAIN_START = "2024-01-01"
FORECAST_HORIZON = 10
DB_URL = os.getenv("ANALYTICS_DB_URL")
if not DB_URL:
    raise RuntimeError("ANALYTICS_DB_URL environment variable must be set for hybridboost_retrain DAG")


def retrain_hybrid_forecast(**context):
    import pandas as pd
    from sqlalchemy import create_engine, text as sql_text
    import importlib

    main = importlib.import_module("main")

    logical_ts = pd.Timestamp(context["logical_date"]).tz_localize(None)
    as_of_date = logical_ts.floor("D")
    train_start = pd.Timestamp(TRAIN_START)

    logging.info("Training window: %s → %s", train_start.date(), as_of_date.date())

    df_full = main.load_history()
    df_filtered = df_full[(df_full["time"] >= train_start) & (df_full["time"] <= as_of_date)]
    if df_filtered.empty:
        raise RuntimeError("No records found within training window")

    main._history_cache["df"] = df_filtered
    main._history_cache["loaded_at"] = time.time()

    main.pipeline.refresh()
    logging.info("Pipeline refreshed with %d rows", len(main.pipeline.df))

    forecast_start = as_of_date + pd.Timedelta(days=1)
    logging.info("Forecast horizon: %d days starting %s", FORECAST_HORIZON, forecast_start.date())
    rows = main.forecast_hybrid(forecast_start, FORECAST_HORIZON)

    records = []
    for row in rows:
        date = pd.to_datetime(row["date"]).date()
        hybrid = row["hybrid"]
        records.append({
            "years": date,
            "max_temp": int(round(hybrid["max"])),
            "min_temp": int(round(hybrid["min"])),
            "avg_temp": int(round(hybrid["avg"])),
        })

    if not records:
        logging.info("No forecast rows to persist")
        return

    engine = create_engine(DB_URL, pool_pre_ping=True)
    upsert = sql_text(
        """
        INSERT INTO weather_predictions (years, max_temp, min_temp, avg_temp)
        VALUES (:years, :max_temp, :min_temp, :avg_temp)
        ON CONFLICT (years) DO UPDATE SET
            max_temp = EXCLUDED.max_temp,
            min_temp = EXCLUDED.min_temp,
            avg_temp = EXCLUDED.avg_temp;
        """
    )
    with engine.begin() as conn:
        conn.execute(upsert, records)
    logging.info("Persisted %d rows to %s", len(records), TARGET_TABLE)


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="hybridboost_retrain",
    default_args=default_args,
    description="Retrain HybridBoost and load 10-day forecast",
    start_date=datetime(2024, 1, 1, 14, 0),
    schedule_interval=timedelta(days=10),
    catchup=False,
    max_active_runs=1,
) as dag:

    retrain_task = PythonOperator(
        task_id="retrain_and_forecast",
        python_callable=retrain_hybrid_forecast,
        provide_context=True,
    )
