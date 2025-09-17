from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta
import sys
import os
import logging

sys.path.append(os.path.expanduser("~/Documents/Wheather Forcasting/api-request"))

import insert_last_3_days


def run_with_logging():
    logging.info("🔄 Starting insert_last_3_days job...")
    insert_last_3_days.main()
    logging.info("✅ Finished insert_last_3_days job.")


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="orchastrator",
    default_args=default_args,
    description="Run weather pipeline daily at 12 PM",
    start_date=datetime(2025, 9, 11),
    schedule_interval="0 12 * * *",
    catchup=False,
) as dag:

    run_insert = PythonOperator(
        task_id="insert_last_3_days_task",
        python_callable=run_with_logging
    )

    run_dbt = BashOperator(
        task_id="run_dbt_features",
        bash_command='cd /opt/airflow/dbt/my_project && dbt run --select features_yerevan_weather'
    )

    run_insert >> run_dbt
