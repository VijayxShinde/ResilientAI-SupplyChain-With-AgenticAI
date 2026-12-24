# airflow/supply_chain_batch.py
# Airflow DAG: upload_raw_to_s3 -> prepare_curated -> train_mllib_models
#
# Trigger manually from Airflow UI (:8080) or on schedule (daily at specific time) to run the entire pipeline.
# Each task runs a python script inside the same docker container.

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

DEFAULT_ARGS = {
    "owner": "resilientai",
    "depends_on_past": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="supply_chain_batch",
    description="ResilientSupply AI: S3 upload -> PySpark ETL -> MLlib training",
    default_args=DEFAULT_ARGS,
    schedule_interval=None,          # manual trigger; set "@daily" for production
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["resilient supply", "s3", "pyspark", "mllib"],
) as dag:

    # Task 1: Upload raw CSVs from local data/ to s3://resilientai_vs_s3bucket/raw/
    upload_raw_to_s3 = BashOperator(
        task_id="upload_raw_to_s3",
        bash_command="cd /app && python src/batch/upload_raw.py",
    )

    # Task 2: PySpark ETL — join 5 tables + CaSRA, engineer features,
    #          chronological split, save curated Parquet to S3
    prepare_curated = BashOperator(
        task_id="prepare_curated",
        bash_command="cd /app && python src/batch/prepare.py",
    )

    # Task 3: Train & compare MLlib models, export PipelineModel + metrics.json to S3
    train_mllib_models = BashOperator(
        task_id="train_mllib_models",
        bash_command="cd /app && python src/batch/train.py",
    )

    upload_raw_to_s3 >> prepare_curated >> train_mllib_models
