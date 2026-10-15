"""
Hospital Readmission Analytics and MLOps Pipeline
Apache Airflow DAG: hospital_readmission_etl_mlops_pipeline

Orchestration Architecture:
extract_raw_data >> validate_data_quality >> run_healthcare_etl >> load_database_mart >> [train_ml_models, monitor_data_drift]
"""

from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add project root to sys.path so modules can be imported inside Airflow workers
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from airflow import DAG
from airflow.operators.python import PythonOperator

# Default arguments conforming to healthcare pipeline SLAs
default_args = {
    "owner": "mlops_healthcare_team",
    "depends_on_past": False,
    "start_date": datetime(2026, 9, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

def airflow_ingest_task():
    from src.ingestion import ingest_raw_data
    return ingest_raw_data()

def airflow_validate_task():
    import pandas as pd
    from src.validation import validate_raw_encounters
    staging_file = Path("data/staging/raw_encounters.csv")
    df_raw = pd.read_csv(staging_file, dtype=str)
    _, summary = validate_raw_encounters(df_raw)
    return summary

def airflow_etl_task():
    import pandas as pd
    from src.validation import validate_raw_encounters
    from src.etl import run_etl
    staging_file = Path("data/staging/raw_encounters.csv")
    df_raw = pd.read_csv(staging_file, dtype=str)
    df_valid, _ = validate_raw_encounters(df_raw)
    summary = run_etl(df_valid)
    return summary

def airflow_db_load_task():
    from src.db import populate_database_tables
    return populate_database_tables()

def airflow_train_models_task():
    from src.model_pipeline import train_and_evaluate_all_models
    return train_and_evaluate_all_models()

def airflow_drift_monitoring_task():
    from src.monitoring import run_drift_analysis
    return run_drift_analysis()

with DAG(
    dag_id="hospital_readmission_etl_mlops_pipeline",
    default_args=default_args,
    description="End-to-End Healthcare Data Engineering & MLOps Pipeline for 30-Day Readmission Risk",
    schedule_interval="0 2 * * *",  # Scheduled daily at 02:00 UTC
    catchup=False,
    max_active_runs=1,
    tags=["healthcare", "data_engineering", "mlops", "readmission"]
) as dag:

    t1_ingest = PythonOperator(
        task_id="ingest_raw_healthcare_data",
        python_callable=airflow_ingest_task,
        doc_md="Extracts UCI 130-US Hospitals dataset, stores immutable raw copy, and writes audit metadata."
    )

    t2_validate = PythonOperator(
        task_id="validate_data_quality_and_schema",
        python_callable=airflow_validate_task,
        doc_md="Enforces healthcare quality rules, excludes deceased encounters, and logs rejected records."
    )

    t3_etl = PythonOperator(
        task_id="transform_standardize_and_engineer_features",
        python_callable=airflow_etl_task,
        doc_md="Classifies ICD-9 codes, hashes surrogate keys, engineers features, and creates curated tables."
    )

    t4_load_db = PythonOperator(
        task_id="load_postgresql_healthcare_mart",
        python_callable=airflow_db_load_task,
        doc_md="Executes SQL DDL schema and populates PostgreSQL/SQLite relational tables and analytical mart."
    )

    t5_train_ml = PythonOperator(
        task_id="train_evaluate_mlops_models",
        python_callable=airflow_train_models_task,
        doc_md="Trains Logistic Regression, Random Forest, and XGBoost with MLflow tracking and champion registry."
    )

    t6_monitor_drift = PythonOperator(
        task_id="monitor_data_drift_and_retraining",
        python_callable=airflow_drift_monitoring_task,
        doc_md="Computes KS-tests and PSI metrics to detect population drift and evaluate retraining criteria."
    )

    # Pipeline task dependency DAG flow
    t1_ingest >> t2_validate >> t3_etl >> t4_load_db >> [t5_train_ml, t6_monitor_drift]
