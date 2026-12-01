# 🌪️ Apache Airflow Orchestration Guide

This guide explains how **Apache Airflow** orchestrates the complete healthcare data engineering and MLOps pipeline.

---

## 1. DAG Overview

* **DAG ID**: `hospital_readmission_etl_mlops_pipeline`
* **File Location**: `dags/hospital_readmission_dag.py`
* **Schedule**: Daily at 02:00 UTC (`0 2 * * *`)
* **Retries**: 2 retries with a 5-minute backoff delay

---

## 2. The 8 Required Pipeline Tasks in Sequence

```mermaid
flowchart TD
    T1["1. check_dataset_availability<br/>(Verifies UCI raw data source)"]
    T2["2. ingest_and_record_metadata<br/>(Captures 101,766 rows & SHA-256)"]
    T3["3. load_staging_data<br/>(Staged in data/staging/raw_encounters.csv)"]
    T4["4. validate_data_quality<br/>(Filters 2,426 deceased/hospice cases)"]
    T5["5. clean_and_transform<br/>(ICD-9 classification & SHA-256 surrogate keys)"]
    T6["6. load_curated_database<br/>(Loads normalized tables into database)"]
    T7["7. generate_analytics_tables<br/>(Creates curated readmission mart)"]
    T8["8. record_pipeline_execution_status<br/>(Writes execution status JSON)"]
    
    T9["9. train_evaluate_mlops_models<br/>(MLflow experiment tracking)"]
    T10["10. monitor_data_drift_and_retraining<br/>(KS-test & PSI drift checks)"]

    T1 --> T2 --> T3 --> T4 --> T5 --> T6 --> T7 --> T8 --> T9 & T10
```

---

## 3. Task Specifications

| Task ID | Component Script | Output / Artifact Generated |
| :--- | :--- | :--- |
| `check_dataset_availability` | `src/ingestion.py` | Confirms `data/raw/diabetic_data.csv` is present. |
| `ingest_and_record_metadata` | `src/ingestion.py` | Generates `data/logs/ingestion_metadata.json`. |
| `load_staging_data` | `src/ingestion.py` | Staged file: `data/staging/raw_encounters.csv`. |
| `validate_data_quality` | `src/validation.py` | Outputs `data/logs/rejected_records.log` & `validation_summary.json`. |
| `clean_and_transform` | `src/etl.py` | Outputs 4 normalized CSV tables in `data/cleaned/`. |
| `load_curated_database` | `src/db.py` | Populates tables in PostgreSQL / SQLite. |
| `generate_analytics_tables` | `src/etl.py` | Generates `data/curated/hospital_readmission_mart.parquet`. |
| `record_pipeline_execution_status` | Python Operator | Writes `data/logs/execution_status.json`. |
| `train_evaluate_mlops_models` | `src/model_pipeline.py` | Trains models, logs to MLflow, registers champion model. |
| `monitor_data_drift_and_retraining`| `src/monitoring.py` | Computes KS & PSI drift; writes `data/logs/retraining_trigger.json`. |

---

## 4. How to Run Airflow Locally

### Option A: Using Docker Compose (Recommended for Production)
The included `docker-compose.yml` launches PostgreSQL, MLflow, FastAPI, and Streamlit:
```bash
docker-compose up -d
```

### Option B: Standalone Airflow (Local Python)
```bash
# 1. Set Airflow Home directory
export AIRFLOW_HOME=$(pwd)/airflow

# 2. Initialize Airflow standalone server
airflow standalone
```
* **Airflow Web UI**: Open `http://localhost:8080`
* **Username**: `airflow`
* **Password**: Displayed in terminal / `airflow/standalone_admin_password.txt`

---

## 5. Automated DAG Testing
We have included automated unit tests to verify the DAG tasks:
```bash
source .venv/bin/activate
python -m unittest tests/test_airflow_dag.py
```
*Result: 5 of 5 task tests passing.*
