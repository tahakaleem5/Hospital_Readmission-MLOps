"""
Apache Airflow DAG Local Runner
File: dags/run_dag.py

Allows executing and testing the complete Airflow DAG tasks locally
without needing a heavy external Airflow daemon or database running.
"""

import sys
import time
import json
from pathlib import Path

# Set project root in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dags.hospital_readmission_dag import (
    task_1_check_dataset_availability,
    task_2_ingest_and_record_metadata,
    task_3_load_staging_data,
    task_4_validate_data_quality,
    task_5_clean_and_transform,
    task_6_load_curated_database,
    task_7_generate_analytics_tables,
    task_8_record_pipeline_execution_status,
    task_extension_train_ml,
    task_extension_drift_monitoring
)

def run_airflow_dag():
    print("=" * 75)
    print(" 🌪️  APACHE AIRFLOW DAG EXECUTION: hospital_readmission_etl_mlops_pipeline")
    print("=" * 75)
    print("DAG Schedule   : Daily at 02:00 UTC ('0 2 * * *')")
    print("Course Schema  : 8 Data Engineering Requirements + 2 MLOps Extensions")
    print("=" * 75)

    pipeline_tasks = [
        ("Task 1: check_dataset_availability", task_1_check_dataset_availability),
        ("Task 2: ingest_and_record_metadata", task_2_ingest_and_record_metadata),
        ("Task 3: load_staging_data", task_3_load_staging_data),
        ("Task 4: validate_data_quality", task_4_validate_data_quality),
        ("Task 5: clean_and_transform (Healthcare ETL)", task_5_clean_and_transform),
        ("Task 6: load_curated_database", task_6_load_curated_database),
        ("Task 7: generate_analytics_tables", task_7_generate_analytics_tables),
        ("Task 8: record_pipeline_execution_status", task_8_record_pipeline_execution_status),
        ("Task 9 (Extension): train_evaluate_mlops_models", task_extension_train_ml),
        ("Task 10 (Extension): monitor_data_drift_and_retraining", task_extension_drift_monitoring),
    ]

    task_results = {}
    overall_start = time.time()

    for idx, (task_name, task_func) in enumerate(pipeline_tasks, 1):
        print(f"\n▶ [{idx}/{len(pipeline_tasks)}] EXECUTING AIRFLOW TASK: {task_name}")
        t0 = time.time()
        try:
            res = task_func()
            elapsed = time.time() - t0
            task_results[task_name] = {"status": "SUCCESS", "duration_sec": round(elapsed, 3), "result": res}
            print(f"  ✔ Status: SUCCESS (Completed in {elapsed:.2f}s)")
            if isinstance(res, dict):
                # Print key summary attributes concisely
                summary_preview = {k: v for k, v in res.items() if not isinstance(v, (dict, list)) or len(str(v)) < 60}
                print(f"  ↳ Output preview: {summary_preview}")
        except Exception as e:
            elapsed = time.time() - t0
            task_results[task_name] = {"status": "FAILED", "duration_sec": round(elapsed, 3), "error": str(e)}
            print(f"  ❌ Status: FAILED (Error: {e})")
            raise

    total_time = time.time() - overall_start
    print("\n" + "=" * 75)
    print(f" 🎉 AIRFLOW DAG FINISHED: ALL {len(pipeline_tasks)} TASKS PASSED IN {total_time:.2f}s")
    print("=" * 75)
    print("Execution status record saved to: data/logs/execution_status.json")

    return task_results

if __name__ == "__main__":
    run_airflow_dag()
