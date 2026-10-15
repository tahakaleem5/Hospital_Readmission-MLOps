"""
Hospital Readmission Analytics and MLOps Pipeline
Module: End-to-End Orchestrator (CLI Runner)

Executes all pipeline phases in strict chronological order:
Phase 1: Ingestion & Raw Staging
Phase 2: Validation & Quality Auditing
Phase 3: Healthcare ETL & Feature Engineering
Phase 4: Database Loading & Mart Creation
Phase 5: Model Training, Evaluation & MLflow Registry
Phase 6: Data Drift & Retraining Audit
"""

import sys
import time
import json
import logging
from datetime import datetime
from pathlib import Path
import pandas as pd

from src.ingestion import ingest_raw_data
from src.validation import validate_raw_encounters
from src.etl import run_etl
from src.db import populate_database_tables
from src.model_pipeline import train_and_evaluate_all_models
from src.monitoring import run_drift_analysis

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("PipelineOrchestrator")

def run_full_pipeline(subsample: int = None):
    pipeline_start = time.time()
    logger.info("=================================================================")
    logger.info("STARTING END-TO-END HEALTHCARE DATA & MLOPS PIPELINE EXECUTION")
    logger.info("=================================================================")

    # Step 1: Ingestion
    logger.info("\n>>> PHASE 1: Data Ingestion & Raw Landing")
    ingest_meta = ingest_raw_data()
    logger.info(f"Ingested {ingest_meta['row_count']:,} raw records.")

    # Step 2: Validation
    logger.info("\n>>> PHASE 2: Data Quality & Clinical Exclusions")
    staging_file = Path("data/staging/raw_encounters.csv")
    df_raw = pd.read_csv(staging_file, dtype=str)
    df_valid, val_summary = validate_raw_encounters(df_raw)
    logger.info(f"Passed validation: {len(df_valid):,} records ({val_summary['pass_rate_percentage']}%).")

    # Step 3: ETL & Feature Engineering
    logger.info("\n>>> PHASE 3: Healthcare ETL & Feature Engineering")
    etl_summary = run_etl(df_valid)
    logger.info(f"Curated analytical mart ready: {etl_summary['curated_records']:,} records.")

    # Step 4: Storage Layer
    logger.info("\n>>> PHASE 4: Database Storage & Data Mart Population")
    db_summary = populate_database_tables()
    for tbl, count in db_summary.items():
        logger.info(f"Loaded '{tbl}': {count:,} rows.")

    # Step 5: MLOps Training & Registry
    logger.info("\n>>> PHASE 5: Model Training, Evaluation & MLflow Registry")
    ml_summary = train_and_evaluate_all_models(sample_size=subsample)
    logger.info(f"Champion Model Selected: {ml_summary['champion_model']} (Test ROC-AUC: {ml_summary['test_roc_auc']:.4f})")

    # Step 6: Drift Monitoring
    logger.info("\n>>> PHASE 6: Data Drift Monitoring & Retraining Triggers")
    drift_rep = run_drift_analysis()
    logger.info(f"Monitoring Status: {drift_rep['retraining_decision']['overall_status']}")

    total_time = round(time.time() - pipeline_start, 2)
    logger.info("=================================================================")
    logger.info(f"PIPELINE RUN COMPLETED SUCCESSFULLY IN {total_time} SECONDS!")
    logger.info("=================================================================")

    return {
        "status": "SUCCESS",
        "total_runtime_seconds": total_time,
        "raw_records": ingest_meta["row_count"],
        "curated_records": etl_summary["curated_records"],
        "champion_model": ml_summary["champion_model"],
        "champion_test_roc_auc": ml_summary["test_roc_auc"],
        "drift_status": drift_rep["retraining_decision"]["overall_status"]
    }

if __name__ == "__main__":
    summary = run_full_pipeline()
    print("\n--- FINAL PIPELINE EXECUTION SUMMARY ---")
    print(json.dumps(summary, indent=2))
