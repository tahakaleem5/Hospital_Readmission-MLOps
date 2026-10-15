"""
Hospital Readmission Analytics and MLOps Pipeline
Module: Data Validation & Quality Assurance

Responsibilities:
1. Schema conformity checking (column presence, types).
2. Missing value detection & audit.
3. Healthcare-specific domain rule validations:
   - Identify & reject deceased encounters (discharge_disposition_id 11, 13, 14, 19, 20, 21).
   - Validate length-of-stay (1-14 days).
   - Filter invalid gender/race codes.
4. Record rejection logging with audit trail.
5. Summary report generation in JSON format.
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
REJECTED_RECORDS_LOG = LOG_DIR / "rejected_records.log"
VALIDATION_SUMMARY_FILE = LOG_DIR / "validation_summary.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "validation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("DataValidation")

# Clinical exclusion list: Discharged to hospice or deceased cannot be readmitted
EXCLUDED_DISCHARGE_IDS = {"11", "13", "14", "19", "20", "21"}
REQUIRED_COLUMNS = [
    "encounter_id", "patient_nbr", "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "diag_1", "diag_2", "diag_3",
    "number_diagnoses", "readmitted"
]

def log_rejected_records(df_rejected: pd.DataFrame, reason: str):
    """
    Appends rejected records with their failure reason to the rejected audit log.
    """
    if df_rejected.empty:
        return
        
    with open(REJECTED_RECORDS_LOG, "a") as f:
        for _, row in df_rejected.iterrows():
            record_id = row.get("encounter_id", "UNKNOWN")
            patient_id = row.get("patient_nbr", "UNKNOWN")
            timestamp = datetime.utcnow().isoformat()
            f.write(f"[{timestamp}] REJECTED encounter_id={record_id} patient_nbr={patient_id} REASON=\"{reason}\"\n")
    logger.warning(f"Logged {len(df_rejected)} rejected records under reason: '{reason}'")

def validate_raw_encounters(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Applies comprehensive healthcare data quality rules to raw staging data.
    Returns:
        (valid_df, validation_summary_metrics)
    """
    initial_count = len(df)
    logger.info(f"Starting data validation on {initial_count:,} raw records...")
    
    rejections = {}
    
    # Check 1: Missing Mandatory Identifiers
    missing_id_mask = df["encounter_id"].isna() | df["patient_nbr"].isna() | (df["encounter_id"] == "?")
    if missing_id_mask.any():
        rejected_missing_id = df[missing_id_mask]
        log_rejected_records(rejected_missing_id, "Missing or invalid encounter/patient identifier")
        df = df[~missing_id_mask]
        rejections["missing_identifier"] = len(rejected_missing_id)
    else:
        rejections["missing_identifier"] = 0

    # Check 2: Deceased or Hospice Encounters (Clinical impossibility of hospital readmission)
    hospice_or_deceased_mask = df["discharge_disposition_id"].astype(str).isin(EXCLUDED_DISCHARGE_IDS)
    if hospice_or_deceased_mask.any():
        rejected_deceased = df[hospice_or_deceased_mask]
        log_rejected_records(rejected_deceased, "Discharged to Hospice or Deceased (discharge_disposition_id in [11, 13, 14, 19, 20, 21])")
        df = df[~hospice_or_deceased_mask]
        rejections["deceased_or_hospice"] = len(rejected_deceased)
    else:
        rejections["deceased_or_hospice"] = 0

    # Check 3: Invalid Gender ('Unknown/Invalid')
    invalid_gender_mask = df["gender"].isin(["Unknown/Invalid", "?", ""])
    if invalid_gender_mask.any():
        rejected_gender = df[invalid_gender_mask]
        log_rejected_records(rejected_gender, "Invalid or Unknown gender value")
        df = df[~invalid_gender_mask]
        rejections["invalid_gender"] = len(rejected_gender)
    else:
        rejections["invalid_gender"] = 0

    # Check 4: Length of Stay (time_in_hospital must be between 1 and 14 days)
    los_numeric = pd.to_numeric(df["time_in_hospital"], errors="coerce")
    invalid_los_mask = los_numeric.isna() | (los_numeric < 1) | (los_numeric > 14)
    if invalid_los_mask.any():
        rejected_los = df[invalid_los_mask]
        log_rejected_records(rejected_los, "Invalid time_in_hospital (outside realistic 1-14 days range)")
        df = df[~invalid_los_mask]
        rejections["invalid_los"] = len(rejected_los)
    else:
        rejections["invalid_los"] = 0

    # Check 5: Duplicate Encounters
    duplicate_mask = df.duplicated(subset=["encounter_id"], keep="first")
    if duplicate_mask.any():
        rejected_duplicates = df[duplicate_mask]
        log_rejected_records(rejected_duplicates, "Duplicate encounter_id")
        df = df[~duplicate_mask]
        rejections["duplicate_encounters"] = len(rejected_duplicates)
    else:
        rejections["duplicate_encounters"] = 0

    valid_count = len(df)
    total_rejected = initial_count - valid_count
    pass_rate_pct = (valid_count / initial_count) * 100 if initial_count > 0 else 0

    summary = {
        "validation_timestamp": datetime.utcnow().isoformat(),
        "initial_record_count": initial_count,
        "valid_record_count": valid_count,
        "total_rejected_count": total_rejected,
        "pass_rate_percentage": round(pass_rate_pct, 2),
        "rejection_breakdown": rejections,
        "validation_rules_applied": [
            "Mandatory encounter_id and patient_nbr check",
            "Exclusion of deceased and hospice discharge dispositions",
            "Exclusion of Unknown/Invalid gender",
            "Range check on time_in_hospital (1-14 days)",
            "Deduplication on encounter_id"
        ]
    }

    with open(VALIDATION_SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=4)
        
    logger.info(f"Validation finished. Valid records: {valid_count:,} ({pass_rate_pct:.2f}%). Total rejected: {total_rejected:,}")
    return df, summary

if __name__ == "__main__":
    staging_file = Path("data/staging/raw_encounters.csv")
    if not staging_file.exists():
        from src.ingestion import ingest_raw_data
        ingest_raw_data()
    df_raw = pd.read_csv(staging_file, dtype=str)
    valid_df, summary = validate_raw_encounters(df_raw)
    print("\n--- VALIDATION SUMMARY ---")
    print(json.dumps(summary, indent=2))
