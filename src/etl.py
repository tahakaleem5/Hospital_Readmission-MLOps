"""
Hospital Readmission Analytics and MLOps Pipeline
Module: Healthcare ETL and Feature Engineering

Responsibilities:
1. Missing-value identification and imputation ('?' -> standardized representations).
2. ICD-9 diagnosis code standard classification into 9 clinical categories.
3. Patient-safe surrogate key generation (irreversible SHA-256 salt-hashing).
4. Feature engineering:
   - length_of_stay (LOS)
   - prior_admissions (inpatient, emergency, outpatient, total)
   - diagnosis_count
   - medication_count, active_diabetes_meds, insulin treatment category
   - A1C and Glucose test results flags
5. Creation of normalized relational tables:
   - admissions
   - diagnoses
   - patient_summary
   - readmission
6. Analytical Data Mart creation:
   - hospital_readmission_mart (curated layer)
"""

import os
import sys
import json
import hashlib
import logging
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
CLEANED_DIR = Path("data/cleaned")
CURATED_DIR = Path("data/curated")
CLEANED_DIR.mkdir(parents=True, exist_ok=True)
CURATED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "etl.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("HealthcareETL")

SALT = "healthcare_anonymization_salt_2026"

MEDICATION_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone"
]

def generate_patient_surrogate_key(patient_id: str) -> str:
    """
    Generates a cryptographically irreversible, privacy-preserving surrogate key.
    SHA-256(patient_nbr + salt) -> 'PAT_' + hex[0:12]
    """
    raw_str = f"{SALT}_{patient_id}"
    digest = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()
    return f"PAT_{digest[:12].upper()}"

def classify_icd9_diagnosis(code: str) -> str:
    """
    Maps ICD-9 diagnosis codes into the 9 established clinical categories:
    - Circulatory: 390-459, 785
    - Respiratory: 460-519, 786
    - Digestive: 520-579, 787
    - Diabetes: 250.xx
    - Injury: 800-999
    - Musculoskeletal: 710-739
    - Genitourinary: 580-629, 788
    - Neoplasms: 140-239
    - Other: All remaining codes (V-codes, E-codes, etc.)
    """
    if pd.isna(code) or str(code).strip() in ["?", "", "None", "nan"]:
        return "Unknown"
        
    code_str = str(code).strip().upper()
    
    # Check V or E codes
    if code_str.startswith("V") or code_str.startswith("E"):
        return "Other"
        
    try:
        num_code = float(code_str)
    except ValueError:
        # If code contains sub-code like '250.83', try prefix
        try:
            num_code = float(code_str.split(".")[0])
        except Exception:
            return "Other"

    # Diabetes check: 250.xx
    if int(num_code) == 250:
        return "Diabetes"
    elif (390 <= num_code <= 459) or int(num_code) == 785:
        return "Circulatory"
    elif (460 <= num_code <= 519) or int(num_code) == 786:
        return "Respiratory"
    elif (520 <= num_code <= 579) or int(num_code) == 787:
        return "Digestive"
    elif (580 <= num_code <= 629) or int(num_code) == 788:
        return "Genitourinary"
    elif (710 <= num_code <= 739):
        return "Musculoskeletal"
    elif (140 <= num_code <= 239):
        return "Neoplasms"
    elif (800 <= num_code <= 999):
        return "Injury"
    else:
        return "Other"

def parse_id_mappings(mapping_file: Path) -> dict:
    """
    Parses IDS_mapping.csv to create human-readable lookups for:
    - admission_type_id
    - discharge_disposition_id
    - admission_source_id
    """
    mappings = {
        "admission_type": {},
        "discharge_disposition": {},
        "admission_source": {}
    }
    if not mapping_file.exists():
        logger.warning(f"Mapping file {mapping_file} not found. Using default descriptions.")
        return mappings

    current_section = None
    with open(mapping_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "admission_type_id,description" in line:
                current_section = "admission_type"
                continue
            elif "discharge_disposition_id,description" in line:
                current_section = "discharge_disposition"
                continue
            elif "admission_source_id,description" in line:
                current_section = "admission_source"
                continue
                
            parts = line.split(",", 1)
            if len(parts) == 2 and current_section:
                id_val, desc = parts[0].strip(), parts[1].strip()
                mappings[current_section][id_val] = desc
                
    return mappings

def run_etl(df_valid: pd.DataFrame, mapping_file: Path = Path("data/raw/IDS_mapping.csv")) -> dict:
    """
    Full ETL transformation pipeline generating curated tables & analytical data mart.
    """
    logger.info(f"Executing ETL on {len(df_valid):,} validated encounter records...")
    mappings = parse_id_mappings(mapping_file)

    df = df_valid.copy()

    # 1. Missing Value Imputation
    df["race"] = df["race"].replace("?", "Missing/Other").fillna("Missing/Other")
    df["payer_code"] = df["payer_code"].replace("?", "Not Specified").fillna("Not Specified")
    df["medical_specialty"] = df["medical_specialty"].replace("?", "General/Unspecified").fillna("General/Unspecified")
    df["weight"] = df["weight"].replace("?", "Unrecorded").fillna("Unrecorded")

    # 2. Patient-Safe Surrogate Key
    logger.info("Generating cryptographically safe patient surrogate keys...")
    df["patient_surrogate_key"] = df["patient_nbr"].astype(str).apply(generate_patient_surrogate_key)

    # 3. Standardize Admission / Discharge / Source Descriptions
    df["admission_type_desc"] = df["admission_type_id"].astype(str).map(mappings.get("admission_type", {})).fillna("Other/Unknown")
    df["discharge_disposition_desc"] = df["discharge_disposition_id"].astype(str).map(mappings.get("discharge_disposition", {})).fillna("Other/Unknown")
    df["admission_source_desc"] = df["admission_source_id"].astype(str).map(mappings.get("admission_source", {})).fillna("Other/Unknown")

    # 4. Standardize Diagnosis Codes into Clinical Categories
    logger.info("Classifying primary, secondary, and tertiary ICD-9 diagnoses...")
    df["diag_1_category"] = df["diag_1"].apply(classify_icd9_diagnosis)
    df["diag_2_category"] = df["diag_2"].apply(classify_icd9_diagnosis)
    df["diag_3_category"] = df["diag_3"].apply(classify_icd9_diagnosis)

    # 5. Feature Engineering
    logger.info("Engineering healthcare features: length-of-stay, prior visits, medication complexity...")
    # Length of Stay
    df["length_of_stay"] = pd.to_numeric(df["time_in_hospital"], errors="coerce").fillna(1).astype(int)
    
    # Numeric Visit & Procedure Counts
    df["prior_inpatient"] = pd.to_numeric(df["number_inpatient"], errors="coerce").fillna(0).astype(int)
    df["prior_emergency"] = pd.to_numeric(df["number_emergency"], errors="coerce").fillna(0).astype(int)
    df["prior_outpatient"] = pd.to_numeric(df["number_outpatient"], errors="coerce").fillna(0).astype(int)
    df["total_prior_admissions"] = df["prior_inpatient"] + df["prior_emergency"] + df["prior_outpatient"]
    
    df["num_lab_procedures"] = pd.to_numeric(df["num_lab_procedures"], errors="coerce").fillna(0).astype(int)
    df["num_procedures"] = pd.to_numeric(df["num_procedures"], errors="coerce").fillna(0).astype(int)
    df["num_medications"] = pd.to_numeric(df["num_medications"], errors="coerce").fillna(0).astype(int)
    df["diagnosis_count"] = pd.to_numeric(df["number_diagnoses"], errors="coerce").fillna(1).astype(int)

    # Medication count variables
    active_meds = []
    for col in MEDICATION_COLS:
        if col in df.columns:
            # Med is active if dosage is Steady, Up, or Down (not 'No')
            active_meds.append((df[col].isin(["Steady", "Up", "Down"])).astype(int))
    if active_meds:
        df["active_diabetes_meds_count"] = sum(active_meds)
    else:
        df["active_diabetes_meds_count"] = 0

    df["medication_change_flag"] = (df["change"] == "Ch").astype(int)
    df["diabetes_med_flag"] = (df["diabetesMed"] == "Yes").astype(int)
    
    # Insulin treatment ordinal: 0: No, 1: Steady, 2: Down, 3: Up
    insulin_mapping = {"No": 0, "Steady": 1, "Down": 2, "Up": 3}
    df["insulin_treatment_code"] = df["insulin"].map(insulin_mapping).fillna(0).astype(int)

    # Lab testing flags: A1C and Max Glucose
    df["a1c_tested"] = (~df["A1Cresult"].isin(["None", "?", "nan", None])).astype(int)
    df["a1c_abnormal_high"] = df["A1Cresult"].isin([">8", ">7"]).astype(int)
    df["glucose_tested"] = (~df["max_glu_serum"].isin(["None", "?", "nan", None])).astype(int)
    df["glucose_abnormal_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(int)

    # Risk Flags
    df["high_los_flag"] = (df["length_of_stay"] >= 7).astype(int)
    df["frequent_inpatient_flag"] = (df["prior_inpatient"] >= 2).astype(int)

    # 6. Readmission Target Variables
    df["readmission_class"] = df["readmitted"].astype(str)
    # Binary 30-day readmission flag: 1 if '<30', else 0
    df["readmitted_30d_flag"] = (df["readmission_class"] == "<30").astype(int)
    
    tier_map = {
        "<30": "30-Day Readmission",
        ">30": "Late Readmission (>30d)",
        "NO": "No Readmission"
    }
    df["readmission_tier"] = df["readmission_class"].map(tier_map).fillna("No Readmission")

    # 7. Create Relational Tables
    logger.info("Generating normalized schema tables (admissions, diagnoses, patient_summary, readmission)...")
    
    # Table 1: admissions
    df_admissions = df[[
        "encounter_id", "patient_surrogate_key", "admission_type_id", "admission_type_desc",
        "discharge_disposition_id", "discharge_disposition_desc", "admission_source_id", "admission_source_desc",
        "time_in_hospital", "length_of_stay", "payer_code", "medical_specialty"
    ]].copy()
    
    # Table 2: diagnoses
    df_diagnoses = df[[
        "encounter_id", "patient_surrogate_key", "diag_1", "diag_1_category",
        "diag_2", "diag_2_category", "diag_3", "diag_3_category", "diagnosis_count"
    ]].copy()
    
    # Table 3: readmission
    df_readmission = df[[
        "encounter_id", "patient_surrogate_key", "readmission_class",
        "readmitted_30d_flag", "readmission_tier"
    ]].copy()

    # Table 4: patient_summary (Aggregated patient level view)
    df_patient_summary = df.groupby("patient_surrogate_key").agg(
        race=("race", "first"),
        gender=("gender", "first"),
        age_group=("age", "first"),
        total_encounters=("encounter_id", "count"),
        total_length_of_stay=("length_of_stay", "sum"),
        avg_length_of_stay=("length_of_stay", "mean"),
        total_prior_inpatient=("prior_inpatient", "max"),
        total_prior_emergency=("prior_emergency", "max"),
        total_prior_outpatient=("prior_outpatient", "max"),
        has_30d_readmission=("readmitted_30d_flag", "max"),
        active_diabetes_meds_count=("active_diabetes_meds_count", "mean")
    ).reset_index()

    # Table 5: Curated Analytical Data Mart (Denormalized & Feature-Enriched for BI & ML)
    mart_columns = [
        "encounter_id", "patient_surrogate_key", "race", "gender", "age",
        "admission_type_id", "admission_type_desc", "discharge_disposition_id",
        "discharge_disposition_desc", "admission_source_id", "admission_source_desc",
        "time_in_hospital", "length_of_stay", "medical_specialty", "payer_code",
        "num_lab_procedures", "num_procedures", "num_medications",
        "prior_inpatient", "prior_emergency", "prior_outpatient", "total_prior_admissions",
        "diag_1", "diag_1_category", "diag_2", "diag_2_category", "diag_3", "diag_3_category",
        "diagnosis_count", "max_glu_serum", "A1Cresult", "a1c_tested", "a1c_abnormal_high",
        "glucose_tested", "glucose_abnormal_high", "active_diabetes_meds_count",
        "medication_change_flag", "diabetes_med_flag", "insulin_treatment_code",
        "high_los_flag", "frequent_inpatient_flag", "readmission_class", "readmission_tier",
        "readmitted_30d_flag"
    ]
    df_mart = df[mart_columns].copy()

    # Save to Parquet and CSV
    df_admissions.to_csv(CLEANED_DIR / "admissions.csv", index=False)
    df_diagnoses.to_csv(CLEANED_DIR / "diagnoses.csv", index=False)
    df_patient_summary.to_csv(CLEANED_DIR / "patient_summary.csv", index=False)
    df_readmission.to_csv(CLEANED_DIR / "readmission.csv", index=False)
    
    df_mart.to_csv(CURATED_DIR / "hospital_readmission_mart.csv", index=False)
    df_mart.to_parquet(CURATED_DIR / "hospital_readmission_mart.parquet", index=False)

    logger.info(f"ETL completed successfully! Curated mart saved: {len(df_mart):,} rows.")
    
    summary = {
        "curated_records": len(df_mart),
        "unique_patients": df_mart["patient_surrogate_key"].nunique(),
        "readmitted_30d_count": int(df_mart["readmitted_30d_flag"].sum()),
        "readmitted_30d_rate_pct": round(float(df_mart["readmitted_30d_flag"].mean() * 100), 2),
        "primary_diagnoses_breakdown": df_mart["diag_1_category"].value_counts().to_dict(),
        "tables_generated": [
            "admissions.csv", "diagnoses.csv", "patient_summary.csv",
            "readmission.csv", "hospital_readmission_mart.parquet"
        ]
    }
    return summary

if __name__ == "__main__":
    from src.ingestion import ingest_raw_data
    from src.validation import validate_raw_encounters
    staging_file = Path("data/staging/raw_encounters.csv")
    if not staging_file.exists():
        ingest_raw_data()
    df_raw = pd.read_csv(staging_file, dtype=str)
    df_valid, _ = validate_raw_encounters(df_raw)
    summary = run_etl(df_valid)
    print("\n--- ETL SUMMARY ---")
    print(json.dumps(summary, indent=2))
