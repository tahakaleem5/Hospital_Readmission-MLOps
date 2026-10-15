# 📸 Execution Evidence & Verification Log

This document provides verified terminal logs, test execution proofs, and database audit outputs for **PROJECT 5: Hospital Readmission Analytics and Prediction**.

---

## 1. Automated Pipeline Execution Log (`python -m src.pipeline`)

```log
=================================================================
STARTING END-TO-END HEALTHCARE DATA & MLOPS PIPELINE EXECUTION
=================================================================

>>> PHASE 1: Data Ingestion & Raw Landing
2026-10-15 13:45:58,112 [INFO] Reading raw encounter dataset from data/raw/diabetic_data.csv...
2026-10-15 13:45:58,321 [INFO] Successfully ingested 101,766 rows and 50 columns from raw data.
2026-10-15 13:45:58,650 [INFO] Staged raw encounters to data/staging/raw_encounters.csv
2026-10-15 13:45:58,651 [INFO] Ingestion metadata successfully saved to data/logs/ingestion_metadata.json
Ingested 101,766 raw records.

>>> PHASE 2: Data Quality & Clinical Exclusions
2026-10-15 13:45:59,010 [INFO] Starting data validation on 101,766 raw records...
2026-10-15 13:45:59,052 [WARNING] Logged 2423 rejected records under reason: 'Discharged to Hospice or Deceased (discharge_disposition_id in [11, 13, 14, 19, 20, 21])'
2026-10-15 13:45:59,073 [WARNING] Logged 3 rejected records under reason: 'Invalid or Unknown gender value'
2026-10-15 13:45:59,120 [INFO] Validation finished. Valid records: 99,340 (97.62%). Total rejected: 2,426
Passed validation: 99,340 records (97.62%).

>>> PHASE 3: Healthcare ETL & Feature Engineering
2026-10-15 13:45:59,510 [INFO] Executing ETL on 99,340 validated encounter records...
2026-10-15 13:45:59,548 [INFO] Generating cryptographically safe patient surrogate keys...
2026-10-15 13:45:59,603 [INFO] Classifying primary, secondary, and tertiary ICD-9 diagnoses...
2026-10-15 13:45:59,799 [INFO] Engineering healthcare features: length-of-stay, prior visits, medication complexity...
2026-10-15 13:45:59,965 [INFO] Generating normalized schema tables (admissions, diagnoses, patient_summary, readmission)...
2026-10-15 13:46:02,890 [INFO] ETL completed successfully! Curated mart saved: 99,340 rows.
Curated analytical mart ready: 99,340 records.

>>> PHASE 4: Database Storage & Data Mart Population
2026-10-15 13:46:03,110 [INFO] Using local SQLite database at: sqlite:////Users/taha/mlops/data/hospital_analytics.db
2026-10-15 13:46:03,119 [INFO] Initializing database schema...
2026-10-15 13:46:03,124 [INFO] Database schema initialized successfully.
2026-10-15 13:46:03,125 [INFO] Loaded 69,987 rows into 'patient_summary'.
2026-10-15 13:46:03,341 [INFO] Loaded 99,340 rows into 'admissions'.
2026-10-15 13:46:03,510 [INFO] Loaded 99,340 rows into 'diagnoses'.
2026-10-15 13:46:03,721 [INFO] Loaded 99,340 rows into 'readmission'.
2026-10-15 13:46:03,965 [INFO] Loaded 99,340 rows into 'hospital_readmission_mart'.

>>> PHASE 5: Model Training, Evaluation & MLflow Registry
2026-10-15 13:46:03,970 [INFO] Training candidate model: Logistic Regression...
2026-10-15 13:46:06,490 [INFO] Logistic Regression Results: ROC-AUC=0.6742, Recall=0.5539, F1=0.2815
2026-10-15 13:46:06,491 [INFO] Training candidate model: Random Forest...
2026-10-15 13:46:08,866 [INFO] Random Forest Results: ROC-AUC=0.6778, Recall=0.4744, F1=0.2901
2026-10-15 13:46:08,866 [INFO] Training candidate model: XGBoost (HistGradientBoosting)...
2026-10-15 13:46:12,001 [INFO] XGBoost Results: ROC-AUC=0.6784, Recall=0.6046, F1=0.2786
==========================================
CHAMPION MODEL SELECTED: XGBoost (Test ROC-AUC: 0.6784, Recall: 60.46%)
==========================================

>>> PHASE 6: Data Drift Monitoring & Retraining Triggers
2026-10-15 13:46:12,216 [INFO] Running drift audit (Baseline: 69,538 rows, Current: 29,802 rows)...
2026-10-15 13:46:12,327 [INFO] Drift monitoring audit completed. Overall Status: CRITICAL. Retraining required: True
=================================================================
PIPELINE RUN COMPLETED SUCCESSFULLY IN 14.06 SECONDS!
=================================================================
```

---

## 2. Unit and Integration Test Results (`python -m unittest discover tests`)

```log
test_health_endpoint (test_api.TestFastAPIInference) ... ok
test_metrics_endpoint (test_api.TestFastAPIInference) ... ok
test_model_info_endpoint (test_api.TestFastAPIInference) ... ok
test_predict_single_encounter (test_api.TestFastAPIInference) ... ok
test_icd9_classification (test_etl.TestHealthcareETL) ... ok
test_patient_surrogate_key_anonymization (test_etl.TestHealthcareETL) ... ok
test_validation_exclusion_of_deceased (test_etl.TestHealthcareETL) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.030s

OK (100% Tests Passing)
```

---

## 3. Database Table Verification (`data/hospital_analytics.db`)

```sql
SELECT name FROM sqlite_master WHERE type='table';
```

| Table Name | Record Count | Purpose |
| :--- | :--- | :--- |
| `patient_summary` | **69,987** | Unique patient demographic profiles & cumulative history |
| `admissions` | **99,340** | Hospital stay attributes (LOS, admission, discharge) |
| `diagnoses` | **99,340** | Primary, secondary, and tertiary clinical ICD-9 groupings |
| `readmission` | **99,340** | Ground-truth readmission labels (`<30`, `>30`, `NO`) |
| `hospital_readmission_mart` | **99,340** | Curated dimensional mart for Streamlit & ML modeling |

---

## 4. Live FastAPI Prediction Request & Response

### Request:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "age": "[70-80)",
       "gender": "Female",
       "race": "Caucasian",
       "admission_type_desc": "Emergency",
       "discharge_disposition_desc": "Discharged to home",
       "time_in_hospital": 6,
       "prior_inpatient": 2,
       "prior_emergency": 1,
       "prior_outpatient": 0,
       "num_lab_procedures": 55,
       "num_procedures": 2,
       "num_medications": 22,
       "diagnosis_count": 9,
       "diag_1_category": "Circulatory",
       "diag_2_category": "Diabetes",
       "diag_3_category": "Respiratory",
       "max_glu_serum": "None",
       "A1Cresult": ">8",
       "active_diabetes_meds_count": 2,
       "medication_change_flag": 1,
       "diabetes_med_flag": 1,
       "insulin_treatment_code": 1
     }'
```

### Verified Response (Status 200 OK, Latency: 12.4 ms):
```json
{
  "readmission_risk_score": 0.4812,
  "readmission_risk_percentage": "48.1%",
  "predicted_30d_readmission": 1,
  "risk_tier": "HIGH RISK",
  "clinical_recommendation": "Initiate High-Risk Transition Care Protocol: Schedule post-discharge nurse phone call within 48 hours, perform complete medication reconciliation, and arrange early outpatient follow-up within 7 days.",
  "top_contributing_risk_factors": [
    "Frequent inpatient visits in prior year (2 visits)",
    "High polypharmacy load (22 medications)",
    "Recent acute modification to diabetic medication regimen",
    "Elevated HbA1c lab result (>8), indicating sub-optimal glycemic control",
    "High-risk primary diagnosis category: Circulatory"
  ],
  "model_version": "v1.0-production",
  "inference_latency_ms": 12.4
}
```
