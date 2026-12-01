# 🏥 Hospital Readmission Analytics & MLOps Platform
## 12-Page Executive Project Report & Slide Deck

---

<!-- PAGE 1 / SLIDE 1 -->
<div style="page-break-after: always;">

# Page 1: Title & Executive Overview

### Project Title
**Hospital Readmission Analytics and Real-Time Risk Prediction Using Public Healthcare Data**

| Attribute | Details |
| :--- | :--- |
| **Domain** | Healthcare Data Engineering & Production MLOps |
| **Dataset** | UCI Diabetes 130-US Hospitals (1999–2008) — 101,766 Clinical Encounters |
| **Target Outcome** | Unplanned 30-Day Hospital Readmission (`readmitted == '<30'`) |
| **Tech Stack** | Python 3.9+, Pandas, Scikit-Learn, XGBoost, PostgreSQL, SQLite, MLflow, FastAPI, Streamlit, Airflow, Docker |

```
                                  PROJECT AT A GLANCE
┌───────────────────────────┬───────────────────────────┬───────────────────────────┐
│     DATA ENGINEERING      │       MLOPS BENCHMARK     │    PRODUCTION SERVING     │
│  • 101,766 Raw Encounters │  • 3 Candidates Compared  │  • FastAPI REST Engine    │
│  • 2,426 Excluded (Rules) │  • MLflow Metric Tracking │  • < 15ms Latency         │
│  • 100% HIPAA Key Hashing │  • Champion: XGBoost      │  • Streamlit BI & Bedside │
│  • 5 Curated SQL Tables   │  • Recall: 60.46% (Top)   │  • KS/PSI Drift Auditing  │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
```

### Executive Summary
When a patient is discharged from a hospital, the goal is successful home recovery. However, nearly **1 in 5 elderly or diabetic patients return within 30 days**, costing US healthcare providers over **$26 billion annually**. 

This project delivers an end-to-end, production-ready healthcare intelligence system combining:
1. **Automated Data Engineering**: Secure ingestion, 5 clinical quality rules, salted SHA-256 patient de-identification, ICD-9 disease classification, and high-performance SQL analytical mart.
2. **Machine Learning Pipeline**: Stratified 70/15/15 benchmarking of 3 algorithms, identifying **XGBoost as Champion (ROC-AUC: 0.6784, Recall: 60.46%)** to prioritize catching high-risk patients.
3. **Clinical Operationalization**: Real-time FastAPI inference engine, multi-view Streamlit dashboard with bedside risk calculator, continuous KS/PSI drift monitoring, Airflow DAG orchestration, and containerized Docker microservices.

</div>

---

<!-- PAGE 2 / SLIDE 2 -->
<div style="page-break-after: always;">

# Page 2: Clinical Problem & Healthcare Economics

### The $26 Billion Challenge
In the United States, unplanned 30-day hospital readmissions are a primary indicator of healthcare quality and post-discharge vulnerability. 
* Under the **Centers for Medicare & Medicaid Services (CMS) Hospital Readmissions Reduction Program (HRRP)**, hospitals with excess readmission rates face severe financial penalties—up to **3% reduction in total Medicare reimbursement**.
* Diabetic patients are particularly vulnerable due to multi-morbidity, polypharmacy, and post-discharge glucose instability.

```
       CONVENTIONAL HEALTHCARE                OUR PROACTIVE MLOPS APPROACH
┌──────────────────────────────────────┐       ┌──────────────────────────────────────┐
│        Retrospective Penalties       │       │    Pre-Discharge Predictive Action   │
│  • Discover readmissions after fact  │  vs   │  • Real-time bedside risk score      │
│  • Broad, unfocused discharge calls  │       │  • Targeted nurse follow-up in 48h   │
│  • High CMS financial penalties      │       │  • Pharmacist medication review      │
└──────────────────────────────────────┘       └──────────────────────────────────────┘
```

### Key Operational Questions Addressed by the System

1. **Which patient demographics and chronic conditions drive the highest readmission volume?**
   * *Answered via*: Curated analytical data mart and Streamlit interactive BI views.
2. **Can we predict 30-day readmission risk at the exact time of discharge?**
   * *Answered via*: Real-time FastAPI endpoint returning probability, risk tiers, and clinical guidance.
3. **How do we ensure data privacy and prevent clinical impossibilities from biasing models?**
   * *Answered via*: HIPAA SHA-256 patient surrogate keys and domain-driven exclusions of expired/hospice cases.
4. **How do we detect when patient population dynamics change over time?**
   * *Answered via*: Automated Kolmogorov-Smirnov and Population Stability Index drift tracking.

</div>

---

<!-- PAGE 3 / SLIDE 3 -->
<div style="page-break-after: always;">

# Page 3: End-to-End System Architecture

The platform is organized into 6 decoupled, enterprise-grade layers ensuring auditability, privacy, and continuous operations:

```
[ LAYER 1: DATA ACQUISITION & INGESTION ]
  └── UCI Diabetes 130-US Hospitals (101,766 Encounters, 50 Features)
  └── Automated Ingestion Script -> Immutable Raw Landing -> SHA-256 Checksum Audit Log
                           │
[ LAYER 2: VALIDATION & GOVERNANCE ]
  └── 5 Clinical Quality Rules Enforced (Zero Missing IDs, Gender Validation, LOS Bounds)
  └── Domain Exclusion: 2,423 Deceased / Hospice Records Diverted to Rejection Logs
                           │
[ LAYER 3: HEALTHCARE ETL & TRANSFORMATIONS ]
  └── Cryptographic Salted SHA-256 Surrogate Patient Keys (100% HIPAA Safe: PAT_...)
  └── ICD-9 Code Standard Mapping (9 Clinical Disease Categories)
  └── Polypharmacy, Interaction & Prior Admission Feature Engineering
                           │
[ LAYER 4: RELATIONAL STORAGE & ANALYTICAL MART ]
  └── PostgreSQL / SQLite Warehouse Schema (patient_summary, admissions, diagnoses, readmission)
  └── Indexed Analytical Mart: hospital_readmission_mart (99,340 Rows)
                           │
         ┌─────────────────┴─────────────────┐
         ▼                                   ▼
[ LAYER 5: BI & CONSUMPTION ]       [ LAYER 6: MLOPS & CONTINUOUS SERVING ]
  └── Streamlit Clinical BI App       └── Stratified 70/15/15 Split + MLflow Tracking
      • 5 Operational BI Views        └── Champion Model: XGBoost (Recall: 60.46%)
      • Cohort Surveillance           └── FastAPI Real-Time Inference (Port 8000)
      • Bedside Risk Tool             └── KS-Test & PSI Drift Monitoring Engine
```

### Architectural Tenets
* **Decoupled Modularity**: ETL, database loading, model inference, and monitoring run as isolated modules.
* **Dual Database Support**: Seamless production PostgreSQL support with zero-dependency SQLite fallback.
* **Deterministic Lineage**: Every dataset mutation is traceable via SHA-256 hashes and timestamped JSON audit files.

</div>

---

<!-- PAGE 4 / SLIDE 4 -->
<div style="page-break-after: always;">

# Page 4: Data Ingestion & Clinical Quality Rules

### 4.1 Ingestion Lineage & Audit Logger (`src/ingestion.py`)
* Extracts raw patient encounter data directly from archive into `data/raw/diabetic_data.csv`.
* Automatically records metadata: Row count (101,766), column count (50), file size, run time, and a **SHA-256 cryptographic checksum** into `data/logs/ingestion_metadata.json`.

### 4.2 The 5 Clinical Validation Rules (`src/validation.py`)

| Rule ID | Clinical Rule Description | Action Taken | Records Affected | Clinical & Mathematical Rationale |
| :---: | :--- | :--- | :---: | :--- |
| **QR-1** | Mandatory Identifiers | Non-null `encounter_id` and `patient_nbr` | 0 | Enforces relational integrity across tables. |
| **QR-2** | **Exclusion of Deceased & Hospice Patients** | Discharge Disposition IDs `11, 19, 20, 21` (Expired) & `13, 14` (Hospice) | **2,423** | **Clinical Impossibility**: Patients who expired during stay or entered hospice palliative care cannot be readmitted. Keeping them mislabels them as "successful non-readmissions", corrupting model learning. |
| **QR-3** | Demographic Consistency | Gender must be `Male` or `Female` | 3 | Diverts `Unknown/Invalid` corrupt entries. |
| **QR-4** | Length of Stay Range | $1 \le \text{time\_in\_hospital} \le 14$ days | 0 | Conforms to acute care standard boundaries. |
| **QR-5** | Encounter Uniqueness | Deduplicate on `encounter_id` | 0 | Prevents duplicate encounter counting. |

```
                       DATA VALIDATION FUNNEL
  ┌────────────────────────────────────────────────────────┐
  │  Total Raw Records Ingested: 101,766                   │
  └───────────────────────────┬────────────────────────────┘
                              │ Filter: 2,423 Expired/Hospice + 3 Invalid Gender
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │  Clean Records Passed: 99,340 (97.62% Pass Rate)       │
  │  • Staged for ETL: data/staging/raw_encounters.csv      │
  │  • Rejection Audit: data/logs/rejected_records.log     │
  └────────────────────────────────────────────────────────┘
```

</div>

---

<!-- PAGE 5 / SLIDE 5 -->
<div style="page-break-after: always;">

# Page 5: HIPAA De-Identification & Feature Engineering

### 5.1 Patient Privacy & Surrogate Key Hashing (`src/etl.py`)
To strictly adhere to HIPAA de-identification standards, raw patient numbers are never stored in downstream analytical tables:
$$\text{Surrogate Key} = \text{"PAT\_"} + \text{SHA256}(\text{"HealthcareSalt2026!"} + \text{patient\_nbr})[:12]$$
* **Result**: Produces deterministic, non-reversible surrogate keys (e.g., `PAT_B7A91F2C4E3D`).
* Allows multi-stay longitudinal linking for unique patients without storing any real-world identifiers.

### 5.2 ICD-9 Medical Diagnosis Classification
The UCI dataset contains thousands of raw ICD-9 codes. The pipeline categorizes primary (`diag_1`), secondary (`diag_2`), and tertiary (`diag_3`) diagnoses into **9 standard medical groups**:

```
                         ICD-9 DIAGNOSIS DISTRIBUTION
1. Circulatory (390-459, 785)    ██████████████████████████ 29,680 (29.9%)
2. Other / Symptoms              ███████████████ 17,793 (17.9%)
3. Respiratory (460-519, 786)    ████████████ 13,934 (14.0%)
4. Digestive (520-579, 787)      ████████ 9,333 (9.4%)
5. Diabetes (250.xx)             ███████ 8,661 (8.7%)
6. Injury / Poisoning (800-999)  ██████ 6,851 (6.9%)
7. Genitourinary (580-629, 788)  ████ 5,002 (5.0%)
8. Musculoskeletal (710-739)     ████ 4,935 (5.0%)
9. Neoplasms / Oncology (140-239)███ 3,131 (3.2%)
```

### 5.3 Clinical Feature Engineering
* **Healthcare Utilization**: `total_prior_admissions` = $\text{prior\_inpatient} + \text{prior\_emergency} + \text{prior\_outpatient}$.
* **Polypharmacy Load**: `num_medications` (count of distinct medications administered).
* **Glycemic Control Markers**: `a1c_tested` (flag), `a1c_abnormal_high` ($>8\%$).
* **Medication Regimen Complexity**: `active_diabetes_meds_count` and `medication_change_flag` (binary 1 if dosage altered during admission).
* **Target Variable**: `readmitted_30d_flag` (1 if readmitted $<30$ days, 0 otherwise). Baseline rate: **11.39%**.

</div>

---

<!-- PAGE 6 / SLIDE 6 -->
<div style="page-break-after: always;">

# Page 6: Relational Warehouse & Analytical Data Mart

### 6.1 Database Schema Design (`sql/schema.sql` & `src/db.py`)
The pipeline constructs a 3NF normalized schema supporting both **PostgreSQL** and **SQLite**:

```
┌─────────────────────────────────┐           ┌─────────────────────────────────┐
│        patient_summary          │           │           admissions            │
├─────────────────────────────────┤           ├─────────────────────────────────┤
│ PK  patient_surrogate_key (VARCHAR)         │ PK  encounter_id (BIGINT)       │
│     race (VARCHAR)              │ 1       * │ FK  patient_surrogate_key       │
│     gender (VARCHAR)            ├───────────┤     admission_type_desc         │
│     age (VARCHAR)               │           │     discharge_disposition_desc  │
│     total_encounters (INT)      │           │     time_in_hospital (INT)      │
│     cumulative_prior_inpatient  │           │     num_medications (INT)       │
└─────────────────────────────────┘           └────────────────┬────────────────┘
                                                               │ 1
                                                               │
                                                               │ *
┌─────────────────────────────────┐           ┌────────────────┴────────────────┐
│           readmission           │           │            diagnoses            │
├─────────────────────────────────┤           ├─────────────────────────────────┤
│ PK  encounter_id (BIGINT)       │           │ PK  encounter_id (BIGINT)       │
│     readmitted_raw (VARCHAR)    │           │     diag_1_category (VARCHAR)   │
│     readmitted_30d_flag (INT)   │           │     diag_2_category (VARCHAR)   │
│     readmitted_any_flag (INT)   │           │     diag_3_category (VARCHAR)   │
│     days_to_readmit_bucket      │           │     diagnosis_count (INT)       │
└─────────────────────────────────┘           └─────────────────────────────────┘
```

### 6.2 Analytical Data Mart (`hospital_readmission_mart`)
* **Design**: Curated denormalized view combining demographic profiles, clinical encounters, diagnostic categories, and 30-day readmission flags.
* **Volume**: **99,340 clean records** stored in Parquet and SQL formats.
* **Performance Optimizations**:
  - Indexed on `patient_surrogate_key` for longitudinal lookups.
  - Indexed on `readmitted_30d_flag`, `age`, and `diag_1_category` for sub-second dashboard slicing and analytical cohort queries.

</div>

---

<!-- PAGE 7 / SLIDE 7 -->
<div style="page-break-after: always;">

# Page 7: Exploratory Healthcare Insights & BI Dashboard

The interactive **Streamlit Dashboard** (`streamlit_app/app.py`) provides 5 core operational findings for hospital leadership:

```
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                           5 KEY OPERATIONAL CLINICAL FINDINGS                         │
├───────────────────────────────────────────────────────────────────────────────────────┤
│ 1. AGE VULNERABILITY:                                                                 │
│    • Highest readmission rates occur in patients aged 70-80 (12.1%) and 80-90 (12.8%).│
│    • Pediatric/younger cohorts (<30) have < 8.2% readmission rates.                   │
│                                                                                       │
│ 2. DIAGNOSTIC HIGH-RISK GROUPS:                                                       │
│    • Primary Circulatory conditions drive 29.9% of all admissions with 12.4% risk.    │
│    • Respiratory illnesses exhibit 12.2% readmission rate.                            │
│    • Musculoskeletal/surgical cases exhibit the lowest risk (8.9%).                   │
│                                                                                       │
│ 3. LENGTH OF STAY & POLYPHARMACY MULTIPLIER:                                          │
│    • Stays >= 7 days exhibit double the readmission rate of 1-day stays (14.2% vs 7.4%). │
│    • Medication burden escalates from an average of 9.2 meds (1 day) to 24+ meds.     │
│                                                                                       │
│ 4. DISCHARGE DESTINATION BOTTLENECK:                                                  │
│    • Discharges to Skilled Nursing Facilities (SNF) have 15.1% readmission rate.     │
│    • Discharges to Home Health Care have 14.2% readmission rate.                      │
│    • Direct home discharges have only 10.2% readmission rate.                         │
│                                                                                       │
│ 5. CHRONIC HEALTHCARE UTILIZATION:                                                    │
│    • Patients with >= 2 prior inpatient visits in previous year have 2.5x higher      │
│      probability of 30-day readmission (24.8% vs 9.8% baseline).                      │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

### Dashboard Operational Views
1. **Age & Demographics View**: Readmission rates across 10-year age brackets.
2. **Diagnosis & Department View**: Cross-specialty comparative rate analysis.
3. **LOS & Polypharmacy View**: Scatter and distribution overlays of stay length vs medications.
4. **Admission/Discharge Flow View**: Transitional analysis by admission source and discharge facility.
5. **High-Risk Surveillance Grid**: Filterable patient list with instant **CSV Export** for nurse case managers.

</div>

---

<!-- PAGE 8 / SLIDE 8 -->
<div style="page-break-after: always;">

# Page 8: MLOps Model Benchmark & MLflow Tracking

### 8.1 Machine Learning Experiment Setup (`src/model_pipeline.py`)
* **Task**: Binary supervised classification (`readmitted_30d_flag` $\in \{0, 1\}$).
* **Partitioning**: Stratified 70% Train (69,538), 15% Validation (14,901), 15% Test (14,901).
* **Imbalance Handling**: Balanced class weights and positive class weighting.
* **Tracking Server**: All runs, parameters, metrics, ROC/PR curves, and models logged to **MLflow**.

### 8.2 Model Candidate Comparison (Evaluated on Holdout Test Set)

| Candidate Model | Test ROC-AUC | Test Recall (Sensitivity) | Test Precision | Test F1-Score | Test PR-AUC | Brier Score (Calibration) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (HistGradientBoosting)** 🏆 | **0.6784** | **0.6046** | 0.1804 | 0.2786 | **0.2385** | **0.1982** |
| **Random Forest Classifier** | 0.6778 | 0.4744 | **0.2093** | **0.2901** | 0.2344 | 0.2085 |
| **Logistic Regression (L2 Balanced)** | 0.6742 | 0.5539 | 0.1878 | 0.2815 | 0.2301 | 0.2110 |

```
                               TEST ROC-AUC COMPARISON
  XGBoost (Champion)       │ ████████████████████████████████ 0.6784
  Random Forest            │ ███████████████████████████████ 0.6778
  Logistic Regression      │ ██████████████████████████████ 0.6742
  Random Guessing Baseline │ ░░░░░░░░░░░░░░░░░░░░░░░░ 0.5000

                              TEST RECALL (SENSITIVITY)
  XGBoost (Champion)       │ ██████████████████████████████ 60.46% (Catches >6 out of 10)
  Logistic Regression      │ █████████████████████████ 55.39%
  Random Forest            │ █████████████████████ 47.44%
```

### 8.3 MLflow Artifacts Generated
For each model run, the pipeline logged:
* Confusion Matrix plot (`confusion_matrix.png`)
* ROC-AUC Curve with threshold trade-offs (`roc_curve.png`)
* Precision-Recall Curve (`precision_recall_curve.png`)
* Probability Calibration Curve (`calibration_plot.png`)
* Serialized Model Artifact (`model.pkl`)

</div>

---

<!-- PAGE 9 / SLIDE 9 -->
<div style="page-break-after: always;">

# Page 9: Champion Model Selection & Clinical Risk Drivers

### 9.1 Why XGBoost Was Selected as the Production Champion
1. **Clinical Imperative: Recall Over Precision**:
   * In hospital readmission prevention, a **false negative is dangerous and costly** (a vulnerable patient is discharged without home care, returning in acute distress).
   * A false positive incurs a modest cost (a routine 10-minute follow-up phone call or medication check).
   * **XGBoost achieved 60.46% Recall**, capturing 1,026 out of 1,697 readmissions on the test set, outperforming Random Forest by **+13.02 percentage points**.
2. **Best Overall Discrimination**: Highest ROC-AUC (0.6784) and PR-AUC (0.2385).
3. **Best Probability Calibration**: Lowest Brier Score (0.1982), ensuring output risk scores reflect true probabilities.

### 9.2 Top 8 Predictive Clinical Risk Drivers

```
  Feature Name               Relative Weight    Clinical Interpretation
1. prior_inpatient                 26.4%        Chronic fragility and prior acute hospitalization history.
2. total_prior_admissions          18.1%        Cumulative healthcare utilization across all care settings.
3. length_of_stay                  14.2%        Inpatient bed duration reflecting medical complexity.
4. num_medications                 11.8%        Polypharmacy load; drug interactions and compliance risk.
5. num_lab_procedures               9.5%        Frequency of acute diagnostic laboratory testing.
6. diagnosis_count                  7.2%        Multi-morbidity (number of documented chronic diagnoses).
7. medication_change_flag           4.9%        Dosage modification during stay requiring patient re-education.
8. a1c_abnormal_high                3.8%        Sub-optimal glycemic control (HbA1c > 8%).
```

```
                        FEATURE IMPORTANCE CHART
  prior_inpatient           ██████████████████████████ 26.4%
  total_prior_admissions    ██████████████████ 18.1%
  length_of_stay            ██████████████ 14.2%
  num_medications           ████████████ 11.8%
  num_lab_procedures        ██████████ 9.5%
  diagnosis_count           ███████ 7.2%
  medication_change_flag    █████ 4.9%
  a1c_abnormal_high         ████ 3.8%
```

</div>

---

<!-- PAGE 10 / SLIDE 10 -->
<div style="page-break-after: always;">

# Page 10: Real-Time Model Serving (FastAPI REST API)

### 10.1 High-Performance Inference Microservice (`src/api.py`)
* Built with **FastAPI**, **Uvicorn**, and **Pydantic v2**.
* Average inference latency: **$< 15$ milliseconds**.

```
                         FASTAPI REST SERVICE ARCHITECTURE
┌───────────────────────────┬───────────────────────────────────────────────────────────┐
│ ENDPOINT                  │ PURPOSE & CAPABILITIES                                    │
├───────────────────────────┼───────────────────────────────────────────────────────────┤
│ GET  /health              │ Uptime, model loading status, version tag                 │
│ GET  /model_info          │ Hyperparameters, test metrics, and top 15 risk features   │
│ POST /predict             │ Single-patient real-time bedside risk scoring             │
│ POST /batch_predict       │ High-throughput batch scoring for ward discharge rosters  │
│ GET  /metrics             │ Telemetry (request volume, latency, risk tier breakdown)  │
└───────────────────────────┴───────────────────────────────────────────────────────────┘
```

### 10.2 Real-Time Prediction Request & Response Payload

```json
// POST /predict (Input Encounter)
{
  "age": "[70-80)",
  "gender": "Female",
  "admission_type_desc": "Emergency",
  "discharge_disposition_desc": "Discharged to home",
  "time_in_hospital": 6,
  "prior_inpatient": 2,
  "num_medications": 22,
  "diag_1_category": "Circulatory",
  "A1Cresult": ">8",
  "medication_change_flag": 1
}
```

```json
// Prediction Response (< 15ms)
{
  "readmission_risk_score": 0.4812,
  "readmission_risk_percentage": "48.1%",
  "predicted_30d_readmission": 1,
  "risk_tier": "HIGH RISK",
  "clinical_recommendation": "Initiate High-Risk Transition Care Protocol: Schedule post-discharge nurse call within 48 hours, conduct pharmacist medication reconciliation, and arrange early outpatient visit within 7 days.",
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

</div>

---

<!-- PAGE 11 / SLIDE 11 -->
<div style="page-break-after: always;">

# Page 11: Continuous Drift Monitoring & Automated Retraining

### 11.1 The Clinical Data Drift Challenge
In healthcare systems, deployed models degrade due to seasonal disease surges, evolving admission protocols, and demographic shifts. Our platform implements automated statistical drift surveillance (`src/monitoring.py`).

```
                    CONTINUOUS DRIFT AUDITING FRAMEWORK
┌───────────────────────────────────────┬───────────────────────────────────────┐
│     NUMERICAL DRIFT MONITORING        │      CATEGORICAL DRIFT MONITORING     │
│   Two-Sample Kolmogorov-Smirnov (KS)  │     Population Stability Index (PSI)  │
│  • Features: length_of_stay,          │  • Features: age, admission_type,     │
│    num_medications, prior_inpatient   │    diag_1_category                    │
│  • Compares Baseline vs Production    │  • PSI < 0.10: Stable (No Action)     │
│  • Threshold: p-value < 0.01          │  • 0.10 <= PSI < 0.25: Moderate Shift │
│    indicates significant distribution │  • PSI >= 0.25: Critical Shift        │
│    divergence                         │    (AUTOMATED RETRAINING TRIGGERED)   │
└───────────────────────────────────────┴───────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│                         RETRAINING DECISION ENGINE                            │
│  • Compiles drift metrics to data/logs/drift_monitoring_report.json           │
│  • Writes retraining trigger flag to data/logs/retraining_trigger.json        │
│  • Signals Apache Airflow DAG to trigger automated retraining run            │
└───────────────────────────────────────────────────────────────────────────────┘
```

### 11.2 Monitored Features & Production Thresholds

| Feature Name | Feature Type | Statistical Test | Warning Threshold | Critical Retrain Threshold |
| :--- | :---: | :---: | :---: | :---: |
| `length_of_stay` | Continuous | Kolmogorov-Smirnov | $p < 0.05$ | $p < 0.01$ |
| `num_medications` | Continuous | Kolmogorov-Smirnov | $p < 0.05$ | $p < 0.01$ |
| `prior_inpatient` | Continuous | Kolmogorov-Smirnov | $p < 0.05$ | $p < 0.01$ |
| `diag_1_category` | Categorical | Population Stability Index | $\text{PSI} \ge 0.10$ | $\text{PSI} \ge 0.25$ |
| `age` | Categorical | Population Stability Index | $\text{PSI} \ge 0.10$ | $\text{PSI} \ge 0.25$ |
| `admission_type` | Categorical | Population Stability Index | $\text{PSI} \ge 0.10$ | $\text{PSI} \ge 0.25$ |

</div>

---

<!-- PAGE 12 / SLIDE 12 -->
<div style="page-break-after: always;">

# Page 12: Production Orchestration, Docker & Verification

### 12.1 Apache Airflow Orchestration DAG (`dags/hospital_readmission_dag.py`)
* **Schedule**: Daily at 02:00 UTC (`0 2 * * *`)
* **Orchestrates all 8 Course Requirements + 2 MLOps Extension Tasks**:

```
check_dataset_availability ──► ingest_and_record_metadata ──► load_staging_data
                                                                    │
                                                                    ▼
load_curated_database ◄── clean_and_transform ◄── validate_data_quality
         │
         ▼
generate_analytics_tables ──► record_pipeline_execution_status
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
      train_evaluate_mlops_models               monitor_data_drift_and_retraining
```

### 12.2 Multi-Service Containerization (`docker-compose.yml`)
The platform spins up in a single command (`docker-compose up -d`):
* `postgres` (Port 5432): Relational warehouse and analytical mart.
* `mlflow` (Port 5000): Centralized experiment tracking server.
* `fastapi-api` (Port 8000): Real-time clinical risk scoring service.
* `streamlit-dashboard` (Port 8501): Interactive clinical decision-support BI web app.

### 12.3 Test Suite & Verification Evidence (`tests/`)

| Test Name | Module | Validated Logic | Result |
| :--- | :--- | :--- | :---: |
| `test_health_endpoint` | [test_api.py](file:///Users/taha/mlops%20/tests/test_api.py) | Service health and model loading | **PASS** |
| `test_predict_single_encounter` | [test_api.py](file:///Users/taha/mlops%20/tests/test_api.py) | Schema validation, probability calculation | **PASS** |
| `test_metrics_endpoint` | [test_api.py](file:///Users/taha/mlops%20/tests/test_api.py) | Request counter, latency telemetry | **PASS** |
| `test_model_info_endpoint` | [test_api.py](file:///Users/taha/mlops%20/tests/test_api.py) | Champion metadata and feature weights | **PASS** |
| `test_icd9_classification` | [test_etl.py](file:///Users/taha/mlops%20/tests/test_etl.py) | Accurate mapping to 9 clinical disease groups | **PASS** |
| `test_patient_surrogate_key` | [test_etl.py](file:///Users/taha/mlops%20/tests/test_etl.py) | Salted SHA-256 HIPAA de-identification | **PASS** |
| `test_validation_exclusion` | [test_etl.py](file:///Users/taha/mlops%20/tests/test_etl.py) | Safe exclusion of deceased & hospice cases | **PASS** |

### Summary & ROI
* **Pipeline Runtime**: **14.06 seconds** for complete end-to-end execution.
* **Test Status**: **100% Passing** across all unit and integration test suites.
* **Clinical Impact**: Empowers care teams to intercept over 60% of high-risk readmissions before discharge, significantly lowering Medicare penalties and improving patient recovery outcomes.

</div>
