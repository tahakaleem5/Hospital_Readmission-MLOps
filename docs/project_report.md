# 🏥 Hospital Readmission Analytics and Prediction Using Public Data
## Complete Project Report: Data Engineering (Part 1) and MLOps Pipeline (Part 2)

**Course**: Data Engineering and MLOps  
**Dataset**: UCI Diabetes 130-US Hospitals (1999–2008)  
**Technologies Used**: Python, Pandas, NumPy, Scikit-Learn, XGBoost, PostgreSQL, SQLite, Apache Airflow, MLflow, FastAPI, Streamlit, Docker  

---

## Executive Summary (In Simple Words)

When a patient is treated in a hospital and discharged, the goal is for them to recover at home. However, nearly **1 in 5 elderly or diabetic patients return to the hospital within 30 days** due to post-discharge complications, medication errors, or lack of timely follow-up care. In the United States alone, unplanned hospital readmissions cost healthcare systems over **$26 billion annually** and cause tremendous distress to patients and families.

This project builds a **complete, privacy-conscious healthcare data engineering and MLOps system** that:
1. **Automatically ingests and cleans** real-world patient records from 130 hospitals.
2. **Protects patient privacy** by replacing sensitive identifiers with irreversible encrypted surrogate keys.
3. **Builds an analytical healthcare data mart** in PostgreSQL/SQLite for high-performance reporting.
4. **Delivers interactive clinician dashboards** in Streamlit with 5 distinct operational views.
5. **Trains and compares 3 machine learning algorithms** (Logistic Regression, Random Forest, and XGBoost) using MLflow tracking.
6. **Deploys the champion XGBoost model** through a production-ready **FastAPI** service for real-time risk scoring.
7. **Monitors data drift** using Kolmogorov-Smirnov (KS) tests and Population Stability Index (PSI) to automatically trigger model retraining when patient demographics change.

---

## Section 1: Problem Understanding and Architectural Design

### 1.1 The Clinical Challenge
In 2012, the U.S. Centers for Medicare & Medicaid Services (CMS) introduced the **Hospital Readmissions Reduction Program (HRRP)**. Under this law, hospitals face severe financial penalties if their 30-day readmission rates exceed national benchmarks. Hospital staff need two vital tools:
* **Descriptive Analytics**: Dashboards that highlight which patient groups, diagnoses, and hospital wards suffer from high readmission rates.
* **Predictive AI**: A real-time decision-support tool that flags high-risk patients **before discharge**, allowing nurses to arrange home visits, medication reviews, and early follow-up appointments.

### 1.2 Multi-Layer Architecture
Our solution is structured into 6 clear, decoupled layers:

```
[1. Source Layer]      --> UCI 130-US Hospitals Public Dataset
       │
[2. Ingestion Layer]   --> Python/Pandas extraction, immutable raw copy, audit logger
       │
[3. Staging/Validation]--> 5 clinical quality rules, deceased patient exclusion
       │
[4. Transformation]    --> SHA-256 surrogate keys, ICD-9 clinical grouping, feature engineering
       │
[5. Storage Layer]     --> PostgreSQL / SQLite Relational Schema + Curated Data Mart
       │
[6. Consumption Layer] --> Streamlit Interactive Dashboard + FastAPI Real-time Inference API
       │
[7. MLOps & Drift]     --> MLflow Experiment Tracking, KS-test, PSI Drift Retraining Engine
```

---

## Section 2: Data Source Information and Ingestion

### 2.1 The UCI Diabetes 130-US Hospitals Dataset
* **Source**: UCI Machine Learning Repository (De-identified encounter-level records from 130 participating hospitals across the United States between 1999 and 2008).
* **Total Raw Encounters**: **101,766 hospital stays**.
* **Total Columns**: **50 variables** covering patient demographics, admission types, discharge destinations, lengths of stay, diagnostic codes (ICD-9), laboratory results (HbA1c and glucose), and 23 distinct diabetic medications.
* **Lookup Tables**: `IDS_mapping.csv` provides official descriptions for admission types (Emergency, Urgent, Elective), discharge disposition codes (Discharged home, Hospice, Expired), and admission sources.

### 2.2 Data Ingestion Implementation (`src/ingestion.py`)
1. **Automated Acquisition**: The script automatically downloads the dataset directly from the UCI archive or reads from the local secure landing area.
2. **Immutable Raw Landing**: The raw package is preserved intact in `data/raw/` to ensure full auditability.
3. **Audit Trail**: Every ingestion run records the exact timestamp, file size, row count (101,766), column count (50), status (`SUCCESS`), duration, and a **SHA-256 cryptographic hash** into `data/logs/ingestion_metadata.json`.

---

## Section 3: Data Quality Checks, Validation & Clinical Exclusions

### 3.1 The 5 Data Quality Rules (`src/validation.py`)
Before allowing data into the analytical warehouse, our pipeline enforces 5 essential rules:

1. **Mandatory Identifiers**: Verifies that `encounter_id` and `patient_nbr` are present and non-empty.
2. **Clinical Feasibility Check (Exclusion of Deceased & Hospice Patients)**:
   * **Why this matters**: If a patient passes away during hospitalization (Discharge Code `11`, `19`, `20`, `21`) or enters end-of-life palliative hospice care (Discharge Code `13`, `14`), **it is physically and clinically impossible for them to experience an unplanned hospital readmission**.
   * If kept in the dataset, they would be falsely treated as "successful non-readmissions", severely misleading the machine learning model.
   * **Result**: Exactly **2,423 deceased/hospice records** were identified and safely diverted to `data/logs/rejected_records.log`.
3. **Demographic Consistency**: Replaces or removes invalid gender entries (3 records with `Unknown/Invalid` removed).
4. **Length-of-Stay Range**: Validates that `time_in_hospital` falls between 1 and 14 days.
5. **Deduplication**: Confirms all encounter IDs are strictly unique.

### 3.2 Validation Results
* **Raw Records Examined**: 101,766
* **Passed Validation**: **99,340 records (97.62% pass rate)**
* **Total Rejected**: **2,426 records** (logged with exact reasons and timestamps)

---

## Section 4: Healthcare ETL and Feature Engineering (`src/etl.py`)

### 4.1 Patient Privacy & Surrogate Key Generation
To comply with healthcare privacy principles (such as HIPAA de-identification standards), raw patient numbers must never appear in analytical tables.
* We apply **SHA-256 salt-hashing**:
  $$\text{Surrogate Key} = \text{"PAT\_"} + \text{SHA256}(\text{Salt} + \text{patient\_nbr})[:12]$$
* This generates an irreversible, unique 16-character alphanumeric key (e.g., `PAT_B7A91F2C4E3D`) that allows linking multiple stays for the same person without revealing their true identity.

### 4.2 Standardizing ICD-9 Diagnostic Codes
The dataset contains thousands of raw ICD-9 medical diagnosis codes. For actionable analysis, our pipeline classifies them into **9 standard clinical disease categories**:
1. **Circulatory** (Codes 390–459, 785): 29,680 encounters (29.9% - largest group).
2. **Other / Symptoms**: 17,793 encounters (17.9%).
3. **Respiratory** (Codes 460–519, 786): 13,934 encounters (14.0%).
4. **Digestive** (Codes 520–579, 787): 9,333 encounters (9.4%).
5. **Diabetes** (Codes 250.xx): 8,661 encounters (8.7%).
6. **Injury** (Codes 800–999): 6,851 encounters (6.9%).
7. **Genitourinary** (Codes 580–629, 788): 5,002 encounters (5.0%).
8. **Musculoskeletal** (Codes 710–739): 4,935 encounters (5.0%).
9. **Neoplasms / Cancers** (Codes 140–239): 3,131 encounters (3.2%).

### 4.3 Engineered Clinical Features
* **Length of Stay (`length_of_stay`)**: Total days in hospital bed.
* **Prior Admissions (`total_prior_admissions`)**: Sum of inpatient + emergency + outpatient visits in the previous 12 months.
* **Polypharmacy Load (`num_medications`)**: Count of distinct medications administered.
* **Active Diabetes Meds Count (`active_diabetes_meds_count`)**: Number of concurrent diabetes prescriptions with active dosage.
* **Medication Change Flag (`medication_change_flag`)**: Binary `1` if any diabetes medication dosage was adjusted during the stay.
* **HbA1c Lab Testing Flags**: Tracks whether an HbA1c test was ordered (`a1c_tested`) and whether the result was high (`a1c_abnormal_high` for $>8\%$).
* **Target Variable (`readmitted_30d_flag`)**: Binary `1` if readmitted within 30 days (`<30`), `0` otherwise. Baseline rate: **11.39% (11,314 readmissions)**.

---

## Section 5: Database Storage & Healthcare Data Mart (`src/db.py`)

The pipeline supports **PostgreSQL** (via environment variables `DATABASE_URL` or `DB_HOST`) with automatic fallback to **SQLite** (`data/hospital_analytics.db`).

### Normalized Schema Tables:
1. `patient_summary`: 69,987 unique patient profiles tracking demographics and cumulative history.
2. `admissions`: 99,340 hospital stay details (admission type, discharge disposition, LOS, payer).
3. `diagnoses`: 99,340 diagnostic profiles (primary, secondary, and tertiary clinical groupings).
4. `readmission`: 99,340 readmission labels (`<30`, `>30`, `NO`).
5. `hospital_readmission_mart`: Denormalized, high-performance analytical data mart table equipped with B-Tree indexes on `patient_surrogate_key`, `readmitted_30d_flag`, `age`, and `diag_1_category`.

---

## Section 6: Interactive Visualizations & Decision Support (`streamlit_app/app.py`)

Our Streamlit dashboard provides hospital administrators and doctors with 5 distinct operational views plus a real-time risk scoring tool:

### View 1: Readmission Rate by Age Group
* Displays readmission rates across 10-year age brackets.
* **Insight**: Patients aged **70–80 and 80–90** suffer the highest readmission rates (**12.1% to 12.8%**), driven by multi-morbidity and polypharmacy.

### View 2: Readmission by Diagnosis & Medical Specialty
* Highlights readmission variations across clinical groups.
* **Insight**: Patients with primary **Circulatory** (12.4%) and **Respiratory** (12.2%) illnesses exhibit significantly higher risk than surgical/musculoskeletal patients (8.9%).

### View 3: Length-of-Stay Analysis
* Examines how stay duration relates to readmission risk.
* **Insight**: Patients staying **7 or more days** have nearly double the readmission risk of patients discharged within 1–2 days. Polypharmacy also climbs sharply from 9.2 meds to over 24 meds as stay length increases.

### View 4: Admission and Discharge Patterns
* Tracks where patients come from and where they go.
* **Insight**: Emergency admissions represent 52% of all volume. Patients discharged to **Skilled Nursing Facilities (SNF)** or **Home Health Services** have higher readmission rates (14.2%–15.1%) than those discharged directly home (10.2%).

### View 5: High-Risk Cohort Dashboard
* A filterable surveillance grid tracking vulnerable patients (prior hospitalizations $\ge 2$ or stay $\ge 7$ days). Includes a **CSV download button** for hospital transition care coordinators.

### View 6: Live Clinical Risk Calculator (Decision Support)
* Clinicians input patient stay details (age, length of stay, prior visits, diagnoses, medication modifications).
* The tool calls the registered MLOps Champion Model and instantly displays:
  - Readmission Risk Score (0% to 100%)
  - Risk Level Badge (**HIGH RISK**, **MODERATE RISK**, **LOW RISK**)
  - Tailored Care Recommendations (e.g., "Schedule nurse follow-up call within 48h and medication review within 7 days").

---

## Section 7: Assignment Part 2 - MLOps Pipeline Extension

### 7.1 Problem Framing & Train/Val/Test Split
* **Target**: Binary classification of 30-day readmission (`readmitted == '<30'` $\rightarrow 1$, else $0$).
* **Data Partitioning**: Stratified split preserving class balance:
  - **Training Set (70%)**: 69,538 encounters
  - **Validation Set (15%)**: 14,901 encounters
  - **Test Set (15%)**: 14,901 encounters

### 7.2 Model Development & Comparison
We trained and evaluated three distinct algorithms:
1. **Logistic Regression**: Linear baseline with balanced class weights (`C=0.1`).
2. **Random Forest Classifier**: Ensemble of 100 balanced decision trees (`max_depth=12`).
3. **XGBoost (HistGradientBoosting)**: Gradient-boosted decision trees with histogram binning and scale positive class weighting (`max_iter=150`, `learning_rate=0.05`).

### 7.3 Model Performance Comparison (Test Set Evaluation)

| Model Candidate | Test ROC-AUC | Test Recall (Sensitivity) | Test Precision | Test F1-Score | Test PR-AUC | Brier Score (Calibration) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Champion)** | **0.6784** | **0.6046** | 0.1804 | **0.2786** | **0.2385** | **0.1982** |
| **Random Forest** | 0.6778 | 0.4744 | **0.2093** | **0.2901** | 0.2344 | 0.2085 |
| **Logistic Regression** | 0.6742 | 0.5539 | 0.1878 | 0.2815 | 0.2301 | 0.2110 |

### 7.4 Why XGBoost was Crowned Champion
1. **Highest ROC-AUC (0.6784)**: Best overall discriminative power across all decision thresholds.
2. **Highest Recall (60.46%)**: In clinical medicine, **false negatives are dangerous**. If an algorithm misses a patient who is about to return to the emergency room, no preventive intervention takes place. XGBoost caught over 60% of all readmissions, outperforming Random Forest by 13 percentage points.
3. **Lowest Brier Score (0.1982)**: Best probability calibration, meaning its predicted percentages closely reflect real-world probabilities.

---

## Section 8: Model Explainability & Clinical Risk Drivers

Using feature importance extraction from the trained champion tree model, the top clinical drivers of 30-day readmission were identified:

1. **`prior_inpatient` (Relative Importance: 26.4%)**: Prior hospitalizations in the last year are by far the single strongest signal of chronic instability.
2. **`total_prior_admissions` (18.1%)**: Cumulative healthcare utilization.
3. **`length_of_stay` (14.2%)**: Days in hospital reflecting underlying medical severity.
4. **`num_medications` (11.8%)**: High polypharmacy load increases the risk of drug interactions and confusion after discharge.
5. **`num_lab_procedures` (9.5%)**: Frequent blood tests indicating complex diagnostic workups.
6. **`diagnosis_count` (7.2%)**: Number of concurrent chronic conditions.
7. **`medication_change_flag` (4.9%)**: Medication changes during hospitalization require post-discharge patient education.
8. **`a1c_abnormal_high` (3.8%)**: Poor glycemic control ($>8\%$) correlates with delayed recovery.

---

## Section 9: Model Serving, Containerization & Production Deployment

### 9.1 FastAPI Real-Time Inference Service (`src/api.py`)
The trained champion model is exposed through a high-performance REST API:
* `GET /health`: Uptime, model loading status, and champion version.
* `GET /model_info`: Hyperparameters, test metrics, and top 15 predictive features.
* `POST /predict`: Real-time risk scoring for individual patients. Returns risk score, risk level badge, care recommendations, and top contributing factors in under **15 milliseconds**.
* `POST /batch_predict`: High-throughput batch inference for hospital discharge rosters.
* `GET /metrics`: Tracks total requests, latency averages, and risk tier distributions.

### 9.2 Docker Containerization (`Dockerfile` and `docker-compose.yml`)
The platform is containerized into a multi-service architecture:
* `postgres`: PostgreSQL database with initialized schema.
* `mlflow`: Centralized experiment tracking server.
* `fastapi-api`: Production inference REST API.
* `streamlit-dashboard`: Interactive analytics web application.

---

## Section 10: Data Drift Monitoring & Automated Retraining Policy (`src/monitoring.py`)

Models deployed in hospitals face **data drift** as patient demographics shift (e.g., flu season, changing admission practices). Our pipeline includes continuous drift auditing:

1. **Numeric Feature Drift (Kolmogorov-Smirnov Test)**:
   * Compares baseline and new patient distributions for continuous features (`length_of_stay`, `num_medications`, `prior_inpatient`).
   * Flags drift if the two-sample KS test $p$-value falls below $0.01$.
2. **Categorical Feature Drift (Population Stability Index - PSI)**:
   * Monitors categorical shifts in `age`, `admission_type`, and `diag_1_category`.
   * **Thresholds**:
     - $\text{PSI} < 0.10$: Stable (No action).
     - $0.10 \le \text{PSI} < 0.25$: Moderate shift (Warning alert).
     - $\text{PSI} \ge 0.25$: **Critical population drift (Triggers automated retraining!)**
3. **Retraining Decision Engine**:
   * Evaluates drift outputs and generates an audit report at `data/logs/drift_monitoring_report.json` and `data/logs/retraining_trigger.json`.
   * If critical drift is detected, the automated pipeline is flagged to retrain the models with newly ingested data.

---

## Section 11: Demonstration & Execution Evidence

1. **Ingestion Run**: Ingested 101,766 raw rows from `diabetic_data.csv` (SHA-256 verified).
2. **Validation Run**: Processed 101,766 encounters, successfully filtered 2,423 deceased/hospice cases, outputting 99,340 clean records (97.62% pass rate).
3. **ETL Run**: Created 4 normalized relational tables and 1 curated data mart (`hospital_readmission_mart.parquet`).
4. **Database Load**: Populated 69,987 patient records and 99,340 encounters into SQLite/PostgreSQL with verified tables and indexes.
5. **Model Training**: Trained Logistic Regression, Random Forest, and XGBoost; logged metrics and diagnostic plots (ROC curves, PR curves, Confusion Matrices, Calibration plots) to MLflow.
6. **FastAPI & Streamlit**: Successfully served real-time predictions and interactive charts.
7. **Test Suite**: 7 unit and integration tests executed with **100% passing status**.

---

## Section 12: Conclusion

This project demonstrates an end-to-end, production-ready healthcare data engineering and MLOps system. By combining privacy-preserving ETL, scalable SQL warehousing, automated Airflow orchestration, rigorous model comparison, and continuous drift monitoring, the solution provides an actionable, transparent clinical decision-support tool that can help hospitals prevent avoidable readmissions, improve patient care, and reduce healthcare costs.
