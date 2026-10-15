# 🏗️ End-to-End Healthcare Data & MLOps Architecture

This document presents the complete architectural diagram and data flow of the Hospital Readmission Analytics and Prediction platform.

---

## 1. Complete Architecture Diagram (Mermaid)

```mermaid
flowchart TD
    subgraph S1["1. Source Layer"]
        A1["UCI Diabetes 130-US Hospitals (101,766 Encounters)"]
        A2["IDS_mapping.csv (Admission / Discharge Lookups)"]
    end

    subgraph S2["2. Landing & Ingestion Layer"]
        B1["Ingestion Script (Python / Pandas / urllib)"]
        B2["Immutable Raw Copy (data/raw/dataset_diabetes.zip)"]
        B3["Audit Logger (data/logs/ingestion_metadata.json)"]
    end

    subgraph S3["3. Validation & Staging Layer"]
        C1["Staging Table (data/staging/raw_encounters.csv)"]
        C2{"Data Quality Rules"}
        C3["Rejected Log (2,426 Deceased/Invalid Encounters)"]
        C4["99,340 Validated Encounters (97.62% Pass Rate)"]
    end

    subgraph S4["4. Transformation Layer (ETL)"]
        D1["SHA-256 Patient Surrogate Key Generator"]
        D2["ICD-9 Diagnosis Classifier (9 Clinical Categories)"]
        D3["Healthcare Feature Engineering (LOS, Prior Visits, Polypharmacy)"]
        D4["Missing Value Standardization ('?' -> Standard Encoded)"]
    end

    subgraph S5["5. Storage Layer (PostgreSQL Healthcare Mart)"]
        E1[("patient_summary (69,987 Unique Patients)")]
        E2[("admissions (99,340 Stays)")]
        E3[("diagnoses (99,340 ICD-9 Sets)")]
        E4[("readmission (Target Flags)")]
        E5[("hospital_readmission_mart (Curated Dimensional Table)")]
    end

    subgraph S6["6. Analytics & Visualization Layer"]
        F1["Streamlit Interactive Clinical Dashboard"]
        F2["View 1: Readmission by Age Bracket"]
        F3["View 2: Diagnosis & Department Breakdown"]
        F4["View 3: Length-of-Stay vs. Risk Dynamics"]
        F5["View 4: Admission & Discharge Patterns"]
        F6["View 5: High-Risk Cohort Surveillance"]
    end

    subgraph S7["7. MLOps Pipeline Layer"]
        G1["Train/Val/Test Stratified Split (70% / 15% / 15%)"]
        G2["Model Training: Logistic Regression vs Random Forest vs XGBoost"]
        G3["MLflow Experiment Tracking (ROC-AUC, Recall, F1, PR-AUC, Calibration)"]
        G4["Champion Model Registry (XGBoost - ROC-AUC: 0.6784)"]
    end

    subgraph S8["8. Serving & Production Layer"]
        H1["FastAPI Decision-Support REST API (/predict, /health, /metrics)"]
        H2["Docker Containerization (Dockerfile & docker-compose.yml)"]
        H3["Live Risk Calculator inside Streamlit Dashboard"]
    end

    subgraph S9["9. Monitoring & Retraining Layer"]
        I1["Kolmogorov-Smirnov Test (Numeric Feature Distribution Shift)"]
        I2["Population Stability Index - PSI (Categorical Drift)"]
        I3["Automated Retraining Decision Engine (data/logs/retraining_trigger.json)"]
    end

    %% Flow Connections
    A1 --> B1
    A2 --> B1
    B1 --> B2
    B1 --> B3
    B1 --> C1
    C1 --> C2
    C2 -- "Invalid / Deceased" --> C3
    C2 -- "Valid" --> C4
    C4 --> D1
    C4 --> D2
    C4 --> D3
    C4 --> D4
    D1 & D2 & D3 & D4 --> E1 & E2 & E3 & E4 & E5
    E5 --> F1
    F1 --> F2 & F3 & F4 & F5 & F6
    E5 --> G1
    G1 --> G2
    G2 --> G3
    G3 --> G4
    G4 --> H1
    H1 --> H2
    H1 --> H3
    E5 --> I1 & I2
    I1 & I2 --> I3
    I3 -. "Triggers Automated Retraining" .-> G1
```

---

## 2. Explanation of Each Architectural Layer in Plain English

1. **Source Layer**:
   - The publicly available, de-identified UCI dataset containing over 100,000 real-world clinical encounters from 130 US hospitals. Includes lookup descriptions for admission types and discharge codes.
2. **Landing & Ingestion Layer**:
   - Downloads the raw zip archive and stores it unchanged in `data/raw/`. It records when the file was fetched, where it came from, its SHA-256 fingerprint, and how many records it has.
3. **Validation & Staging Layer**:
   - Checks every record against 5 medical rules. The most important rule removes patients who passed away or entered hospice, because they cannot physically return to the hospital within 30 days. Any rejected record is saved to a rejected log for clinical review.
4. **Transformation Layer (ETL)**:
   - Cleans missing values (`?`), masks patient numbers with encrypted surrogate keys (`PAT_...`), maps thousands of individual medical codes into 9 easy-to-understand disease groups, and calculates new variables like hospital stay length and total medications.
5. **Storage Layer (PostgreSQL Data Mart)**:
   - Stores the structured data into organized relational tables (`patient_summary`, `admissions`, `diagnoses`, `readmission`) and an analytical data mart (`hospital_readmission_mart`). Supports PostgreSQL with SQLite fallback.
6. **Analytics Layer (Streamlit Dashboard)**:
   - A multi-view web application that shows doctors and hospital managers the key trends in readmissions by age, diagnosis, length of stay, and discharge destination.
7. **MLOps Pipeline Layer (MLflow)**:
   - Compares 3 machine learning algorithms (Logistic Regression, Random Forest, XGBoost) to find the best model. It tracks performance metrics (especially Recall and ROC-AUC) and saves the winner as the "Champion Model".
8. **Serving & Deployment Layer (FastAPI & Docker)**:
   - A fast REST API that takes a new patient's details and immediately responds with their readmission risk score (0% to 100%), risk level (Low, Moderate, High), and tailored care suggestions. Packaged inside Docker containers for easy deployment anywhere.
9. **Monitoring & Retraining Layer**:
   - Continuously tests new hospital data against baseline data using statistical checks (KS-test and PSI). If patient demographics or diagnoses change significantly, it automatically sounds an alert to retrain the model.
