# 🏥 Hospital Readmission Analytics & MLOps Platform
### End-to-End Healthcare Data Pipeline, Storage Mart, and Real-Time Risk Prediction

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production%20Ready-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-red.svg)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2.svg)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED.svg)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-Passing%20100%25-brightgreen.svg)]()

This repository contains the complete, production-grade implementation for **PROJECT 5: Hospital Readmission Analytics and Prediction Using Public Data** (Data Engineering Part 1 & MLOps Pipeline Part 2).

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Key Technologies Used](#-key-technologies-used)
3. [Architecture & Pipeline Flow](#-architecture--pipeline-flow)
4. [Quickstart Setup Guide](#-quickstart-setup-guide)
5. [Running the Complete Pipeline](#-running-the-complete-pipeline)
6. [Launching the Streamlit Interactive Dashboard](#-launching-the-streamlit-interactive-dashboard)
7. [Running the FastAPI Clinical Prediction Service](#-running-the-fastapi-clinical-prediction-service)
8. [Automated Airflow Orchestration DAG](#-automated-airflow-orchestration-dag)
9. [Running with Docker & Docker Compose](#-running-with-docker--docker-compose)
10. [Running the Test Suite](#-running-the-test-suite)
11. [Project Directory Layout](#-project-directory-layout)
12. [Documentation Links](#-documentation-links)

---

## 🌟 Project Overview

Unplanned 30-day hospital readmissions cost healthcare systems over **$26 billion annually** in the United States and reflect vulnerable post-discharge recovery. This project builds a privacy-preserving healthcare data engineering and MLOps system using real clinical encounters from the **UCI Diabetes 130-US Hospitals dataset** (101,766 encounters across 130 hospitals).

### What the System Delivers:
* **Part 1 (Data Engineering)**:
  - Automated data ingestion with immutable raw landing and SHA-256 audit logging.
  - 5 clinical quality rules filtering out deceased/hospice patients (2,423 cases safely diverted).
  - Cryptographically secure SHA-256 patient surrogate keys (`PAT_...`) ensuring 100% HIPAA de-identification.
  - ICD-9 diagnosis classification into 9 standard medical categories.
  - Relational schema (`patient_summary`, `admissions`, `diagnoses`, `readmission`) and analytical data mart (`hospital_readmission_mart`).
  - Interactive **Streamlit dashboard** with 5 operational clinical views.
* **Part 2 (MLOps Pipeline)**:
  - Stratified 70/15/15 train/validation/test split for binary 30-day readmission prediction.
  - Comparison of 3 candidate models: **Logistic Regression**, **Random Forest**, and **XGBoost**.
  - Comprehensive metrics tracking: **Recall, Precision, F1, ROC-AUC, PR-AUC, and Brier Score** logged via **MLflow**.
  - Champion model registered: **XGBoost (ROC-AUC: 0.6784, Recall: 60.46%)**.
  - Real-time clinical decision-support **FastAPI REST API** (`/predict`, `/health`, `/metrics`, `/batch_predict`).
  - Continuous data drift monitoring using **Kolmogorov-Smirnov (KS)** tests and **Population Stability Index (PSI)** with automated retraining triggers.

---

## 🛠️ Key Technologies Used

| Category | Technology | Purpose in Project |
| :--- | :--- | :--- |
| **Language** | Python 3.9+ | Core data processing and machine learning |
| **Data Processing** | Pandas, NumPy | CSV ingestion, data cleaning, and feature engineering |
| **Storage & Warehouse** | PostgreSQL, SQLite, SQLAlchemy | Relational tables and curated analytical data mart |
| **Orchestration** | Apache Airflow | Scheduled DAG orchestrating ETL, validation, and training |
| **Machine Learning** | Scikit-Learn, XGBoost | Candidate model training (Logistic Regression, Random Forest, XGBoost) |
| **MLOps & Tracking** | MLflow | Metric tracking, parameter logging, and artifact registry |
| **Model Serving** | FastAPI, Uvicorn, Pydantic v2 | Real-time clinical decision-support REST API |
| **Dashboard** | Streamlit | Interactive healthcare BI dashboard and risk calculator |
| **Containerization** | Docker, Docker Compose | Multi-container microservices architecture |
| **Testing** | Unittest, HTTPX | Automated unit and integration test suite |

---

## 🏗️ Architecture & Pipeline Flow

```
[UCI 130-US Hospitals Raw Data] 
               │
               ▼
   [1. Ingestion & Audit Logger] ──► data/raw/ & data/logs/ingestion_metadata.json
               │
               ▼
   [2. Quality Rules & Validation] ──► 2,426 Deceased/Invalid Encounters Filtered
               │
               ▼
   [3. Healthcare ETL & Features] ──► SHA-256 Surrogate Keys + 9 ICD-9 Clinical Groups
               │
               ▼
   [4. PostgreSQL Data Mart] ──► patient_summary, admissions, diagnoses, mart
               │
               ├───► [5. Streamlit Dashboard] (Port 8501: 5 Views + Risk Tool)
               │
               └───► [6. MLOps Pipeline & MLflow] (Log Models, ROC-AUC, Recall)
                           │
                           ▼
                     [7. Champion Model] (XGBoost - ROC-AUC: 0.6784)
                           │
                           ├───► [8. FastAPI Serving] (Port 8000: /predict)
                           │
                           └───► [9. Drift Monitoring] (KS-test & PSI Retraining Trigger)
```

---

## 🚀 Quickstart Setup Guide

### 1. Clone & Enter the Directory
```bash
git clone <repo-url>
cd mlops
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ⚙️ Running the Complete Pipeline

Run the entire end-to-end pipeline (Ingestion $\rightarrow$ Validation $\rightarrow$ ETL $\rightarrow$ Database Load $\rightarrow$ Model Training $\rightarrow$ Drift Audit) in a single command:

```bash
python -m src.pipeline
```

### What This Command Does:
1. Ingests 101,766 raw records from the UCI Diabetes dataset.
2. Applies 5 medical validation rules, safely logging 2,426 excluded records.
3. Classifies ICD-9 codes and generates privacy-safe SHA-256 surrogate keys.
4. Populates all 5 database tables in `data/hospital_analytics.db` (or PostgreSQL if configured).
5. Trains Logistic Regression, Random Forest, and XGBoost with MLflow tracking.
6. Evaluates KS-test and PSI drift metrics and saves the retraining decision report.

---

## 📊 Launching the Streamlit Interactive Dashboard

Launch the clinical decision-support dashboard in your browser:

```bash
streamlit run streamlit_app/app.py
```
Open **http://localhost:8501** in your browser.

### Available Dashboard Views:
* **View 1: Age & Demographics**: 30-day readmission rate across age brackets.
* **View 2: Diagnosis & Department**: Comparative readmission rates across the 9 clinical disease groups.
* **View 3: Length of Stay (LOS)**: Stay duration vs readmission risk with polypharmacy overlay.
* **View 4: Admission & Discharge Patterns**: Flow analysis by admission classification and discharge destination.
* **View 5: High-Risk Cohort Surveillance**: Filterable patient grid with CSV export button.
* **View 6: Live Clinical Risk Tool**: Real-time readmission risk calculator for clinicians.
* **View 7: MLOps & Drift Hub**: Live model comparison metrics and drift monitoring status.

---

## ⚡ Running the FastAPI Clinical Prediction Service

Start the production-ready REST API:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
* **Interactive Swagger UI**: Visit **http://localhost:8000/docs**
* **Health Check**: `GET http://localhost:8000/health`
* **Model Information**: `GET http://localhost:8000/model_info`
* **Single Prediction**: `POST http://localhost:8000/predict`
* **Live System Metrics**: `GET http://localhost:8000/metrics`

### Sample Prediction Request (`POST /predict`):
```json
{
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
}
```

### Sample Prediction Response:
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

---

## 🌪️ Automated Airflow Orchestration DAG

The Apache Airflow DAG is located at `dags/hospital_readmission_dag.py`.

### Task Dependencies:
```
ingest_raw_healthcare_data 
        │
        ▼
validate_data_quality_and_schema 
        │
        ▼
transform_standardize_and_engineer_features 
        │
        ▼
load_postgresql_healthcare_mart 
        │
        ├──► train_evaluate_mlops_models
        └──► monitor_data_drift_and_retraining
```

---

## 🐳 Running with Docker & Docker Compose

To spin up the entire multi-container healthcare platform (PostgreSQL, MLflow, FastAPI, and Streamlit):

```bash
docker-compose up --build
```
* **Streamlit Dashboard**: `http://localhost:8501`
* **FastAPI Service**: `http://localhost:8000/docs`
* **MLflow Tracking**: `http://localhost:5000`
* **PostgreSQL Database**: `localhost:5432`

---

## 🧪 Running the Test Suite

Run all automated unit and integration tests:

```bash
python -m unittest discover tests
```
* Tests covered:
  - Cryptographic SHA-256 patient surrogate key anonymization
  - ICD-9 clinical classification accuracy across all 9 disease groups
  - Exclusions of deceased and hospice discharge dispositions
  - FastAPI endpoints (`/health`, `/model_info`, `/predict`, `/metrics`)

---

## 📁 Project Directory Layout

```
mlops/
├── data/
│   ├── raw/                 # Immutable extracted UCI dataset
│   ├── staging/             # Staged raw encounters
│   ├── cleaned/             # Normalized relational CSV tables
│   ├── curated/             # Curated analytical data mart (Parquet/CSV)
│   ├── logs/                # Audit metadata, rejected logs, drift reports
│   └── hospital_analytics.db# Populated SQLite database
├── dags/
│   └── hospital_readmission_dag.py # Apache Airflow orchestration DAG
├── sql/
│   ├── schema.sql           # PostgreSQL DDL schema & indexes
│   └── queries.sql          # Analytical SQL queries for hospital KPIs
├── src/
│   ├── __init__.py
│   ├── ingestion.py         # Automated data acquisition & audit trail
│   ├── validation.py        # 5 data quality rules & rejection logging
│   ├── etl.py               # Surrogate keys, ICD-9 grouping & features
│   ├── db.py                # Database connector (Postgres / SQLite)
│   ├── model_pipeline.py    # Training & evaluation (Logistic, RF, XGBoost)
│   ├── api.py               # Production FastAPI clinical inference service
│   ├── monitoring.py        # Drift monitoring (KS-test, PSI) & retraining
│   └── pipeline.py          # Master CLI pipeline orchestrator
├── streamlit_app/
│   └── app.py               # Interactive Streamlit dashboard
├── tests/
│   ├── test_etl.py          # ETL & feature engineering unit tests
│   └── test_api.py          # FastAPI endpoint integration tests
├── docs/
│   ├── architecture_diagram.md # Architecture diagram & Mermaid specs
│   ├── data_dictionary.md   # Complete plain-English data dictionary
│   ├── validation_rules.md  # Detailed validation rules & exclusion logic
│   └── project_report.md    # Comprehensive 8-10 page project report
├── models/
│   ├── champion_model.joblib # Saved champion XGBoost model
│   ├── preprocessor.joblib  # Fitted feature transformation pipeline
│   ├── champion_metadata.json# Performance benchmarks & top features
│   └── plots/               # ROC, PR, Confusion Matrices & Calibration plots
├── Dockerfile               # Production Docker image definition
├── docker-compose.yml       # Multi-service composition (Postgres, MLflow, API, UI)
├── requirements.txt         # Pinned python dependencies
├── .env.example             # Environment configuration template
└── README.md                # Project documentation
```

---

## 📚 Documentation Links
* [Complete Project Report (8-10 pages)](docs/project_report.md)
* [Data Dictionary (Plain English)](docs/data_dictionary.md)
* [Data Validation Rules](docs/validation_rules.md)
* [Architecture Diagram](docs/architecture_diagram.md)
* [Analytical SQL Queries](sql/queries.sql)
* [Database DDL Schema](sql/schema.sql)
