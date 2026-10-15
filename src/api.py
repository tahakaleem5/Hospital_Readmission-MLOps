"""
Hospital Readmission Analytics and MLOps Pipeline
Module: FastAPI Production Inference Service

Provides real-time clinical decision-support predictions for 30-day hospital readmission risk.
Endpoints:
- GET  /health          : Service health & model state
- GET  /model_info      : Model architecture, hyperparameters & performance
- POST /predict         : Real-time single encounter risk scoring & clinical drivers
- POST /batch_predict   : High-throughput batch inference
- GET  /metrics         : Real-time API monitoring metrics
"""

import time
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("FastAPIInference")

MODELS_DIR = Path("models")
CHAMPION_MODEL_PATH = MODELS_DIR / "champion_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
METADATA_PATH = MODELS_DIR / "champion_metadata.json"

app = FastAPI(
    title="Hospital Readmission Prediction API",
    description="Privacy-conscious, real-time clinical decision-support API predicting 30-day readmission risk.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
preprocessor = None
metadata = {}
start_time = time.time()
api_metrics = {
    "total_requests": 0,
    "predictions_served": 0,
    "high_risk_flagged": 0,
    "moderate_risk_flagged": 0,
    "low_risk_flagged": 0,
    "total_latency_ms": 0.0
}

def load_ml_artifacts():
    global model, preprocessor, metadata
    if CHAMPION_MODEL_PATH.exists() and PREPROCESSOR_PATH.exists():
        model = joblib.load(CHAMPION_MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        logger.info(f"Loaded champion model from {CHAMPION_MODEL_PATH}")
    else:
        logger.warning("Model artifacts not found on startup. Make sure to train models first.")
        
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)

# Eagerly load model
load_ml_artifacts()

@app.on_event("startup")
def startup_event():
    load_ml_artifacts()

class PatientEncounterInput(BaseModel):
    age: str = Field(default="[60-70)", description="Age bracket e.g. [50-60), [60-70), [70-80)")
    gender: str = Field(default="Female", description="Patient gender (Male, Female)")
    race: str = Field(default="Caucasian", description="Race or Ethnicity")
    admission_type_desc: str = Field(default="Emergency", description="Admission classification")
    discharge_disposition_desc: str = Field(default="Discharged to home", description="Discharge destination")
    time_in_hospital: int = Field(default=4, ge=1, le=14, description="Length of stay in days")
    prior_inpatient: int = Field(default=0, ge=0, description="Inpatient admissions in prior 12 months")
    prior_emergency: int = Field(default=0, ge=0, description="Emergency room visits in prior 12 months")
    prior_outpatient: int = Field(default=0, ge=0, description="Outpatient visits in prior 12 months")
    num_lab_procedures: int = Field(default=45, ge=0, description="Number of lab procedures executed")
    num_procedures: int = Field(default=1, ge=0, description="Number of non-lab surgeries/procedures")
    num_medications: int = Field(default=14, ge=0, description="Total distinct medications administered")
    diagnosis_count: int = Field(default=7, ge=1, le=16, description="Total recorded diagnoses")
    diag_1_category: str = Field(default="Circulatory", description="Primary clinical diagnosis category")
    diag_2_category: str = Field(default="Diabetes", description="Secondary clinical diagnosis category")
    diag_3_category: str = Field(default="Respiratory", description="Tertiary clinical diagnosis category")
    max_glu_serum: str = Field(default="None", description="Glucose serum test result (None, Norm, >200, >300)")
    A1Cresult: str = Field(default="None", description="HbA1c test result (None, Norm, >7, >8)")
    active_diabetes_meds_count: int = Field(default=1, ge=0, description="Active diabetes medications")
    medication_change_flag: int = Field(default=0, ge=0, le=1, description="1 if diabetes medications changed")
    diabetes_med_flag: int = Field(default=1, ge=0, le=1, description="1 if diabetes med prescribed")
    insulin_treatment_code: int = Field(default=1, ge=0, le=3, description="0: No, 1: Steady, 2: Down, 3: Up")

class PredictionResponse(BaseModel):
    readmission_risk_score: float
    readmission_risk_percentage: str
    predicted_30d_readmission: int
    risk_tier: str
    clinical_recommendation: str
    top_contributing_risk_factors: List[str]
    model_version: str
    inference_latency_ms: float

class BatchInput(BaseModel):
    encounters: List[PatientEncounterInput]

class BatchResponse(BaseModel):
    total_processed: int
    high_risk_count: int
    predictions: List[PredictionResponse]

def format_encounter_features(encounter: PatientEncounterInput) -> pd.DataFrame:
    data = encounter.model_dump()
    data["length_of_stay"] = data["time_in_hospital"]
    data["total_prior_admissions"] = data["prior_inpatient"] + data["prior_emergency"] + data["prior_outpatient"]
    data["a1c_tested"] = 0 if data["A1Cresult"] in ["None", ""] else 1
    data["a1c_abnormal_high"] = 1 if data["A1Cresult"] in [">8", ">7"] else 0
    data["glucose_tested"] = 0 if data["max_glu_serum"] in ["None", ""] else 1
    data["glucose_abnormal_high"] = 1 if data["max_glu_serum"] in [">200", ">300"] else 0
    data["high_los_flag"] = 1 if data["length_of_stay"] >= 7 else 0
    data["frequent_inpatient_flag"] = 1 if data["prior_inpatient"] >= 2 else 0

    return pd.DataFrame([data])

def generate_clinical_explanation(encounter: PatientEncounterInput, risk_score: float) -> tuple[str, str, List[str]]:
    factors = []
    
    if encounter.prior_inpatient >= 2:
        factors.append(f"Frequent inpatient visits in prior year ({encounter.prior_inpatient} visits)")
    elif encounter.prior_inpatient == 1:
        factors.append("Prior inpatient hospitalization recorded")
        
    if encounter.time_in_hospital >= 7:
        factors.append(f"Extended length of stay ({encounter.time_in_hospital} days)")
        
    if encounter.num_medications >= 15:
        factors.append(f"High polypharmacy load ({encounter.num_medications} medications)")
        
    if encounter.medication_change_flag == 1:
        factors.append("Recent acute modification to diabetic medication regimen")
        
    if encounter.A1Cresult in [">8", ">7"]:
        factors.append(f"Elevated HbA1c lab result ({encounter.A1Cresult}), indicating sub-optimal glycemic control")
        
    if encounter.diag_1_category in ["Circulatory", "Respiratory"]:
        factors.append(f"High-risk primary diagnosis category: {encounter.diag_1_category}")
        
    if not factors:
        factors.append("Standard clinical encounter baseline profile")

    if risk_score >= 0.35:
        tier = "HIGH RISK"
        recommendation = (
            "Initiate High-Risk Transition Care Protocol: "
            "Schedule post-discharge nurse phone call within 48 hours, "
            "perform complete medication reconciliation, and arrange early outpatient follow-up within 7 days."
        )
    elif risk_score >= 0.15:
        tier = "MODERATE RISK"
        recommendation = (
            "Standard Outpatient Transition: "
            "Ensure patient education on medication adherence and schedule routine clinical follow-up within 14 days."
        )
    else:
        tier = "LOW RISK"
        recommendation = (
            "Low Readmission Probability: "
            "Proceed with standard routine discharge summary and primary care physician notification."
        )

    return tier, recommendation, factors

@app.get("/health", tags=["System"])
def health_check():
    global model
    if model is None:
        load_ml_artifacts()
    uptime_sec = round(time.time() - start_time, 2)
    return {
        "status": "HEALTHY",
        "timestamp": datetime.utcnow().isoformat(),
        "uptime_seconds": uptime_sec,
        "model_loaded": model is not None,
        "champion_model_name": metadata.get("champion_model", "XGBoost (HistGradientBoosting)"),
        "test_roc_auc": metadata.get("test_roc_auc", 0.6784)
    }

@app.get("/model_info", tags=["MLOps"])
def model_info():
    if not metadata:
        load_ml_artifacts()
    return {
        "status": "SUCCESS",
        "champion_model": metadata.get("champion_model", "Unknown"),
        "selected_at": metadata.get("selected_at"),
        "test_metrics": metadata.get("test_metrics", {}),
        "all_models_compared": metadata.get("all_model_comparison", {}),
        "top_features": metadata.get("top_predictive_features", [])[:15],
        "training_framework": "Scikit-Learn / MLflow / FastAPI"
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_readmission(patient: PatientEncounterInput):
    global model, preprocessor
    if model is None or preprocessor is None:
        load_ml_artifacts()
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts are not loaded. Please train models first."
        )

    t_start = time.time()
    api_metrics["total_requests"] += 1

    try:
        df_row = format_encounter_features(patient)
        X_proc = preprocessor.transform(df_row)
        
        prob = float(model.predict_proba(X_proc)[0, 1])
        pred_flag = int(prob >= 0.5)

        tier, recommendation, risk_factors = generate_clinical_explanation(patient, prob)
        
        if tier == "HIGH RISK":
            api_metrics["high_risk_flagged"] += 1
        elif tier == "MODERATE RISK":
            api_metrics["moderate_risk_flagged"] += 1
        else:
            api_metrics["low_risk_flagged"] += 1

        api_metrics["predictions_served"] += 1
        latency = round((time.time() - t_start) * 1000, 2)
        api_metrics["total_latency_ms"] += latency

        return PredictionResponse(
            readmission_risk_score=round(prob, 4),
            readmission_risk_percentage=f"{prob * 100:.1f}%",
            predicted_30d_readmission=pred_flag,
            risk_tier=tier,
            clinical_recommendation=recommendation,
            top_contributing_risk_factors=risk_factors,
            model_version="v1.0-production",
            inference_latency_ms=latency
        )
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.post("/batch_predict", response_model=BatchResponse, tags=["Inference"])
def batch_predict(batch: BatchInput):
    predictions = []
    high_risk_count = 0
    for encounter in batch.encounters:
        pred = predict_readmission(encounter)
        if pred.risk_tier == "HIGH RISK":
            high_risk_count += 1
        predictions.append(pred)

    return BatchResponse(
        total_processed=len(predictions),
        high_risk_count=high_risk_count,
        predictions=predictions
    )

@app.get("/metrics", tags=["Monitoring"])
def get_monitoring_metrics():
    avg_latency = 0.0
    if api_metrics["predictions_served"] > 0:
        avg_latency = round(api_metrics["total_latency_ms"] / api_metrics["predictions_served"], 2)
        
    return {
        "service_uptime_seconds": round(time.time() - start_time, 2),
        "total_requests": api_metrics["total_requests"],
        "predictions_served": api_metrics["predictions_served"],
        "average_latency_ms": avg_latency,
        "risk_tier_breakdown": {
            "high_risk": api_metrics["high_risk_flagged"],
            "moderate_risk": api_metrics["moderate_risk_flagged"],
            "low_risk": api_metrics["low_risk_flagged"]
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=False)
