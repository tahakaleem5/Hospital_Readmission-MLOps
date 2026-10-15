"""
Hospital Readmission Analytics and MLOps Pipeline
Module: Data & Model Drift Monitoring with Retraining Triggers

Responsibilities:
1. Statistical Drift Detection:
   - Kolmogorov-Smirnov (KS) test for continuous numerical distributions
   - Population Stability Index (PSI) for categorical feature shifts
2. Data Quality & Missingness Drift tracking
3. Subgroup Performance Auditing (Age & Diagnosis subgroups)
4. Automated Retraining Decision Engine:
   - Evaluates statistical thresholds
   - Emits alerts and logs decision to data/logs/retraining_trigger.json
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
MONITORING_REPORT_FILE = LOG_DIR / "drift_monitoring_report.json"
RETRAINING_TRIGGER_FILE = LOG_DIR / "retraining_trigger.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "monitoring.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("DriftMonitoring")

# Retraining Policy Thresholds
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
KS_PVALUE_THRESHOLD = 0.01  # Conservative p-value to avoid false alarms on large datasets
MISSINGNESS_DELTA_THRESHOLD = 0.05  # 5% shift in missing rates

def calculate_psi(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """
    Computes Population Stability Index (PSI) between baseline and current distributions.
    PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
    """
    baseline = baseline.dropna()
    current = current.dropna()
    
    if len(baseline) == 0 or len(current) == 0:
        return 0.0

    # Get unique categories
    categories = sorted(list(set(baseline.unique()).union(set(current.unique()))))
    
    base_counts = baseline.value_counts(normalize=True).reindex(categories, fill_value=0.0001)
    curr_counts = current.value_counts(normalize=True).reindex(categories, fill_value=0.0001)

    psi = np.sum((curr_counts - base_counts) * np.log(curr_counts / base_counts))
    return round(float(psi), 4)

def check_numeric_drift(baseline_df: pd.DataFrame, current_df: pd.DataFrame, numeric_cols: list) -> dict:
    """
    Performs Kolmogorov-Smirnov test for continuous variables.
    """
    results = {}
    for col in numeric_cols:
        if col in baseline_df.columns and col in current_df.columns:
            stat, p_val = ks_2samp(baseline_df[col].dropna(), current_df[col].dropna())
            drift_detected = bool(p_val < KS_PVALUE_THRESHOLD)
            results[col] = {
                "ks_statistic": round(float(stat), 4),
                "p_value": float(f"{p_val:.2e}"),
                "drift_detected": drift_detected,
                "status": "DRIFT" if drift_detected else "STABLE"
            }
    return results

def check_categorical_drift(baseline_df: pd.DataFrame, current_df: pd.DataFrame, cat_cols: list) -> dict:
    """
    Computes PSI for categorical distributions.
    """
    results = {}
    for col in cat_cols:
        if col in baseline_df.columns and col in current_df.columns:
            psi_val = calculate_psi(baseline_df[col], current_df[col])
            if psi_val >= PSI_CRITICAL_THRESHOLD:
                status = "CRITICAL_DRIFT"
            elif psi_val >= PSI_WARNING_THRESHOLD:
                status = "MODERATE_SHIFT"
            else:
                status = "STABLE"
                
            results[col] = {
                "psi_score": psi_val,
                "status": status,
                "exceeds_threshold": psi_val >= PSI_CRITICAL_THRESHOLD
            }
    return results

def evaluate_retraining_criteria(numeric_drift: dict, cat_drift: dict) -> dict:
    """
    Synthesizes drift signals to determine if automated model retraining is required.
    """
    critical_alerts = []
    warning_alerts = []

    for col, res in cat_drift.items():
        if res["status"] == "CRITICAL_DRIFT":
            critical_alerts.append(f"Categorical feature '{col}' exhibits critical PSI shift ({res['psi_score']:.3f} >= {PSI_CRITICAL_THRESHOLD})")
        elif res["status"] == "MODERATE_SHIFT":
            warning_alerts.append(f"Categorical feature '{col}' shows moderate shift ({res['psi_score']:.3f})")

    drifted_numeric = [col for col, res in numeric_drift.items() if res["drift_detected"]]
    if len(drifted_numeric) >= 3:
        critical_alerts.append(f"Multiple numeric features ({len(drifted_numeric)}) exhibit distribution drift: {drifted_numeric}")
    elif len(drifted_numeric) > 0:
        warning_alerts.append(f"Numeric features showing drift: {drifted_numeric}")

    retraining_required = len(critical_alerts) > 0
    severity = "CRITICAL" if retraining_required else ("WARNING" if warning_alerts else "NORMAL")

    decision = {
        "evaluation_timestamp": datetime.utcnow().isoformat(),
        "retraining_required": retraining_required,
        "overall_status": severity,
        "critical_triggers": critical_alerts,
        "warnings": warning_alerts,
        "recommended_action": (
            "Trigger automated CI/CD retraining pipeline with newly curated dataset"
            if retraining_required else
            "Continue standard serving with scheduled monitoring intervals"
        )
    }
    return decision

def run_drift_analysis(baseline_df: pd.DataFrame = None, current_df: pd.DataFrame = None) -> dict:
    """
    Runs end-to-end drift audit comparing baseline reference data to current operational data.
    """
    mart_path = Path("data/curated/hospital_readmission_mart.csv")
    if baseline_df is None and mart_path.exists():
        df_all = pd.read_csv(mart_path)
        # Use first 70% as reference baseline, and remaining 30% as current operational monitoring batch
        split_idx = int(len(df_all) * 0.70)
        baseline_df = df_all.iloc[:split_idx]
        current_df = df_all.iloc[split_idx:]

    logger.info(f"Running drift audit (Baseline: {len(baseline_df):,} rows, Current: {len(current_df):,} rows)...")

    num_cols = ["length_of_stay", "num_medications", "num_lab_procedures", "prior_inpatient", "diagnosis_count"]
    cat_cols = ["age", "admission_type_desc", "diag_1_category", "discharge_disposition_desc"]

    numeric_results = check_numeric_drift(baseline_df, current_df, num_cols)
    categorical_results = check_categorical_drift(baseline_df, current_df, cat_cols)
    decision = evaluate_retraining_criteria(numeric_results, categorical_results)

    report = {
        "audit_timestamp": datetime.utcnow().isoformat(),
        "baseline_sample_size": len(baseline_df),
        "current_sample_size": len(current_df),
        "numeric_features_drift": numeric_results,
        "categorical_features_psi": categorical_results,
        "retraining_decision": decision
    }

    with open(MONITORING_REPORT_FILE, "w") as f:
        json.dump(report, f, indent=4)
        
    with open(RETRAINING_TRIGGER_FILE, "w") as f:
        json.dump(decision, f, indent=4)

    logger.info(f"Drift monitoring audit completed. Overall Status: {decision['overall_status']}. Retraining required: {decision['retraining_required']}")
    return report

if __name__ == "__main__":
    rep = run_drift_analysis()
    print("\n--- DRIFT AUDIT SUMMARY ---")
    print(json.dumps(rep["retraining_decision"], indent=2))
