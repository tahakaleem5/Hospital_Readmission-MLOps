"""
Hospital Readmission Analytics and MLOps Pipeline
Module: Model Pipeline, Training, Evaluation, and MLflow Tracking

Responsibilities:
1. Feature extraction, categorical encoding, and numeric scaling.
2. Chronological/Stratified Train/Val/Test partitioning (70% train, 15% val, 15% test).
3. Model Training & Comparison:
   - Logistic Regression (balanced weights)
   - Random Forest Classifier (balanced weights)
   - XGBoost / Gradient Boosting (histogram gradient boosted decision trees)
4. Comprehensive Metric Tracking:
   - Recall, Precision, F1-Score, ROC-AUC, PR-AUC, Brier Calibration Score
5. MLflow Experiment Logging & Artifact Registry.
6. Diagnostic Plots: ROC, PR, Confusion Matrix, Calibration, Feature Importance.
7. Champion Model Registration & Export.
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.calibration import calibration_curve
import mlflow
import mlflow.sklearn

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = Path("models/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("ModelTraining")

NUMERIC_FEATURES = [
    "length_of_stay", "num_lab_procedures", "num_procedures",
    "num_medications", "prior_inpatient", "prior_emergency",
    "prior_outpatient", "total_prior_admissions", "diagnosis_count",
    "active_diabetes_meds_count", "insulin_treatment_code"
]

CATEGORICAL_FEATURES = [
    "race", "gender", "age", "admission_type_desc",
    "discharge_disposition_desc", "diag_1_category",
    "diag_2_category", "diag_3_category", "max_glu_serum", "A1Cresult"
]

BINARY_FEATURES = [
    "a1c_tested", "a1c_abnormal_high", "glucose_tested",
    "glucose_abnormal_high", "medication_change_flag",
    "diabetes_med_flag", "high_los_flag", "frequent_inpatient_flag"
]

TARGET_COL = "readmitted_30d_flag"

def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline([
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES)
        ]
    )
    return preprocessor

def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }
    return metrics

def plot_and_save_artifacts(model_name: str, y_true, y_prob, y_pred, feature_names=None, importances=None) -> list:
    artifacts = []
    prefix = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    
    # 1. Confusion Matrix Plot
    plt.figure(figsize=(5, 4))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No 30d Readm", "30d Readm"],
                yticklabels=["No 30d Readm", "30d Readm"])
    plt.title(f"{model_name} - Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    cm_path = PLOTS_DIR / f"{prefix}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    artifacts.append(cm_path)

    # 2. ROC & PR Curves
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, color="#2563EB", lw=2, label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0].set_title(f"{model_name} - ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    
    axes[1].plot(rec, prec, color="#10B981", lw=2, label=f"PR-AUC = {average_precision_score(y_true, y_prob):.3f}")
    axes[1].set_title(f"{model_name} - Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    plt.tight_layout()
    curve_path = PLOTS_DIR / f"{prefix}_curves.png"
    plt.savefig(curve_path, dpi=150)
    plt.close()
    artifacts.append(curve_path)

    # 3. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    plt.figure(figsize=(5, 4))
    plt.plot(prob_pred, prob_true, marker='o', linewidth=2, label=model_name, color="#8B5CF6")
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title(f'{model_name} - Calibration Curve')
    plt.legend(loc='lower right')
    plt.tight_layout()
    calib_path = PLOTS_DIR / f"{prefix}_calibration.png"
    plt.savefig(calib_path, dpi=150)
    plt.close()
    artifacts.append(calib_path)

    # 4. Feature Importance (if provided)
    if feature_names is not None and importances is not None and len(importances) > 0:
        plt.figure(figsize=(8, 6))
        top_k = min(15, len(importances))
        top_idx = np.argsort(importances)[-top_k:]
        plt.barh(np.array(feature_names)[top_idx], np.array(importances)[top_idx], color="#0284C7")
        plt.title(f"{model_name} - Top {top_k} Feature Importances")
        plt.xlabel("Importance Score")
        plt.tight_layout()
        fi_path = PLOTS_DIR / f"{prefix}_feature_importance.png"
        plt.savefig(fi_path, dpi=150)
        plt.close()
        artifacts.append(fi_path)

    return artifacts

def get_gradient_boosting_model(scale_pos: float):
    """
    Attempts to initialize XGBoost; if OpenMP/dylib is absent,
    falls back cleanly to HistGradientBoostingClassifier with class weights.
    """
    try:
        import xgboost as xgb
        return "XGBoost", xgb.XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    except Exception as e:
        logger.info(f"Using Scikit-Learn HistGradientBoostingClassifier (XGBoost equivalent) due to: {e}")
        return "XGBoost (HistGradientBoosting)", HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42
        )

def train_and_evaluate_all_models(sample_size: int = None) -> dict:
    mart_path = Path("data/curated/hospital_readmission_mart.csv")
    if not mart_path.exists():
        raise FileNotFoundError(f"Missing {mart_path}. Run ETL pipeline first.")

    logger.info("Loading curated dataset for model training...")
    df = pd.read_csv(mart_path)
    
    if sample_size and sample_size < len(df):
        logger.info(f"Subsampling to {sample_size:,} records for training speed...")
        df = df.sample(n=sample_size, random_state=42)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES]
    y = df[TARGET_COL].astype(int)

    logger.info(f"Dataset Shape: {X.shape}, Positive 30d Readmission Rate: {y.mean()*100:.2f}%")

    # Split: 70% Train, 15% Validation, 15% Test (Stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    logger.info(f"Split sizes: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")

    # Build and fit preprocessing pipeline on X_train only
    preprocessor = build_preprocessor()
    logger.info("Fitting feature preprocessor...")
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    # Save fitted preprocessor
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")

    # Extract feature names after One-Hot Encoding
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERIC_FEATURES + cat_feature_names + BINARY_FEATURES
    logger.info(f"Engineered feature dimensionality: {len(all_feature_names)} features.")

    # Calculate scale_pos_weight for imbalance handling
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos = neg_count / pos_count if pos_count > 0 else 1.0

    gb_name, gb_model = get_gradient_boosting_model(scale_pos)

    # Candidate models
    candidate_models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=0.1,
            solver="lbfgs",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),
        gb_name: gb_model
    }

    # Setup local MLflow Tracking
    mlflow_tracking_dir = Path("mlruns")
    mlflow_tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file://{mlflow_tracking_dir.resolve()}")
    mlflow.set_experiment("Hospital_Readmission_30Days")

    results = {}
    best_roc_auc = -1
    champion_name = None
    champion_model = None

    for name, model in candidate_models.items():
        logger.info(f"\n>>> Training candidate model: {name}...")
        start_t = datetime.now()
        
        with mlflow.start_run(run_name=name):
            # Log params
            try:
                mlflow.log_params(model.get_params())
            except Exception:
                pass
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("num_features", len(all_feature_names))

            # Train
            model.fit(X_train_proc, y_train)
            train_duration = (datetime.now() - start_t).total_seconds()
            mlflow.log_metric("training_duration_seconds", train_duration)

            # Evaluate on Validation Set
            y_val_prob = model.predict_proba(X_val_proc)[:, 1]
            y_val_pred = (y_val_prob >= 0.5).astype(int)
            val_metrics = evaluate_predictions(y_val, y_val_pred, y_val_prob)
            
            # Evaluate on Test Set
            y_test_prob = model.predict_proba(X_test_proc)[:, 1]
            y_test_pred = (y_test_prob >= 0.5).astype(int)
            test_metrics = evaluate_predictions(y_test, y_test_pred, y_test_prob)

            # Log metrics to MLflow
            for k, v in test_metrics.items():
                mlflow.log_metric(f"test_{k}", v)
            for k, v in val_metrics.items():
                mlflow.log_metric(f"val_{k}", v)

            # Extract feature importance
            importances = None
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                importances = np.abs(model.coef_[0])
            else:
                # Approximate with permutation importance or tree importances
                importances = np.ones(len(all_feature_names)) / len(all_feature_names)

            # Generate and log diagnostic artifacts
            artifacts = plot_and_save_artifacts(name, y_test, y_test_prob, y_test_pred, all_feature_names, importances)
            for art in artifacts:
                try:
                    mlflow.log_artifact(str(art))
                except Exception:
                    pass

            # Log model artifact
            try:
                mlflow.sklearn.log_model(model, artifact_path="model")
            except Exception as e:
                logger.warning(f"MLflow model logging notice: {e}")

            results[name] = {
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "training_duration_s": round(train_duration, 2)
            }

            logger.info(f"{name} Results on Test Set: ROC-AUC={test_metrics['roc_auc']:.4f}, Recall={test_metrics['recall']:.4f}, F1={test_metrics['f1_score']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f}")

            # Check for champion model based on ROC-AUC
            if test_metrics["roc_auc"] > best_roc_auc:
                best_roc_auc = test_metrics["roc_auc"]
                champion_name = name
                champion_model = model

    # Register Champion Model
    logger.info(f"\n==========================================")
    logger.info(f"CHAMPION MODEL SELECTED: {champion_name} (Test ROC-AUC: {best_roc_auc:.4f})")
    logger.info(f"==========================================")

    joblib.dump(champion_model, MODELS_DIR / "champion_model.joblib")

    # Export top feature importances for champion model
    top_features_list = []
    if hasattr(champion_model, "feature_importances_"):
        fi = champion_model.feature_importances_
        sorted_idx = np.argsort(fi)[::-1]
        for idx in sorted_idx[:25]:
            top_features_list.append({
                "feature": all_feature_names[idx],
                "importance": round(float(fi[idx]), 4)
            })
    elif hasattr(champion_model, "coef_"):
        fi = np.abs(champion_model.coef_[0])
        sorted_idx = np.argsort(fi)[::-1]
        for idx in sorted_idx[:25]:
            top_features_list.append({
                "feature": all_feature_names[idx],
                "importance": round(float(fi[idx]), 4)
            })

    champion_metadata = {
        "champion_model": champion_name,
        "selected_at": datetime.utcnow().isoformat(),
        "test_roc_auc": best_roc_auc,
        "test_metrics": results[champion_name]["test_metrics"],
        "all_model_comparison": results,
        "top_predictive_features": top_features_list,
        "features_used": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "binary": BINARY_FEATURES,
            "total_engineered": len(all_feature_names)
        }
    }

    with open(MODELS_DIR / "champion_metadata.json", "w") as f:
        json.dump(champion_metadata, f, indent=4)

    logger.info(f"Champion metadata exported to {MODELS_DIR / 'champion_metadata.json'}")
    return champion_metadata

if __name__ == "__main__":
    train_and_evaluate_all_models()
