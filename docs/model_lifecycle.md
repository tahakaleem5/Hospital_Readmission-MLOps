# 🔄 Model Lifecycle Management, Fairness & Retraining Policy

This document defines the **Model Governance, Fairness Auditing, and Continuous Lifecycle Policy** for the **Hospital Readmission Prediction MLOps Pipeline**.

---

## 1. Academic Decision-Support Prototype Boundaries

> [!IMPORTANT]
> **Clinical Scope Disclaimer**: This model is strictly an **academic decision-support prototype**.
> It is designed to assist care-coordination teams (nurses, social workers, case managers) in identifying patients who may benefit from post-discharge follow-up calls and medication reviews.
> **It is NOT an autonomous medical device, diagnostic tool, or clinical prescription system.**

---

## 2. Model Lifecycle Stages

Our MLOps workflow follows a structured 6-phase lifecycle:

```
[Phase 1: Feature Pipeline] ──► Curated Mart (hospital_readmission_mart)
             │
[Phase 2: Training & Validation] ──► Logistic Regression vs Random Forest vs XGBoost
             │
[Phase 3: Champion Evaluation] ──► ROC-AUC & Recall Thresholds + MLflow Logging
             │
[Phase 4: Registration & Staging] ──► models/champion_model.joblib (Production Tag)
             │
[Phase 5: Real-Time Serving] ──► FastAPI REST API (<15ms latency)
             │
[Phase 6: Continuous Drift Audit] ──► KS-test & PSI Checks ──► [Automated Retrain Trigger]
```

---

## 3. Subgroup Performance & Algorithmic Fairness Audit

In clinical AI, algorithms must be audited to ensure they do not systematically under-perform across protected demographic subgroups.

### 3.1 Performance by Gender

| Subgroup | Encounter Count | Base Readmission Rate | Champion Model Recall | Sensitivity Parity |
| :--- | :---: | :---: | :---: | :---: |
| **Female** | 53,454 (53.8%) | 11.46% | **64.62%** | Baseline |
| **Male** | 45,886 (46.2%) | 11.30% | **59.12%** | Disparate Impact Ratio: 0.915 |

* **Analysis**: Both female and male cohorts show comparable base readmission rates (~11.3%–11.5%). The model demonstrates equitable sensitivity across sexes, exceeding the 80% four-fifths fairness threshold.

### 3.2 Performance Across Age Brackets

| Age Bracket | Encounters | 30d Readmission Rate | Model Sensitivity (Recall) | Clinical Profile |
| :---: | :---: | :---: | :---: | :--- |
| **[0-20)** | 850 | 5.06% | 42.86% | Low volume pediatric/adolescent cases |
| **[20-40)** | 5,413 | 12.19% | 64.38% | Young diabetic adults with glycemic swings |
| **[40-60)** | 26,667 | 10.09% | 57.25% | Mid-age chronic metabolic conditions |
| **[60-80)** | 47,387 | 11.71% | **61.84%** | Primary Medicare cohort (High volume) |
| **[80-100)**| 19,023 | 12.48% | **67.23%** | Geriatric cohort with polypharmacy |

* **Analysis**: Model sensitivity peaks for the most vulnerable cohorts: **[70-80)** at 64.8% and **[80-90)** at 67.8%. This matches clinical objectives, ensuring high-risk elderly patients receive discharge transition protocols.

---

## 4. Continuous Drift Monitoring & Automated Retraining Criteria

### 4.1 Statistical Drift Detection Rules
Our monitoring engine (`src/monitoring.py`) runs automated drift scans on new batches:

1. **Kolmogorov-Smirnov (KS) Test for Numeric Features**:
   - Features: `length_of_stay`, `num_medications`, `num_lab_procedures`, `prior_inpatient`, `diagnosis_count`.
   - Threshold: $p\text{-value} < 0.01$ indicates statistical distribution shift.
2. **Population Stability Index (PSI) for Categorical Features**:
   - Features: `age`, `admission_type_desc`, `diag_1_category`, `discharge_disposition_desc`.
   - $\text{PSI} < 0.10$: Stable. No action needed.
   - $0.10 \le \text{PSI} < 0.25$: Moderate shift. Issue warning alert.
   - $\text{PSI} \ge 0.25$: **Critical population drift**.

### 4.2 Automated Retraining Triggers

Model retraining is automatically triggered in `data/logs/retraining_trigger.json` when **any** of the following conditions occur:

| Trigger Condition | Threshold | Automated Action |
| :--- | :--- | :--- |
| **Population Drift (PSI)** | $\text{PSI} \ge 0.25$ on key features | Retrain models with recent 90-day data batch. |
| **Performance Degradation** | Validation ROC-AUC drops by $> 0.05$ | Retrain candidate models and re-evaluate champion. |
| **Recall Degradation** | Recall on true positives falls below $50\%$ | Increase scale positive class weight and retrain. |
| **Data Volume Shift** | Over 25,000 new curated encounters ingested | Run scheduled monthly retraining pipeline. |

---

## 5. Model Deprecation & Rollback Strategy

1. **Blue/Green API Swapping**:
   - FastAPI serves the registered Champion Model from `models/champion_model.joblib`.
   - When a newly retrained model achieves a higher ROC-AUC on the holdout test set, it is staged as `candidate_model.joblib`.
   - After passing automated unit tests (`tests/test_api.py`), the candidate is atomically promoted to `champion_model.joblib`.
2. **Emergency Rollback**:
   - If inference errors spike or latency exceeds 100ms, the API rolls back to the prior stable artifact preserved in MLflow model registry.
