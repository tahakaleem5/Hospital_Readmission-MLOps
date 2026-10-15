# 🛡️ Data Validation Rules & Quality Assurance Framework

In healthcare data engineering, data quality directly affects patient safety and clinical decision-making. If bad data feeds into a model, doctors might get false risk scores.

This document describes the **validation rules**, **exclusion criteria**, and **audit logging mechanisms** enforced by our pipeline.

---

## 1. Summary of Data Quality Rules

Our pipeline enforces five core data quality rules before any data is allowed into the analytical data mart:

```
[Raw Staging Encounters: 101,766]
       │
       ├── Rule 1: Check Mandatory Identifiers (encounter_id, patient_nbr)
       ├── Rule 2: Clinical Feasibility Check (Exclude Deceased & Hospice Patients)
       ├── Rule 3: Demographic Validity (Exclude Unknown/Invalid Gender)
       ├── Rule 4: Plausible Length of Stay (1 to 14 days)
       └── Rule 5: Deduplication Check (Unique encounter_id)
       │
[Validated Encounters: 99,340 (97.62% Pass Rate)]
       │
[Rejected Records Logged: 2,426 (data/logs/rejected_records.log)]
```

---

## 2. Detailed Rule Specifications

### Rule 1: Mandatory Identifiers
* **Rule**: Every record must have a valid `encounter_id` and `patient_nbr`. Neither can be empty, null, or equal to `'?'`.
* **Clinical Justification**: Without a visit ID and patient ID, it is impossible to link patient history or track readmission over time.
* **Action on Failure**: Record is rejected immediately and logged to `rejected_records.log`.

### Rule 2: Clinical Feasibility & Hospice Exclusions (Critical Healthcare Rule)
* **Rule**: Records where `discharge_disposition_id` is in `[11, 13, 14, 19, 20, 21]` are excluded.
  - Code `11`: Expired (patient passed away during the hospitalization).
  - Code `13`: Discharged to hospice / home.
  - Code `14`: Discharged to hospice / medical facility.
  - Codes `19, 20, 21`: Expired in healthcare facilities / at home.
* **Clinical Justification**: **A patient who has died or transitioned to end-of-life palliative hospice care cannot physically or logically have an unplanned 30-day hospital readmission.** Including them would distort readmission rates and train the machine learning model on false negative targets.
* **Observed Impact**: Exactly **2,423 deceased/hospice records** were identified and safely routed to the rejected record audit log.

### Rule 3: Valid Gender Encoding
* **Rule**: `gender` must be either `'Male'` or `'Female'`.
* **Observed Impact**: Exactly **3 records** with `'Unknown/Invalid'` were removed to prevent biased sub-group modeling.

### Rule 4: Plausible Length-of-Stay Bounds
* **Rule**: `time_in_hospital` must be a positive integer between **1 and 14 days**.
* **Clinical Justification**: In acute hospital settings, encounters exceeding 14 days typically represent long-term nursing facility placement or administrative anomalies rather than acute encounters.
* **Observed Impact**: 0 records violated this bound in the UCI dataset.

### Rule 5: Encounter Deduplication
* **Rule**: Every `encounter_id` must appear exactly once in the dataset.
* **Observed Impact**: 0 duplicate encounter keys detected.

---

## 3. Special Missing-Value Codes Treatment

In real-world healthcare datasets, missing information is often encoded using symbols like `?` or `None`. Our ETL module cleans these as follows:

| Field | Raw Missing Indicator | Standardized Value | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| `race` | `?` | `Missing/Other` | Preserves encounter record without falsely guessing patient background. |
| `weight` | `?` | `Unrecorded` | Over 96% of weight values are unrecorded in this dataset; treated as a categorical absence indicator. |
| `payer_code` | `?` | `Not Specified` | Represents self-pay or unrecorded commercial insurance. |
| `medical_specialty` | `?` | `General/Unspecified` | Handled as standard general practice or internal medicine hospitalist care. |
| `A1Cresult` | `None` | `a1c_tested = 0` | Crucial clinical flag: Indicates whether the attending physician ordered an HbA1c test or not! |
| `max_glu_serum` | `None` | `glucose_tested = 0`| Indicates whether a serum glucose lab order was executed. |

---

## 4. Audit Logging and Transparency

All data validation results are permanently recorded in two audit files:
1. `data/logs/rejected_records.log`: Line-by-line timestamped log specifying every rejected encounter and the exact clinical rationale.
2. `data/logs/validation_summary.json`: Machine-readable JSON summary containing total counts, pass rates, and rejection breakdowns for automated CI/CD checks.
