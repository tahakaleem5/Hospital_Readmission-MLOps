# 📖 Hospital Readmission Analytics: Data Dictionary

This document explains every single data field used in our healthcare pipeline in **simple, everyday terms**. It details both the original raw variables from the **UCI Diabetes 130-US Hospitals dataset** and the **engineered features** created for our analytics and machine learning models.

---

## 1. Table: `patient_summary` (Patient Demographics & History)

This table stores one row per unique patient, tracking their demographic background and cumulative hospital history.

| Column Name | Data Type | Example Value | Description (Simple Terms) | Privacy / Clinical Note |
| :--- | :--- | :--- | :--- | :--- |
| `patient_surrogate_key` | `VARCHAR(32)` | `PAT_B7A91F2C4E3D` | Unique patient ID created using irreversible SHA-256 encryption. | **De-identified**: Replaces the real patient number so patient identity is 100% protected. |
| `race` | `VARCHAR(50)` | `Caucasian`, `AfricanAmerican` | Reported race or ethnic background of the patient. | Standardized missing values (`?` replaced with `Missing/Other`). |
| `gender` | `VARCHAR(20)` | `Female`, `Male` | Biological sex of the patient. | Invalid records (`Unknown/Invalid`) are filtered out. |
| `age_group` | `VARCHAR(20)` | `[60-70)`, `[70-80)` | 10-year age band of the patient. | Anonymized into 10-year intervals for patient privacy. |
| `total_encounters` | `INTEGER` | `1`, `3` | Total number of hospital stays recorded for this patient. | Patients with multiple stays are at higher risk. |
| `total_length_of_stay`| `INTEGER` | `12` | Total cumulative days spent in the hospital across all visits. | Measures cumulative hospital exposure. |
| `avg_length_of_stay` | `NUMERIC(5,2)` | `4.00` | Average days per hospital encounter. | Shorter stays generally indicate faster recovery. |
| `total_prior_inpatient`| `INTEGER` | `2` | Maximum prior inpatient admissions in the last 12 months. | **#1 Strongest predictor** of 30-day readmission. |
| `total_prior_emergency`| `INTEGER` | `1` | Maximum prior emergency room visits in the last 12 months. | Indicates acute, unplanned healthcare crises. |
| `total_prior_outpatient`| `INTEGER` | `0` | Maximum prior outpatient clinic visits in the last 12 months. | Indicates routine doctor visits. |
| `has_30d_readmission` | `INTEGER` | `1` (Yes) or `0` (No) | Whether the patient had an unplanned readmission within 30 days. | Target outcome flag. |
| `active_diabetes_meds_count` | `NUMERIC(5,2)` | `2.00` | Average number of active diabetes medications prescribed. | Indicates diabetes severity. |

---

## 2. Table: `admissions` (Encounter & Hospital Stay Details)

This table stores one row per hospital encounter, describing how the patient entered and exited the hospital.

| Column Name | Data Type | Example Value | Description (Simple Terms) |
| :--- | :--- | :--- | :--- |
| `encounter_id` | `VARCHAR(50)` | `2278392` | Primary Key: Unique ID for each individual hospital visit. |
| `patient_surrogate_key`| `VARCHAR(32)`| `PAT_B7A91F2C4E3D`| Foreign Key linking to `patient_summary`. |
| `admission_type_desc` | `VARCHAR(100)`| `Emergency`, `Elective`, `Urgent` | Was this an unplanned emergency, a scheduled elective procedure, or urgent care? |
| `discharge_disposition_desc`| `VARCHAR(200)`| `Discharged to home`, `Transferred to SNF` | Where did the patient go after leaving the hospital? (Home, Skilled Nursing Facility, Home Health Care). |
| `admission_source_desc`| `VARCHAR(200)`| `Emergency Room`, `Physician Referral` | How did the patient arrive at the hospital? |
| `time_in_hospital` | `INTEGER` | `4` | How many full days (1-14) the patient stayed in the hospital bed. |
| `length_of_stay` | `INTEGER` | `4` | Standardized length-of-stay variable used in analytics. |
| `medical_specialty` | `VARCHAR(100)`| `Cardiology`, `InternalMedicine` | The doctor or department specialty that managed the patient's care. |
| `payer_code` | `VARCHAR(50)` | `MC` (Medicare), `MD` (Medicaid) | Insurance or payment category (anonymized code). |

---

## 3. Table: `diagnoses` (Clinical Diagnoses & ICD-9 Codes)

Medical diagnoses use the **International Classification of Diseases, 9th Revision (ICD-9)** standard. Our pipeline automatically maps individual ICD-9 codes into **9 high-level clinical categories**.

| Column Name | Data Type | Example Value | Description (Simple Terms) | ICD-9 Mapping Rule |
| :--- | :--- | :--- | :--- | :--- |
| `diag_1` | `VARCHAR(50)` | `414.01`, `250.00` | The primary medical reason the patient was hospitalized. | Raw ICD-9 code. |
| `diag_1_category` | `VARCHAR(100)`| `Circulatory`, `Diabetes` | The high-level disease group for the primary condition. | Mapped via standard clinical classification. |
| `diag_2_category` | `VARCHAR(100)`| `Respiratory`, `Genitourinary` | Secondary medical condition diagnosed during the stay. | Mapped via standard clinical classification. |
| `diag_3_category` | `VARCHAR(100)`| `Digestive`, `Musculoskeletal` | Tertiary medical condition diagnosed during the stay. | Mapped via standard clinical classification. |
| `diagnosis_count` | `INTEGER` | `7` | Total number of diagnoses documented for this stay (1 to 16). | Measures how many different illnesses the patient has (comorbidity). |

### ICD-9 Clinical Category Groupings:
1. **Circulatory**: Heart failure, hypertension, coronary artery disease (Codes: 390–459, 785).
2. **Respiratory**: Pneumonia, asthma, COPD, bronchitis (Codes: 460–519, 786).
3. **Digestive**: Ulcers, gastrointestinal bleeding, gastroenteritis (Codes: 520–579, 787).
4. **Diabetes**: Type 1 or Type 2 diabetes mellitus with or without complications (Code: 250.xx).
5. **Injury**: Fractures, accidental poisoning, trauma (Codes: 800–999).
6. **Musculoskeletal**: Arthritis, joint disorders, spine conditions (Codes: 710–739).
7. **Genitourinary**: Kidney disease, urinary tract infections (Codes: 580–629, 788).
8. **Neoplasms**: Benign and malignant cancers (Codes: 140–239).
9. **Other**: All other medical codes, symptoms, and administrative visits.

---

## 4. Table: `readmission` (Target Labels)

| Column Name | Data Type | Values | Description |
| :--- | :--- | :--- | :--- |
| `encounter_id` | `VARCHAR(50)` | `2278392` | Primary Key linking to the hospital encounter. |
| `readmission_class` | `VARCHAR(20)` | `<30`, `>30`, `NO` | Original three-class label from the hospital record. |
| `readmitted_30d_flag`| `INTEGER` | `1` (Readmitted <30 days), `0` (Not readmitted <30 days) | **Primary Target Variable for Machine Learning**. 1 means the patient returned to the hospital within 30 days of discharge. |
| `readmission_tier` | `VARCHAR(50)` | `30-Day Readmission`, `Late Readmission (>30d)`, `No Readmission` | Clean human-readable label for dashboard charts. |

---

## 5. Table: `hospital_readmission_mart` (Curated Analytical Data Mart)

This curated analytical table brings together all patient demographics, stay details, clinical diagnoses, laboratory tests, medication indicators, and readmission flags into a single optimized structure for dashboard querying and model training.

### Key Engineered Features in Data Mart:
- `total_prior_admissions`: Sum of `prior_inpatient + prior_emergency + prior_outpatient`.
- `active_diabetes_meds_count`: Number of active diabetes drugs (insulin, metformin, sulfonylureas, etc.) currently prescribed with a non-zero dosage.
- `medication_change_flag`: `1` if any diabetes medication dosage was changed ('Up', 'Down', or 'Ch') during the hospital stay; `0` if unchanged.
- `insulin_treatment_code`: `0` = No insulin, `1` = Steady maintenance dose, `2` = Dosage decreased, `3` = Dosage increased.
- `a1c_tested`: `1` if an HbA1c blood test was administered during hospitalization; `0` if skipped.
- `a1c_abnormal_high`: `1` if the HbA1c test result was > 8% (indicating poor long-term glucose control); `0` otherwise.
- `high_los_flag`: `1` if the patient remained in the hospital bed for 7 or more days.
- `frequent_inpatient_flag`: `1` if the patient had 2 or more inpatient hospitalizations in the preceding year.
