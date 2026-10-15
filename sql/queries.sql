-- Hospital Readmission Analytics: Analytical Business Queries
-- Used for Streamlit / Tableau Dashboard Visualizations

-- View 1: 30-Day Readmission Rate by Age Group
SELECT 
    age AS age_group,
    COUNT(*) AS total_encounters,
    SUM(readmitted_30d_flag) AS readmitted_30d_encounters,
    ROUND(AVG(readmitted_30d_flag) * 100.0, 2) AS readmission_rate_pct
FROM hospital_readmission_mart
GROUP BY age
ORDER BY age;

-- View 2: Readmission Rate by Primary Diagnosis Category & Medical Specialty
SELECT 
    diag_1_category AS primary_diagnosis,
    medical_specialty,
    COUNT(*) AS total_encounters,
    SUM(readmitted_30d_flag) AS readmitted_30d_count,
    ROUND(AVG(readmitted_30d_flag) * 100.0, 2) AS readmission_rate_pct
FROM hospital_readmission_mart
GROUP BY diag_1_category, medical_specialty
HAVING COUNT(*) >= 50
ORDER BY readmission_rate_pct DESC
LIMIT 20;

-- View 3: Length-of-Stay Analysis vs. 30-Day Readmission
SELECT 
    length_of_stay,
    COUNT(*) AS total_encounters,
    SUM(readmitted_30d_flag) AS readmitted_30d_count,
    ROUND(AVG(readmitted_30d_flag) * 100.0, 2) AS readmission_rate_pct,
    ROUND(AVG(num_medications), 1) AS avg_medications,
    ROUND(AVG(num_lab_procedures), 1) AS avg_lab_procedures
FROM hospital_readmission_mart
GROUP BY length_of_stay
ORDER BY length_of_stay;

-- View 4: Admission Type and Discharge Disposition Patterns
SELECT 
    admission_type_desc,
    discharge_disposition_desc,
    COUNT(*) AS total_encounters,
    SUM(readmitted_30d_flag) AS readmitted_30d_count,
    ROUND(AVG(readmitted_30d_flag) * 100.0, 2) AS readmission_rate_pct
FROM hospital_readmission_mart
GROUP BY admission_type_desc, discharge_disposition_desc
HAVING COUNT(*) >= 100
ORDER BY total_encounters DESC;

-- View 5: High-Risk Cohort Profile
SELECT 
    patient_surrogate_key,
    age,
    gender,
    diag_1_category,
    length_of_stay,
    prior_inpatient,
    total_prior_admissions,
    active_diabetes_meds_count,
    medication_change_flag,
    A1Cresult,
    readmitted_30d_flag
FROM hospital_readmission_mart
WHERE (prior_inpatient >= 2 OR length_of_stay >= 7)
  AND (medication_change_flag = 1 OR a1c_abnormal_high = 1)
ORDER BY prior_inpatient DESC, length_of_stay DESC
LIMIT 100;
