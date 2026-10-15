-- Hospital Readmission Analytics Database Schema
-- Production PostgreSQL DDL Script

-- Drop existing tables in reverse dependency order
DROP TABLE IF EXISTS hospital_readmission_mart CASCADE;
DROP TABLE IF EXISTS readmission CASCADE;
DROP TABLE IF EXISTS diagnoses CASCADE;
DROP TABLE IF EXISTS admissions CASCADE;
DROP TABLE IF EXISTS patient_summary CASCADE;
DROP TABLE IF EXISTS ingestion_audit CASCADE;

-- Table: ingestion_audit
CREATE TABLE ingestion_audit (
    audit_id SERIAL PRIMARY KEY,
    extraction_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    source VARCHAR(255) NOT NULL,
    dataset_name VARCHAR(255) NOT NULL,
    row_count INT NOT NULL,
    status VARCHAR(50) NOT NULL,
    sha256_checksum VARCHAR(64)
);

-- Table: patient_summary
CREATE TABLE patient_summary (
    patient_surrogate_key VARCHAR(32) PRIMARY KEY,
    race VARCHAR(50),
    gender VARCHAR(20),
    age_group VARCHAR(20),
    total_encounters INT DEFAULT 1,
    total_length_of_stay INT DEFAULT 0,
    avg_length_of_stay NUMERIC(5,2),
    total_prior_inpatient INT DEFAULT 0,
    total_prior_emergency INT DEFAULT 0,
    total_prior_outpatient INT DEFAULT 0,
    has_30d_readmission INT DEFAULT 0,
    active_diabetes_meds_count NUMERIC(5,2) DEFAULT 0
);

-- Table: admissions
CREATE TABLE admissions (
    encounter_id VARCHAR(50) PRIMARY KEY,
    patient_surrogate_key VARCHAR(32) NOT NULL REFERENCES patient_summary(patient_surrogate_key),
    admission_type_id VARCHAR(20),
    admission_type_desc VARCHAR(100),
    discharge_disposition_id VARCHAR(20),
    discharge_disposition_desc VARCHAR(200),
    admission_source_id VARCHAR(20),
    admission_source_desc VARCHAR(200),
    time_in_hospital INT NOT NULL,
    length_of_stay INT NOT NULL,
    payer_code VARCHAR(50),
    medical_specialty VARCHAR(100)
);

-- Table: diagnoses
CREATE TABLE diagnoses (
    encounter_id VARCHAR(50) PRIMARY KEY REFERENCES admissions(encounter_id),
    patient_surrogate_key VARCHAR(32) NOT NULL,
    diag_1 VARCHAR(50),
    diag_1_category VARCHAR(100),
    diag_2 VARCHAR(50),
    diag_2_category VARCHAR(100),
    diag_3 VARCHAR(50),
    diag_3_category VARCHAR(100),
    diagnosis_count INT DEFAULT 1
);

-- Table: readmission
CREATE TABLE readmission (
    encounter_id VARCHAR(50) PRIMARY KEY REFERENCES admissions(encounter_id),
    patient_surrogate_key VARCHAR(32) NOT NULL,
    readmission_class VARCHAR(20) NOT NULL,
    readmitted_30d_flag INT NOT NULL,
    readmission_tier VARCHAR(50) NOT NULL
);

-- Table: hospital_readmission_mart (Curated Analytical Data Mart)
CREATE TABLE hospital_readmission_mart (
    encounter_id VARCHAR(50) PRIMARY KEY,
    patient_surrogate_key VARCHAR(32) NOT NULL,
    race VARCHAR(50),
    gender VARCHAR(20),
    age VARCHAR(20),
    admission_type_id VARCHAR(20),
    admission_type_desc VARCHAR(100),
    discharge_disposition_id VARCHAR(20),
    discharge_disposition_desc VARCHAR(200),
    admission_source_id VARCHAR(20),
    admission_source_desc VARCHAR(200),
    time_in_hospital INT NOT NULL,
    length_of_stay INT NOT NULL,
    medical_specialty VARCHAR(100),
    payer_code VARCHAR(50),
    num_lab_procedures INT,
    num_procedures INT,
    num_medications INT,
    prior_inpatient INT,
    prior_emergency INT,
    prior_outpatient INT,
    total_prior_admissions INT,
    diag_1 VARCHAR(50),
    diag_1_category VARCHAR(100),
    diag_2 VARCHAR(50),
    diag_2_category VARCHAR(100),
    diag_3 VARCHAR(50),
    diag_3_category VARCHAR(100),
    diagnosis_count INT,
    max_glu_serum VARCHAR(20),
    A1Cresult VARCHAR(20),
    a1c_tested INT,
    a1c_abnormal_high INT,
    glucose_tested INT,
    glucose_abnormal_high INT,
    active_diabetes_meds_count INT,
    medication_change_flag INT,
    diabetes_med_flag INT,
    insulin_treatment_code INT,
    high_los_flag INT,
    frequent_inpatient_flag INT,
    readmission_class VARCHAR(20),
    readmission_tier VARCHAR(50),
    readmitted_30d_flag INT NOT NULL
);

-- Analytical Indexes for High-Performance Dashboard Querying
CREATE INDEX idx_mart_patient ON hospital_readmission_mart(patient_surrogate_key);
CREATE INDEX idx_mart_readmission ON hospital_readmission_mart(readmitted_30d_flag);
CREATE INDEX idx_mart_diag ON hospital_readmission_mart(diag_1_category);
CREATE INDEX idx_mart_age ON hospital_readmission_mart(age);
CREATE INDEX idx_mart_los ON hospital_readmission_mart(length_of_stay);
