"""
Unit and Integration Tests for Healthcare ETL & Feature Engineering
"""

import unittest
from pathlib import Path
import pandas as pd
import numpy as np

from src.etl import (
    generate_patient_surrogate_key,
    classify_icd9_diagnosis,
    run_etl
)
from src.validation import validate_raw_encounters

class TestHealthcareETL(unittest.TestCase):

    def test_patient_surrogate_key_anonymization(self):
        """Surrogate keys must be deterministic, fixed-length, and mask the raw patient number."""
        patient_id = "12345678"
        key1 = generate_patient_surrogate_key(patient_id)
        key2 = generate_patient_surrogate_key(patient_id)
        
        self.assertEqual(key1, key2, "Surrogate key generation must be deterministic.")
        self.assertTrue(key1.startswith("PAT_"), "Surrogate key must have 'PAT_' prefix.")
        self.assertNotIn(patient_id, key1, "Surrogate key must NOT leak raw patient ID.")
        self.assertEqual(len(key1), 16, "Surrogate key must be 16 characters (PAT_ + 12 hex).")

    def test_icd9_classification(self):
        """Standardizes ICD-9 codes into the 9 clinical categories."""
        self.assertEqual(classify_icd9_diagnosis("250.02"), "Diabetes")
        self.assertEqual(classify_icd9_diagnosis("410"), "Circulatory")
        self.assertEqual(classify_icd9_diagnosis("493"), "Respiratory")
        self.assertEqual(classify_icd9_diagnosis("571.5"), "Digestive")
        self.assertEqual(classify_icd9_diagnosis("599"), "Genitourinary")
        self.assertEqual(classify_icd9_diagnosis("715"), "Musculoskeletal")
        self.assertEqual(classify_icd9_diagnosis("162"), "Neoplasms")
        self.assertEqual(classify_icd9_diagnosis("820"), "Injury")
        self.assertEqual(classify_icd9_diagnosis("V58"), "Other")
        self.assertEqual(classify_icd9_diagnosis("?"), "Unknown")

    def test_validation_exclusion_of_deceased(self):
        """Deceased encounters (discharge_disposition_id=11) must be excluded from analytical mart."""
        mock_data = {
            "encounter_id": ["E1", "E2", "E3"],
            "patient_nbr": ["P1", "P2", "P3"],
            "race": ["Caucasian", "AfricanAmerican", "Caucasian"],
            "gender": ["Female", "Male", "Female"],
            "age": ["[50-60)", "[60-70)", "[70-80)"],
            "discharge_disposition_id": ["1", "11", "13"],  # E2 expired (11), E3 hospice (13)
            "admission_type_id": ["1", "1", "1"],
            "admission_source_id": ["7", "7", "7"],
            "time_in_hospital": ["3", "4", "2"],
            "num_lab_procedures": ["40", "30", "20"],
            "num_procedures": ["1", "0", "2"],
            "num_medications": ["12", "15", "8"],
            "number_outpatient": ["0", "0", "0"],
            "number_emergency": ["0", "0", "0"],
            "number_inpatient": ["0", "1", "0"],
            "diag_1": ["410", "250", "493"],
            "diag_2": ["250", "401", "250"],
            "diag_3": ["401", "V45", "401"],
            "number_diagnoses": ["5", "7", "4"],
            "readmitted": ["NO", "NO", "<30"]
        }
        df_mock = pd.DataFrame(mock_data)
        df_valid, summary = validate_raw_encounters(df_mock)
        
        self.assertEqual(len(df_valid), 1, "Only 1 encounter (discharge_disposition_id=1) should pass validation.")
        self.assertEqual(df_valid.iloc[0]["encounter_id"], "E1")
        self.assertEqual(summary["total_rejected_count"], 2)

if __name__ == "__main__":
    unittest.main()
