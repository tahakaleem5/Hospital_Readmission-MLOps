"""
Unit and Integration Tests for FastAPI Inference Service
"""

import unittest
from fastapi.testclient import TestClient
from src.api import app, load_ml_artifacts

class TestFastAPIInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        load_ml_artifacts()
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "HEALTHY")
        self.assertTrue(data["model_loaded"])

    def test_model_info_endpoint(self):
        response = self.client.get("/model_info")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "SUCCESS")
        self.assertIn("champion_model", data)

    def test_predict_single_encounter(self):
        payload = {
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
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("readmission_risk_score", data)
        self.assertIn("risk_tier", data)
        self.assertIn("clinical_recommendation", data)
        self.assertIsInstance(data["top_contributing_risk_factors"], list)
        self.assertGreater(data["readmission_risk_score"], 0.0)
        self.assertLessEqual(data["readmission_risk_score"], 1.0)

    def test_metrics_endpoint(self):
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("total_requests", data)
        self.assertIn("average_latency_ms", data)

if __name__ == "__main__":
    unittest.main()
