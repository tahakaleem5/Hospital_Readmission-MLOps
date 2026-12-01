"""
Unit and Integration Tests for Apache Airflow Orchestration DAG
"""

import unittest
from pathlib import Path
from dags.hospital_readmission_dag import (
    task_1_check_dataset_availability,
    task_2_ingest_and_record_metadata,
    task_3_load_staging_data,
    task_4_validate_data_quality,
    task_5_clean_and_transform,
    task_6_load_curated_database,
    task_7_generate_analytics_tables,
    task_8_record_pipeline_execution_status
)

class TestAirflowDAG(unittest.TestCase):

    def test_task_1_check_availability(self):
        result = task_1_check_dataset_availability()
        self.assertEqual(result["status"], "AVAILABLE")

    def test_task_2_ingest_metadata(self):
        result = task_2_ingest_and_record_metadata()
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["row_count"], 101766)

    def test_task_3_load_staging(self):
        result = task_3_load_staging_data()
        self.assertEqual(result["status"], "STAGED")
        self.assertEqual(result["staged_rows"], 101766)

    def test_task_4_validate_quality(self):
        summary = task_4_validate_data_quality()
        self.assertEqual(summary["valid_record_count"], 99340)
        self.assertEqual(summary["total_rejected_count"], 2426)

    def test_task_8_record_status(self):
        status = task_8_record_pipeline_execution_status()
        self.assertEqual(status["pipeline_status"], "SUCCESS")
        self.assertEqual(len(status["tasks_completed"]), 8)

if __name__ == "__main__":
    unittest.main()
