"""
Hospital Readmission Analytics and MLOps Pipeline
Module: Data Ingestion & Raw Landing Layer

Responsibilities:
1. Automated acquisition of UCI Diabetes 130-US Hospitals dataset.
2. Maintain raw immutable copy of extracted dataset in data/raw/.
3. Extraction metadata recording (timestamp, source, status, row count, checksum).
4. Error handling and logging of extraction failures.
5. Extraction verification and staging preparation.
"""

import os
import sys
import json
import hashlib
import zipfile
import logging
from datetime import datetime
from pathlib import Path
import urllib.request
import pandas as pd

# Setup logging
LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "ingestion.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("DataIngestion")

UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
RAW_DIR = Path("data/raw")
STAGING_DIR = Path("data/staging")
METADATA_FILE = LOG_DIR / "ingestion_metadata.json"

def calculate_file_hash(filepath: Path) -> str:
    """Computes SHA-256 hash of a file for audit and reproducibility."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def record_metadata(metadata: dict):
    """Appends or updates ingestion audit log in JSON format."""
    records = []
    if METADATA_FILE.exists():
        try:
            with open(METADATA_FILE, "r") as f:
                records = json.load(f)
                if not isinstance(records, list):
                    records = [records]
        except Exception as e:
            logger.warning(f"Could not parse existing metadata file, creating new: {e}")
            records = []
            
    records.append(metadata)
    with open(METADATA_FILE, "w") as f:
        json.dump(records, f, indent=4)
    logger.info(f"Ingestion metadata successfully saved to {METADATA_FILE}")

def download_uci_dataset(dest_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """
    Downloads the official UCI Diabetes 130-US Hospitals dataset if not already present.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "dataset_diabetes.zip"
    
    if zip_path.exists() and not force:
        logger.info(f"Raw archive already exists at {zip_path}. Skipping download.")
        return zip_path

    logger.info(f"Initiating extraction from URL: {UCI_DATASET_URL}")
    start_time = datetime.now()
    
    try:
        req = urllib.request.Request(
            UCI_DATASET_URL,
            headers={"User-Agent": "Mozilla/5.0 (Healthcare ETL Pipeline)"}
        )
        with urllib.request.urlopen(req, timeout=120) as response, open(zip_path, "wb") as out_file:
            data = response.read()
            out_file.write(data)
            
        duration_sec = (datetime.now() - start_time).total_seconds()
        logger.info(f"Download complete: {zip_path.stat().st_size / (1024*1024):.2f} MB in {duration_sec:.2f}s")
        return zip_path
    except Exception as e:
        logger.error(f"Failed to download UCI dataset: {e}")
        # Log failure
        record_metadata({
            "extraction_timestamp": datetime.utcnow().isoformat(),
            "source": "UCI Machine Learning Repository",
            "url": UCI_DATASET_URL,
            "status": "FAILED",
            "error_message": str(e),
            "row_count": 0
        })
        raise

def extract_archive(zip_path: Path, target_dir: Path = RAW_DIR) -> dict:
    """
    Extracts raw CSV files from the downloaded zip package.
    """
    logger.info(f"Extracting {zip_path} into {target_dir}")
    extracted_files = []
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        for file_info in zip_ref.infolist():
            zip_ref.extract(file_info, target_dir)
            extracted_path = target_dir / file_info.filename
            extracted_files.append({
                "filename": file_info.filename,
                "size_bytes": file_info.file_size,
                "sha256": calculate_file_hash(extracted_path)
            })
            logger.info(f"Extracted: {file_info.filename} ({file_info.file_size:,} bytes)")
    return {"extracted_files": extracted_files}

def ingest_raw_data() -> dict:
    """
    Orchestrates the raw ingestion layer:
    - Verifies raw files
    - Reads raw CSV into pandas DataFrame
    - Generates extraction audit metadata
    - Copies initial snapshot into staging
    """
    start_time = datetime.utcnow()
    zip_path = RAW_DIR / "dataset_diabetes.zip"
    data_csv = RAW_DIR / "diabetic_data.csv"
    mapping_csv = RAW_DIR / "IDS_mapping.csv"
    
    if not zip_path.exists() and not data_csv.exists():
        download_uci_dataset(RAW_DIR)
        
    if not data_csv.exists() and zip_path.exists():
        extract_archive(zip_path, RAW_DIR)
        
    if not data_csv.exists():
        raise FileNotFoundError(f"Missing raw data file: {data_csv}")

    logger.info(f"Reading raw encounter dataset from {data_csv}...")
    df_raw = pd.read_csv(data_csv, dtype=str)
    row_count, col_count = df_raw.shape
    file_hash = calculate_file_hash(data_csv)

    logger.info(f"Successfully ingested {row_count:,} rows and {col_count} columns from raw data.")

    # Prepare staging copy
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    staging_file = STAGING_DIR / "raw_encounters.csv"
    df_raw.to_csv(staging_file, index=False)
    logger.info(f"Staged raw encounters to {staging_file}")

    metadata = {
        "extraction_timestamp": start_time.isoformat(),
        "source": "UCI Machine Learning Repository (Diabetes 130-US hospitals)",
        "dataset_name": "diabetic_data.csv",
        "file_path": str(data_csv.resolve()),
        "sha256_checksum": file_hash,
        "status": "SUCCESS",
        "row_count": row_count,
        "column_count": col_count,
        "duration_seconds": (datetime.utcnow() - start_time).total_seconds(),
        "staging_path": str(staging_file.resolve())
    }
    
    record_metadata(metadata)
    return metadata

if __name__ == "__main__":
    meta = ingest_raw_data()
    print("\n--- INGESTION SUMMARY ---")
    print(json.dumps(meta, indent=2))
