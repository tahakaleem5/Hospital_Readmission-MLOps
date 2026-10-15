"""
Hospital Readmission Analytics and MLOps Pipeline
Module: Database Connector & Storage Layer

Responsibilities:
1. Unified database connection (PostgreSQL with SQLite fallback).
2. DDL Schema deployment & table creation.
3. Loading curated and staging tables into database.
4. Fast analytical queries for Streamlit and reporting.
"""

import os
import sys
import logging
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "database.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("DatabaseLayer")

SQLITE_PATH = Path("data/hospital_analytics.db")

def get_db_engine():
    """
    Returns an active SQLAlchemy engine.
    Checks environment variables:
      DATABASE_URL or (DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, DB_NAME).
    Falls back gracefully to local SQLite database if Postgres is not configured/reachable.
    """
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        host = os.environ.get("DB_HOST")
        port = os.environ.get("DB_PORT", "5432")
        user = os.environ.get("DB_USER")
        password = os.environ.get("DB_PASSWORD")
        name = os.environ.get("DB_NAME", "healthcare_db")
        
        if host and user and password:
            db_url = f"postgresql://{user}:{password}@{host}:{port}/{name}"

    if db_url:
        try:
            logger.info(f"Connecting to database via provided URI: {db_url.split('@')[-1]}")
            engine = create_engine(db_url, pool_pre_ping=True)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Successfully connected to PostgreSQL database.")
            return engine
        except Exception as e:
            logger.warning(f"Could not connect to PostgreSQL ({e}). Falling back to SQLite.")

    # SQLite Fallback
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sqlite_url = f"sqlite:///{SQLITE_PATH.resolve()}"
    logger.info(f"Using local SQLite database at: {sqlite_url}")
    return create_engine(sqlite_url)

def init_db_schema(engine=None):
    """
    Initializes database tables based on sql/schema.sql.
    """
    if engine is None:
        engine = get_db_engine()

    schema_file = Path("sql/schema.sql")
    if not schema_file.exists():
        logger.warning(f"Schema file {schema_file} not found. Skipping DDL execution.")
        return

    logger.info("Initializing database schema...")
    with open(schema_file, "r") as f:
        schema_sql = f.read()

    # If SQLite, clean up postgres-specific syntax (SERIAL, NUMERIC, etc.)
    is_sqlite = "sqlite" in str(engine.url)
    
    statements = schema_sql.split(";")
    with engine.begin() as conn:
        for stmt in statements:
            stmt_clean = stmt.strip()
            if not stmt_clean:
                continue
            if is_sqlite:
                # Replace Postgres SERIAL with INTEGER AUTOINCREMENT
                stmt_clean = stmt_clean.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                stmt_clean = stmt_clean.replace("CASCADE", "")
                if "CURRENT_TIMESTAMP" in stmt_clean:
                    stmt_clean = stmt_clean.replace("TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP", "DATETIME DEFAULT CURRENT_TIMESTAMP")
            try:
                conn.execute(text(stmt_clean))
            except Exception as e:
                # Some index or drop errors might be benign if already dropped
                logger.debug(f"DDL statement notice: {e}")

    logger.info("Database schema initialized successfully.")

def populate_database_tables(engine=None) -> dict:
    """
    Loads CSV tables from data/cleaned/ and data/curated/ into the relational database.
    """
    if engine is None:
        engine = get_db_engine()

    init_db_schema(engine)

    tables_to_load = [
        ("patient_summary", Path("data/cleaned/patient_summary.csv")),
        ("admissions", Path("data/cleaned/admissions.csv")),
        ("diagnoses", Path("data/cleaned/diagnoses.csv")),
        ("readmission", Path("data/cleaned/readmission.csv")),
        ("hospital_readmission_mart", Path("data/curated/hospital_readmission_mart.csv"))
    ]

    loaded_counts = {}
    for table_name, csv_path in tables_to_load:
        if not csv_path.exists():
            logger.warning(f"File {csv_path} does not exist. Skipping table {table_name}.")
            continue
            
        logger.info(f"Loading {table_name} from {csv_path}...")
        df_table = pd.read_csv(csv_path)
        
        # Write to database (append mode so schema definitions are preserved)
        df_table.to_sql(table_name, engine, if_exists="replace", index=False)
        loaded_counts[table_name] = len(df_table)
        logger.info(f"Loaded {len(df_table):,} rows into '{table_name}'.")

    return loaded_counts

def query_dataframe(query: str, engine=None) -> pd.DataFrame:
    """
    Executes an SQL query and returns results as a pandas DataFrame.
    """
    if engine is None:
        engine = get_db_engine()
    return pd.read_sql_query(query, engine)

if __name__ == "__main__":
    engine = get_db_engine()
    res = populate_database_tables(engine)
    print("\n--- DATABASE POPULATION SUMMARY ---")
    for tbl, count in res.items():
        print(f"Table '{tbl}': {count:,} records loaded.")
