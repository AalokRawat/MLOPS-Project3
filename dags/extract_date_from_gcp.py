import csv
import os
from datetime import datetime
from airflow.sdk import dag, task  # Airflow 3 specific
from airflow.providers.google.cloud.hooks.gcs import GCSHook
from airflow.providers.postgres.hooks.postgres import PostgresHook

# Configuration
GCS_BUCKET = "aalokr_mlops_project3"
GCS_BLOB_PATH = "Titanic-Dataset.csv"
POSTGRES_CONN_ID = "postgres_default"
TARGET_TABLE = "titanic"

@dag(
    dag_id="gcs_to_postgres_etl_v3",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["etl", "gcp", "postgres"]
)
def gcs_to_postgres_pipeline():

    @task
    def extract_from_gcs():
        """Downloads CSV from GCS to local worker temp storage"""
        gcs_hook = GCSHook(gcp_conn_id="google_cloud_default")
        local_file = "/tmp/extracted_data.csv"
        
        # Download the file
        gcs_hook.download(
            bucket_name=GCS_BUCKET,
            object_name=GCS_BLOB_PATH,
            filename=local_file
        )
        return local_file

    @task
    def prepare_table(file_path: str):
        """Reads CSV headers and creates table if it doesn't exist"""
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            headers = next(reader)
        
        # Clean header names (remove spaces/special chars)
        clean_headers = [f'"{h.strip().lower()}" TEXT' for h in headers]
        columns_sql = ", ".join(clean_headers)
        
        create_sql = f"CREATE TABLE IF NOT EXISTS {TARGET_TABLE} ({columns_sql});"
        
        pg_hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
        pg_hook.run(create_sql)
        return file_path
    
    @task
    def load_to_postgres(file_path: str):
        """Loads CSV into Postgres using high-speed COPY command"""
        pg_hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
        
        # SQL command for high-speed bulk loading
        copy_sql = f"""
            COPY {TARGET_TABLE} 
            FROM STDIN 
            WITH (FORMAT csv, HEADER true, DELIMITER ',');
        """
        
        # copy_expert is faster than row-by-row insertion
        pg_hook.copy_expert(sql=copy_sql, filename=file_path)
        
        # Cleanup temporary file
        if os.path.exists(file_path):
            os.remove(file_path)

    # Define Workflow
    csv_file = extract_from_gcs()
    ready_path = prepare_table(csv_file)
    load_to_postgres(ready_path)

# Instantiate
gcs_to_postgres_pipeline()
