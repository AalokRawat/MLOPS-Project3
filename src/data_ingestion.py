import os
import pandas as pd
import psycopg2
from sklearn.model_selection import train_test_split
from src.logger import get_logger
from src.custom_exception import CustomException
from config.database_config import DB_CONFIG
from config.paths_config import *
from utils.common_functions import read_yaml

logger = get_logger(__name__)

class DataIngestion:
    def __init__(self, db_config, output_dir):
        self.db_config = db_config
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info("Data ingestion initialized")

    def connect_to_db(self):
        try:
            connect = psycopg2.connect(
            host = self.db_config["host"],
            port = self.db_config["port"],
            database = self.db_config["database"],
            user = self.db_config["user"],
            password = self.db_config["password"]
            )
        
            logger.info("Connected to db succesfully")
            return connect
        except Exception as e:
            logger.error(f"Failed to connect to db {e}")
            raise CustomException("Failed to connect to db", e)
    
    def extract_data(self):
        try:
            conn = self.connect_to_db()
            query = "SELECT * from public.titanic"
            df = pd.read_sql(sql = query, con = conn)

            logger.info("Read data succesful")
            return df
        except Exception as e:
            logger.error(f"Failed to read data {e}")
            raise CustomException("Failed to read data", e)
    
    def split_save(self, df):
        try:
            train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
            train_df.to_csv(TRAIN_PATH, index = False)
            test_df.to_csv(TEST_PATH, index = False)
        except Exception as e:
            logger.error(f"Failed to split data {e}")
            raise CustomException("Failed to split data", e)
        
    def run(self):
        try:
            df = self.extract_data()
            self.split_save(df)
            logger.info("Data ingestion completed")
        except Exception as e:
            logger.error(f"Error while data ingestion processing {e}")
            raise CustomException("Error while data ingestion processing", e)        


if __name__ == "__main__":
    data_ingestion = DataIngestion(DB_CONFIG, RAW_DIR)
    data_ingestion.run()
