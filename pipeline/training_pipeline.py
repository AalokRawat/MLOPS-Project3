from config.database_config import *
from config.paths_config import *

from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src.feature_store import RedisFeatureStore
from src.model_training import ModelTraining

if __name__ == "__main__":
    data_ingestion = DataIngestion(DB_CONFIG, RAW_DIR)
    data_ingestion.run()

    feature_store = RedisFeatureStore()

    data_processing = DataProcessing(TRAIN_PATH, TEST_PATH, feature_store)
    data_processing.run()

    model_training = ModelTraining(feature_store, MODEL_DIR)
    model_training.run()