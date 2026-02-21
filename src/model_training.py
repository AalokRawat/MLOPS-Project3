import pandas as pd
import numpy
import sklearn
import pickle
import sys

from src.logger import get_logger
from src.custom_exception import CustomException
from sklearn.model_selection import train_test_split
from src.feature_store import RedisFeatureStore
from config.paths_config import *
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint
from sklearn.metrics import accuracy_score,recall_score,precision_score,f1_score

logger = get_logger(__name__)

class ModelTraining:

    def __init__(self, feature_store: RedisFeatureStore, model_path):
        self.feature_store = feature_store
        self.model_path = model_path
        self.model = None

        os.makedirs(self.model_path , exist_ok=True)
        logger.info("Model Training initialized...")

    def load_data(self, entity_ids):
        try :
            data = []
            for entity_id in entity_ids:
                data.append(self.feature_store.get_features(entity_id))
            return data
        except Exception as e:
            logger.error(f"Error while loading data {e}")
            raise CustomException(str(e), sys) 
    
    
    def prepare_data(self):
        entity_ids = self.feature_store.get_all_entity_ids()
        train_entity_ids, test_entity_ids = train_test_split(entity_ids, test_size=0.2, random_state=42)

        train_data = self.load_data(train_entity_ids)
        test_data = self.load_data(test_entity_ids)

        train_df = pd.DataFrame(train_data)
        test_df = pd.DataFrame(test_data)

        self.X_train = train_df.drop('survived', axis=1)
        self.y_train = train_df['survived']

        self.X_test = test_df.drop('survived', axis=1)
        self.y_test = test_df['survived']

        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def save_model(self, estimator):
        try: 
            file_name = f"{self.model_path}/random_forest_model.pkl"

            with open(file_name, 'wb') as model_file:
                pickle.dump(estimator, model_file)
        except Exception as e:
            logger.error(f"Error while loading data {e}")
            raise CustomException(str(e), sys) 

    def train_eval(self):

        rf = RandomForestClassifier(random_state=42)
        params_dist={
            'n_estimators' : randint(100,500),
            'max_depth' : randint(10,50),
            'min_samples_split': randint(2,10),
            'min_samples_leaf' : randint(1,5),
            'bootstrap' : [True , False] 
        }
        random_search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=params_dist,
            n_iter=5,
            cv=5,
            verbose=2,
            random_state=42,
            scoring='accuracy'
        )

        data_list = self.feature_store.get_all_entity_ids()
        random_search.fit(self.X_train, self.y_train)
        logger.info(f"Index : {self.X_train.columns}")
        logger.info(f"Best paramters : {random_search.best_params_}")
        best_rf = random_search.best_estimator_

        self.save_model(best_rf)

    def run(self):
        self.prepare_data()
        self.train_eval()
        logger.info("Model Training completed")

if __name__ == "__main__":
    feature_store = RedisFeatureStore()

    model_training = ModelTraining(feature_store, MODEL_DIR)
    model_training.run()
