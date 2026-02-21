import pandas as pd
import sys

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from src.feature_store import RedisFeatureStore
from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *

logger = get_logger(__name__)

class DataProcessing:
    def __init__(self, train_data_path, test_data_path, feature_store: RedisFeatureStore):
        self.train_data_path = train_data_path
        self.test_data_path = test_data_path
        self.data = None
        self.test_date = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.X_resampled = None
        self.y_resampled = None

        self.feature_store = feature_store
        logger.info("Your data processing is initialized")

    def load_data(self):
        try:
            self.data = pd.read_csv(self.train_data_path)
            self.test_date = pd.read_csv(self.test_data_path)
            logger.info("Succesfull loaded the data")
        except Exception as e:
            logger.error(f"Error while reading the data {e}")
            raise CustomException(str(e), sys)
    
    def preprocessing_data(self):
        try:
            self.preprocess(self.data)
            self.preprocess(self.test_date)
            logger.info("Succesfull preprocessed the data")
        except Exception as e:
            logger.error(f"Error while preprocessing the data {e}")
            raise CustomException(str(e), sys)
        
    def preprocess(self, df):
        df['age'] = df['age'].fillna(df['age'].median())
        df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
        df['sex'] = df['sex'].map({'male': 0, 'female': 1})
        df['embarked'] = df['embarked'].astype('category').cat.codes
        df['family_size'] = df['sibsp'] + df['parch'] + 1
        df['is_alone'] = (df['family_size']==1).astype(int)
        df['has_cabin'] = df['cabin'].notnull().astype(int)
        df['title'] = df['name'].str.extract(' ([A-Za-z]+)\.', expand=False).map({
            'Mr': 0,
            'Miss': 1,
            'Ms': 2,
            'Mrs': 3,
            'Ms': 4,
            'Lady': 5
            }).fillna(6)
        df['pclass_fare'] = df['pclass']*df['fare']
        df['age_fare'] = df['age'] * df['fare']

    def handle_imbalance_data(self):
        try:
            X = self.data[['pclass', 'sex', 'age', 'fare', 'embarked', 'family_size', 'is_alone', 'has_cabin', 'title', 'pclass_fare', 'age_fare']]
            y = self.data['survived']

            smote = SMOTE(random_state=42)
            self.X_resampled, self.y_resampled = smote.fit_resample(X, y)

            logger.info("Handled imbalanced data succesfully")
        except Exception as e:
            logger.error(f"Error while handling the imbalanced data {e}")
            raise CustomException(str(e), sys)
    
    def store_feature_in_redis(self):
        try:
            batch_data = {}
            for idx, row in self.data.iterrows():
                entity_id = row["passengerid"]
                features = {
                    "pclass": row["pclass"],
                    "sex" : row["sex"],
                    "age" : row["age"],
                    "fare" : row["fare"],
                    "embarked": row["embarked"],
                    "family_size": row["family_size"],
                    "is_alone": row["is_alone"],
                    "has_cabin": row["has_cabin"],
                    "title": row["title"],
                    "pclass_fare": row["pclass_fare"],
                    "age_fare": row["age_fare"],
                    "survived" : row["survived"]
                }
                batch_data[entity_id]=features
            self.feature_store.store_batch_features(batch_data)
            logger.info("Succesfully stored the feature data")
        except Exception as e:
            logger.error(f"Error while storing feature data {e}")
            raise CustomException(str(e), sys)
        
    def retrieve_features_from_redis(self, entity_id):
        features = self.feature_store.get_features(entity_id)
        if features:
            return features
        return None
    
    def run(self):
        try :
            self.load_data()
            self.preprocessing_data()
            self.handle_imbalance_data()
            self.store_feature_in_redis()
            logger.info("Data processing is completed")
        except Exception as e:
            logger.error(f"Error while data processing {e}")
            raise CustomException(str(e), sys)        

if __name__ == "__main__":
    feature_store = RedisFeatureStore()

    data_processing = DataProcessing(TRAIN_PATH, TEST_PATH, feature_store)
    data_processing.run()