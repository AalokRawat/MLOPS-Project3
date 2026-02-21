import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from alibi_detect.cd import KSDrift
from sklearn.preprocessing import StandardScaler
from prometheus_client import start_http_server, Counter, Gauge

from src.feature_store import RedisFeatureStore
from src.logger import get_logger

logger = get_logger(__name__)

app = Flask(__name__, template_folder="templates")

prediction_count = Counter("predict_count", "Prediction Counter")
drift_counter = Counter("drift_count", "Drift Counter")

MODEL_PATH = "artifacts/model/random_forest_model.pkl"
with open(MODEL_PATH, 'rb') as model_file:
    model = pickle.load(model_file)

FEATURE_NAMES = ['pclass', 'sex', 'age', 'fare', 'embarked', 'family_size', 'is_alone', 'has_cabin', 'title', 'pclass_fare', 'age_fare']

feature_store = RedisFeatureStore()
scaler = StandardScaler()

def fit_scaler_on_ref_data():
    entity_ids = feature_store.get_all_entity_ids()
    all_features = feature_store.get_batch_features(entity_ids)

    all_features_df = pd.DataFrame.from_dict(all_features, orient='index')[FEATURE_NAMES]
    print(all_features_df.head())
    scaler.fit(all_features_df)
    return scaler.transform(all_features_df)

historical_data = fit_scaler_on_ref_data()
ksd = KSDrift(x_ref=historical_data, p_val=0.05)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        Age = float(data["age"])
        Fare = float(data["fare"])
        Pclass = int(data["pclass"])
        Sex = int(data["sex"])
        Embarked = int(data["embarked"])
        Familysize = int(data["family_size"])
        Isalone = int(data["is_alone"])
        HasCabin = int(data["has_cabin"])
        Title = int(data["title"])
        Pclass_Fare = float(data["pclass_fare"])
        Age_Fare = float(data["age_fare"])

        features = pd.DataFrame( [[ Pclass, Sex, Age, Fare, Embarked, Familysize, Isalone, HasCabin, Title, Pclass_Fare, Age_Fare ]] , columns=FEATURE_NAMES)

        features_scaled = scaler.transform(features)
        drift = ksd.predict(features_scaled)
        print("Drift Response : ",drift)
        logger.info(f"Drift Response: {drift}")

        drift_response = drift.get('data',{})
        is_drift = drift_response.get('is_drift' , None)

        if is_drift is not None and is_drift==1:
            drift_counter.inc()
            print("Drift Detected....")
            logger.info("Drift Detected....")

        prediction = model.predict(features)[0]
        prediction_count.inc()
        result = "Survied" if prediction==1 else "Did Not Survive"

        return render_template("index.html", prediction_text = f"The prediction is : {result}")

    except Exception as e:
        return jsonify({'error' : str(e)})
    
@app.route("/metrics")
def metrics():
    from prometheus_client import generate_latest
    from flask import Response

    return Response(generate_latest(), content_type='text/plain')


if __name__ =="__main__":
    start_http_server(8000)
    app.run(debug=False , host='0.0.0.0' , port=5000)