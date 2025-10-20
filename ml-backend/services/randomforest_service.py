import numpy as np
from joblib import load

rf_model = load("models/random_forest.joblib")

def predict_rf(data: dict):
    features = np.array([
        data['displacement'],
        data['velocity'],
        data['acceleration'],
        data['cav'],
        data['event_count'],
        data['magnitude'],
        data['energy'],
        data['b_value'],
        data['rainfall'],
        data['rain_24h'],
        data['deform_area'],
        data['falling_objects'],
        data['opt_flow'],
        data['bench_height']
    ]).reshape(1, -1)
    
    pred = rf_model.predict(features)[0]
    return int(pred)