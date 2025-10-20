import joblib
import numpy as np

xgb_model = joblib.load("models/xgboost_model.joblib")

def predict_xgb(features: list[float]):
    X = np.array(features).reshape(1, -1)
    y_pred = xgb_model.predict(X)
    return int(y_pred[0])