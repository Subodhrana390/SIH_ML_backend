import numpy as np
from keras.models import load_model

lstm_model = load_model("models/lstm_model.h5")

def predict_lstm(features: list[float]) -> int:
    X = np.array(features).reshape(1, len(features), 1)
    y_pred = (lstm_model.predict(X) > 0.5).astype("int32")
    return int(y_pred[0][0])
