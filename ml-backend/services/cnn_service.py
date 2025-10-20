from keras.models import load_model
from keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import os

MODEL_PATH = os.path.join("models", "cnn_model.h5")
cnn_model = load_model(MODEL_PATH)

IMG_HEIGHT = 64
IMG_WIDTH = 64

def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert uploaded image to model-ready numpy array."""
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    image_array = img_to_array(image)
    image_array = image_array / 255.0  # normalize
    return np.expand_dims(image_array, axis=0)

def predict_cnn(image: Image.Image) -> dict:
    """Make prediction for a single image."""
    input_data = preprocess_image(image)
    predictions = cnn_model.predict(input_data)
    predicted_class = int(np.argmax(predictions, axis=1)[0])
    return {
        "predicted_class": predicted_class,
        "raw_predictions": predictions.tolist()
    }
