import numpy as np
from keras.models import load_model

class EyeStatePredictor:
    def __init__(self, model_path):
        self.model = load_model(model_path)

    def predict_eye_state(self, eye_frame):
        eye_frame = eye_frame / 255.0
        eye_frame = eye_frame.reshape(24, 24, -1)
        eye_frame = np.expand_dims(eye_frame, axis=0)
        prediction = self.model.predict_classes(eye_frame)
        return prediction[0]