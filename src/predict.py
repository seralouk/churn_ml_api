import pandas as pd
import mlflow.sklearn


MODEL_PATH = "models/churn_model"


class ChurnPredictor:
    def __init__(self):
        self.model = mlflow.sklearn.load_model(MODEL_PATH)

    def predict(self, input_data: dict) -> dict:
        df = pd.DataFrame([input_data])

        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0][1]

        return {
            "churn_prediction": int(prediction),
            "churn_probability": float(probability),
        }