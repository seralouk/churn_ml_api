from fastapi import FastAPI
from app.schemas import ChurnInput, ChurnOutput
from src.predict import ChurnPredictor


app = FastAPI(
    title="Churn Prediction API",
    description="A small ML API for predicting customer churn.",
    version="1.0.0",
)

predictor = ChurnPredictor()


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Churn Prediction API is running"}


@app.post("/predict", response_model=ChurnOutput)
def predict_churn(payload: ChurnInput):
    result = predictor.predict(payload.model_dump())
    return result