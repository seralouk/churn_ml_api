# Churn Prediction ML API

## Problem
Predict whether a customer is likely to churn based on account and billing attributes.

## ML Approach
A Random Forest classifier is trained using numeric and categorical customer features.

## Architecture
Data → Training pipeline → MLflow tracking → Saved model → FastAPI inference API → Docker container

## Features
- Experiment tracking with MLflow
- Model packaging
- FastAPI prediction endpoint
- Dockerized deployment
- Input validation with Pydantic

## API Example

POST /predict

Input:
{
  "tenure": 3,
  "monthly_charges": 85.5,
  "total_charges": 256.5,
  "contract_type": "month-to-month",
  "internet_service": "fiber"
}

Output:
{
  "churn_prediction": 1,
  "churn_probability": 0.73
}

## Future Improvements
- Add data validation
- Add model monitoring
- Add CI/CD
- Add batch scoring
- Add cloud deployment
- Add model registry