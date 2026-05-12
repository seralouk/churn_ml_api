from pydantic import BaseModel


class ChurnInput(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    contract_type: str
    internet_service: str


class ChurnOutput(BaseModel):
    churn_prediction: int
    churn_probability: float