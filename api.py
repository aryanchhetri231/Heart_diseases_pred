import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

model = joblib.load("heart_diseases_dt_model.joblib")

app = FastAPI(title='heart_diseases_prediction')


class patientdata(BaseModel):
    age: int = Field(..., ge=1, le=120, example=52)
    sex: int = Field(..., ge=0, le=1, example=1)
    cp: int = Field(..., ge=0, le=3, example=0)
    trestbps: int = Field(..., ge=80, le=250, example=125)
    chol: int = Field(..., ge=100, le=600, example=212)
    fbs: int = Field(..., ge=0, le=1, example=0)
    restecg: int = Field(..., ge=0, le=2, example=1)
    thalach: int = Field(..., ge=60, le=250, example=168)
    exang: int = Field(..., ge=0, le=1, example=0)
    oldpeak: float = Field(..., ge=0.0, le=10.0, example=1.0)
    slope: int = Field(..., ge=0, le=2, example=2)
    ca: int = Field(..., ge=0, le=4, example=2)
    thal: int = Field(..., ge=0, le=3, example=3)


class result(BaseModel):
    prediction: int
    diagnosis: str
    probability_disease: float
    risk_level: str


@app.post('/predict', response_model=result)
def predict(patient: patientdata):

    dataframe = pd.DataFrame([patient.model_dump()])

    prediction = int(model.predict(dataframe)[0])
    prob_disease = round(float(model.predict_proba(dataframe)[0][1]), 4)

    diagnosis = 'Heart Disease Detected' if prediction == 1 else 'No Heart Disease'

    # risk based on prediction first, then probability
    if prediction == 1:
        if prob_disease >= 0.75:
            risk = 'High'
        else:
            risk = 'Medium'
    else:
        risk = 'Low'

    return result(
        prediction=prediction,
        diagnosis=diagnosis,
        probability_disease=prob_disease,
        risk_level=risk
    )