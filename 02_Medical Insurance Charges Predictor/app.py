from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field


# Load complete pipeline
pipeline = joblib.load("insurance_pipeline.joblib")


app = FastAPI(
    title="Insurance Charges Predictor",
    version="1.0.0"
)


templates = Jinja2Templates(directory="templates")


class InsuranceInput(BaseModel):
    age: int = Field(..., ge=18, le=100)
    sex: Literal["male", "female"]
    bmi: float = Field(..., ge=10, le=60)
    children: int = Field(..., ge=0, le=10)
    smoker: Literal["yes", "no"]
    region: Literal["southwest", "southeast", "northwest", "northeast"]


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.post("/predict")
def predict_charges(input_data: InsuranceInput):

    input_df = pd.DataFrame([
        {
            "age": input_data.age,
            "sex": input_data.sex,
            "bmi": input_data.bmi,
            "children": input_data.children,
            "smoker": input_data.smoker,
            "region": input_data.region,
        }
    ])

    prediction = pipeline.predict(input_df)[0]

    return {
        "predicted_charges": round(float(prediction), 2)
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "Insurance prediction API is running"
    }