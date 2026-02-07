from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import os

app = FastAPI()

# Load model safely
model_path = 'titanic_model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    model = None

# Define request schema
class PredictionRequest(BaseModel):
    data: list

@app.get("/")
def home():
    return {"message": "ML Model is alive!"}

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        return {"error": "Model not found"}
    
    prediction = model.predict([request.data])
    return {"prediction": prediction.tolist()}