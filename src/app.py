from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import mlflow
import mlflow.sklearn
import numpy as np
import random
import os

app = FastAPI()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:8080")
mlflow.set_tracking_uri(uri=MLFLOW_TRACKING_URI)
current_model = mlflow.sklearn.load_model('models:/iris_model/latest')
next_model = mlflow.sklearn.load_model('models:/iris_model/latest')
p = 0.5


class PredictionRequest(BaseModel):
    data: List[List[float]]


@app.post("/predict")
def predict(request: PredictionRequest):
    X = np.array(request.data)
    
    if random.random() < p:
        model_used = "current"
        predictions = current_model.predict(X)
        probabilities = current_model.predict_proba(X)
    else:
        model_used = "next"
        predictions = next_model.predict(X)
        probabilities = next_model.predict_proba(X)
    
    return {
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
        "model_used": model_used
    }


class UpdateModelRequest(BaseModel):
    version: str
    name: str


@app.post("/update-model")
def update_model(request: UpdateModelRequest):
    global next_model
    next_model = mlflow.sklearn.load_model(f'models:/{request.name}/{request.version}')
    return {
        "new_model": request.name, 
        "new_version": request.version
    }


@app.post("/accept-next-model")
def accept_next_model():
    global current_model
    current_model = next_model
    return {
        "message": "Next model accepted as current model"
    }
