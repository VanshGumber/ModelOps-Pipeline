from fastapi import FastAPI
from pydantic import BaseModel
from model_loader import load_model, load_metadata

app = FastAPI()

model = load_model()
metadata = load_metadata()


class InputData(BaseModel):
    Temp: float
    Pressure: float


@app.get("/")
def root():
    return {"status": "Model API running"}


@app.get("/metrics")
def metrics():
    return metadata


@app.post("/predict")
def predict(data: InputData):
    features = [[data.Temp, data.Pressure]]
    prediction = model.predict(features)[0]
    return {"prediction": float(prediction)}
