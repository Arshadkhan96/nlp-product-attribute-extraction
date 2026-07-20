from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

models = joblib.load("../model/model.pkl")

class ProductRequest(BaseModel):
    description: str

@app.post("/extract")
def extract_attributes(request: ProductRequest):

    text = request.description

    result = {}

    for attribute, model in models.items():
        prediction = model.predict([text])[0]
        result[attribute] = prediction

    return result