# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model on startup [cite: 49, 113, 131]
try:
    model = joblib.load("model.pkl")
    print("Model loaded successfully!")
except FileNotFoundError:
    raise RuntimeError("model.pkl not found. Please run model_dev.py first.")

# Define input and output schemas using Pydantic [cite: 46, 73, 111]
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float = None

app = FastAPI(title="Iris Classification API", description="API for classifying iris species")

# GET / (Health Check) [cite: 42]
@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Classification API is running"}

# GET /model-info [cite: 44]
@app.get("/model-info")
def model_info():
    return {
        "model_type": "Logistic Regression",
        "problem_type": "classification",
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    }

# POST /predict [cite: 43]
@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        # Convert Pydantic input to a numpy array for the model
        features = np.array([
            [input_data.sepal_length,
             input_data.sepal_width,
             input_data.petal_length,
             input_data.petal_width]
        ])

        # Make prediction and get confidence scores
        prediction_index = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        confidence = prediction_proba[prediction_index]

        # Map the predicted class index to the species name
        class_names = ['setosa', 'versicolor', 'virginica']
        prediction = class_names[prediction_index]

        return PredictionOutput(prediction=prediction, confidence=confidence)

    except Exception as e:
        # Handle errors gracefully [cite: 47, 94, 112]
        raise HTTPException(status_code=400, detail=str(e))