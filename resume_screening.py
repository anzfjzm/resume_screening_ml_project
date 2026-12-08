from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pk1")
target_encoder = joblib.load("target_encoder.pkl")


@app.get("/")
def home():
    return {
        "message": "Resume Screening API is running"
    }