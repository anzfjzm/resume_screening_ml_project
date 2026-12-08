import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()


# Load ML files
model = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")


@app.get("/")
def index():
    return {
        "message": "Resume Screening API is running"
    }


@app.get("/welcome")
def get_name(name: str):
    return {
        "ML PROJECT : RESUME SCREENING": name
    }


class ResumeData(BaseModel):

    degree: str
    specialization: str
    university_tier: str

    cgpa: float
    years_experience: int
    internships_count: int
    projects_count: int

    python_skill: int
    sql_skill: int
    machine_learning_skill: int
    deep_learning_skill: int

    communication_skill: int
    leadership_skill: int

    expected_salary_lpa: float
    employment_gap_months: int


@app.post("/predict")
def predict_resume(data: ResumeData):

    # Convert input into DataFrame
    input_data = pd.DataFrame([{
        "degree": data.degree,
        "specialization": data.specialization,
        "university_tier": data.university_tier,
        "cgpa": data.cgpa,
        "years_experience": data.years_experience,
        "internships_count": data.internships_count,
        "projects_count": data.projects_count,
        "python_skill": data.python_skill,
        "sql_skill": data.sql_skill,
        "machine_learning_skill": data.machine_learning_skill,
        "deep_learning_skill": data.deep_learning_skill,
        "communication_skill": data.communication_skill,
        "leadership_skill": data.leadership_skill,
        "expected_salary_lpa": data.expected_salary_lpa,
        "employment_gap_months": data.employment_gap_months
    }])

    # Encode categorical columns
    categorical_columns = [
        "degree",
        "specialization",
        "university_tier"
    ]

    for col in categorical_columns:
        input_data[col] = label_encoders[col].transform(input_data[col])

    # Scale the data
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    prediction_value = int(prediction[0])

    # Convert prediction to result
    if prediction_value == 1:
        result = "✅ Candidate is predicted to be SELECTED"
    else:
        result = "❌ Candidate is predicted to be NOT SELECTED"

    return {
        "prediction": prediction_value,
        "result": result
    }


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )

 #uvicorn main:app --reload 