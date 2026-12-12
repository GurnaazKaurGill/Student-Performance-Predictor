import json
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.predict_pipeline import PredictPipeline
from src.models.intervals import load_intervals
from src.pipeline.explain_pipeline import ExplainPipeline
from src.pipeline.model_card import build_model_card
from src.utils.logger import get_logger

logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup (replaces the deprecated @app.on_event("startup")).
    print("\n" + "=" * 60)
    print("Student Performance Predictor is ready:")
    print("  Frontend:  http://127.0.0.1:8000/ui/")
    print("  API docs:  http://127.0.0.1:8000/docs")
    print("=" * 60 + "\n")
    yield


app = FastAPI(
    title="Student Performance Predictor",
    description="Predicts a student's math score from demographic and preparation details.",
    version="1.1.0",
    lifespan=lifespan,
)

# Loaded once at startup, same reasoning as before: loading a model from
# disk on every request would be slow.
pipeline = PredictPipeline()
explainer = ExplainPipeline()


class StudentInput(BaseModel):
    """
    Defines exactly what a valid request looks like. FastAPI reads this
    class and automatically:
      - rejects requests missing any of these fields
      - rejects requests with the wrong type (e.g. a number where a
        string is expected)
      - generates the interactive docs at /docs from this same class
    This replaces the manual `missing = [...]` check we wrote by hand
    in the Flask version.
    """
    # Literal types restrict each field to the categories the model was
    # trained on. An unknown category used to be silently turned into
    # all-zeros by the encoder, giving a prediction that looked normal but
    # was quietly wrong. Now it is rejected with a clear 422 error, and
    # /docs shows the allowed values.
    gender: Literal["female", "male"] = Field(examples=["female"])
    race_ethnicity: Literal[
        "group A", "group B", "group C", "group D", "group E"
    ] = Field(examples=["group B"], alias="race/ethnicity")
    parental_level_of_education: Literal[
        "some high school", "high school", "some college",
        "associate's degree", "bachelor's degree", "master's degree",
    ] = Field(examples=["bachelor's degree"])
    lunch: Literal["standard", "free/reduced"] = Field(examples=["standard"])
    test_preparation_course: Literal["none", "completed"] = Field(examples=["completed"])

    model_config = ConfigDict(populate_by_name=True)


@app.get("/")
def home():
    return {"status": "Student Performance Predictor API is running"}


@app.post("/predict")
def predict(student: StudentInput):
    try:
        input_dict = student.model_dump(by_alias=True)
        result = pipeline.predict_with_interval(input_dict)
        explanation = explainer.explain(input_dict)

        return {
            "predicted_math_score": result["prediction"],
            "interval": result["interval"],
            "base_value": explanation["base_value"],
            "contributions": explanation["contributions"],
        }

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
def model_info():
    """
    Real metrics from the last actual training run, read from
    artifacts/metrics.json (written by training_pipeline.py). If the
    model hasn't been trained yet on this machine, this returns a
    clear error rather than fabricated numbers.
    """
    try:
        with open("artifacts/metrics.json") as f:
            metrics = json.load(f)
        # Prediction-interval settings, if the model was trained with them.
        metrics["intervals"] = load_intervals()
        return metrics
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="No metrics found. Run the training pipeline first: "
                   "python -m src.pipeline.training_pipeline",
        )


def _read_report(path: str, hint: str) -> dict:
    """Reads a CSV report into JSON rows, or returns a clear 404 that says
    which command creates it (never fabricated data)."""
    try:
        return {"rows": pd.read_csv(path).to_dict(orient="records")}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No report found. Run it first: {hint}")


@app.get("/model-card")
def model_card():
    """The model card: intended use, data, performance (including per group),
    limitations and ethics. Numbers are read from the real artifacts and
    reports each time, so it cannot go stale."""
    try:
        return build_model_card()
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err))


@app.get("/model-comparison")
def model_comparison():
    """Wider comparison of eleven regression models under identical,
    cross-validated conditions (reports/model_comparison.csv)."""
    return _read_report("reports/model_comparison.csv",
                        "python -m src.models.compare_models")


@app.get("/feature-importance")
def feature_importance():
    """How much worse the cross-validated error gets when each feature is
    removed (reports/feature_ablation.csv)."""
    return _read_report("reports/feature_ablation.csv",
                        "python -m src.models.feature_ablation")


@app.get("/fairness-audit")
def fairness_audit():
    """
    Serves the subgroup fairness audit (reports/fairness_audit.csv,
    produced by src/pipeline/fairness_audit.py) as JSON. Returns a
    clear error, not fabricated data, if the audit hasn't been run yet.
    """
    try:
        df = pd.read_csv("reports/fairness_audit.csv")
        return {"rows": df.to_dict(orient="records")}
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="No fairness audit found. Run it first: "
                   "python -m src.pipeline.fairness_audit",
        )


@app.get("/dataset-info")
def dataset_info():
    """
    Live summary statistics computed directly from the raw training
    data on every request. The dataset is small (1,000 rows), so this
    is cheap enough to compute on demand rather than caching.
    """
    try:
        df = pd.read_csv("data/raw/students.csv")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Raw dataset not found.")

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    def value_counts(col):
        return df[col].value_counts().sort_index().to_dict()

    return {
        "total_students": int(len(df)),
        "average_math_score": round(float(df["math_score"].mean()), 2),
        "average_reading_score": round(float(df["reading_score"].mean()), 2),
        "average_writing_score": round(float(df["writing_score"].mean()), 2),
        "gender": value_counts("gender"),
        "race_ethnicity": value_counts("race/ethnicity"),
        "parental_level_of_education": value_counts("parental_level_of_education"),
        "lunch": value_counts("lunch"),
        "test_preparation_course": value_counts("test_preparation_course"),
    }


# Serves everything in app/static/ as static files. html=True means
# requesting the root path serves index.html automatically.
# This must be added AFTER the /predict and / routes above, since
# FastAPI checks routes in the order they're defined, and a route
# mounted at "/" would otherwise intercept every request before it
# reaches /predict.
app.mount("/ui", StaticFiles(directory="app/static", html=True), name="static")