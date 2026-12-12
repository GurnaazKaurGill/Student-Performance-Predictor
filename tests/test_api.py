"""
API contract tests: what the dashboard depends on.
"""

import os

import pytest
from fastapi.testclient import TestClient

from app.app import app

pytestmark = pytest.mark.skipif(
    not os.path.exists("artifacts/model.pkl"),
    reason="Train the model first: python -m src.pipeline.training_pipeline",
)

VALID = {
    "gender": "female",
    "race/ethnicity": "group B",
    "parental_level_of_education": "bachelor's degree",
    "lunch": "standard",
    "test_preparation_course": "completed",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    assert client.get("/").status_code == 200


def test_predict_returns_everything_the_dashboard_needs(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    for key in ("predicted_math_score", "interval", "base_value", "contributions"):
        assert key in body
    assert len(body["contributions"]) == 5


def test_prediction_is_reconciled_with_its_explanation(client):
    body = client.post("/predict", json=VALID).json()
    total = body["base_value"] + sum(c["contribution"] for c in body["contributions"])
    assert abs(total - body["predicted_math_score"]) < 0.05


def test_unknown_category_is_rejected_not_silently_zeroed(client):
    r = client.post("/predict", json=dict(VALID, **{"race/ethnicity": "group Z"}))
    assert r.status_code == 422


def test_missing_field_is_rejected(client):
    assert client.post("/predict", json={"gender": "male"}).status_code == 422


@pytest.mark.parametrize("path", ["/model-info", "/dataset-info"])
def test_data_endpoints_respond(client, path):
    assert client.get(path).status_code == 200