"""
Regression tests for the explanation layer.

The key property: for ANY valid input,

    base_value + sum(displayed contributions) == predicted score

(within display rounding). An earlier version of the explanation panel
broke this by hiding the contribution of unselected one-hot columns.
These tests check every one of the 240 possible inputs so it cannot
silently break again.

Run from the project root:
    pytest -q
"""

import itertools
import os

import pytest

from src.pipeline.explain_pipeline import ExplainPipeline
from src.pipeline.predict_pipeline import PredictPipeline

pytestmark = pytest.mark.skipif(
    not os.path.exists("artifacts/model.pkl"),
    reason="Train the model first: python -m src.pipeline.training_pipeline",
)

GENDERS = ["female", "male"]
RACES = ["group A", "group B", "group C", "group D", "group E"]
EDUCATION = [
    "some high school", "high school", "some college",
    "associate's degree", "bachelor's degree", "master's degree",
]
LUNCH = ["standard", "free/reduced"]
PREP = ["none", "completed"]

ALL_INPUTS = [
    {
        "gender": g,
        "race/ethnicity": r,
        "parental_level_of_education": e,
        "lunch": l,
        "test_preparation_course": p,
    }
    for g, r, e, l, p in itertools.product(GENDERS, RACES, EDUCATION, LUNCH, PREP)
]


@pytest.fixture(scope="module")
def predictor():
    return PredictPipeline()


@pytest.fixture(scope="module")
def explainer():
    return ExplainPipeline()


def test_there_are_240_inputs():
    assert len(ALL_INPUTS) == 240


def test_contributions_sum_to_prediction_for_every_input(predictor, explainer):
    worst = 0.0
    for inp in ALL_INPUTS:
        prediction = predictor.predict(inp)
        explanation = explainer.explain(inp)
        total = explanation["base_value"] + sum(
            c["contribution"] for c in explanation["contributions"]
        )
        worst = max(worst, abs(total - prediction))
    # Five contributions each rounded to 2 decimals plus a rounded base
    # and prediction: the gap can never legitimately exceed a few hundredths.
    assert worst < 0.05, f"largest additivity gap was {worst:.3f}"


def test_every_explanation_has_five_distinct_features(explainer):
    for inp in ALL_INPUTS[:40]:
        features = [c["feature"] for c in explainer.explain(inp)["contributions"]]
        assert len(features) == 5
        assert len(set(features)) == 5


def test_labels_name_the_students_actual_category(explainer):
    inp = ALL_INPUTS[0]
    labels = [c["feature"] for c in explainer.explain(inp)["contributions"]]
    assert "Gender: Female" in labels
    assert "Race/Ethnicity: Group A" in labels
    assert "Parental Education: Some High School" in labels


def test_apostrophes_are_not_mangled(explainer):
    inp = dict(ALL_INPUTS[0], parental_level_of_education="bachelor's degree")
    labels = [c["feature"] for c in explainer.explain(inp)["contributions"]]
    assert "Parental Education: Bachelor's Degree" in labels
    assert not any("'S " in label for label in labels)


def test_contributions_are_sorted_by_size(explainer):
    sizes = [abs(c["contribution"]) for c in explainer.explain(ALL_INPUTS[7])["contributions"]]
    assert sizes == sorted(sizes, reverse=True)