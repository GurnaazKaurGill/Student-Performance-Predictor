"""
Tests that explanations work for whichever model training selects.

The explanation code once assumed the final model was linear, so a retrain
that picked the Random Forest would have crashed the app. These tests build
a Random Forest and check that explanations still reconcile with its
predictions exactly, and that an unsupported model is refused clearly.
"""

import os

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

from src.data.ingestion import DataIngestion
from src.features.engineering import FeatureEngineering
from src.pipeline.explain_pipeline import ExplainPipeline, explainer_description
from tests.test_explain_additivity import ALL_INPUTS

pytestmark = pytest.mark.skipif(
    not os.path.exists("artifacts/preprocessor.pkl"),
    reason="Train the model first: python -m src.pipeline.training_pipeline",
)


@pytest.fixture(scope="module")
def training_data():
    df = DataIngestion("data/raw/students.csv", "data/processed/cleaned.csv").run()
    df = FeatureEngineering(df).create_features()
    train, _ = train_test_split(df, test_size=0.2, random_state=42)
    X = joblib.load("artifacts/preprocessor.pkl").transform(train)
    return X, train["math_score"].values


@pytest.fixture(scope="module")
def forest_explainer(tmp_path_factory, training_data):
    X, y = training_data
    forest = RandomForestRegressor(n_estimators=40, random_state=42).fit(X, y)
    path = tmp_path_factory.mktemp("models") / "forest.pkl"
    joblib.dump(forest, path)
    return ExplainPipeline(model_path=str(path)), forest


def test_tree_model_gets_a_tree_explainer(forest_explainer):
    explainer, _ = forest_explainer
    assert explainer.explainer_kind == "tree"


def test_forest_explanations_add_up_to_its_predictions_for_every_input(forest_explainer):
    explainer, forest = forest_explainer
    frame = pd.DataFrame(ALL_INPUTS)
    frame["math_score"] = 0
    X = explainer.preprocessor.transform(FeatureEngineering(frame).create_features())
    predictions = forest.predict(X)

    worst = 0.0
    for inp, prediction in zip(ALL_INPUTS, predictions):
        result = explainer.explain(inp)
        total = result["base_value"] + sum(c["contribution"] for c in result["contributions"])
        worst = max(worst, abs(total - prediction))
    assert worst < 0.05, f"largest additivity gap was {worst:.3f}"


def test_forest_feature_totals_are_exact(forest_explainer, training_data):
    explainer, forest = forest_explainer
    X, _ = training_data
    totals = explainer.feature_totals(X[:100])
    gap = np.abs(explainer.exact_base_value + totals.sum(axis=1).values - forest.predict(X[:100]))
    assert gap.max() < 1e-6


def test_unsupported_model_is_refused_with_a_clear_message(tmp_path, training_data):
    X, y = training_data
    path = tmp_path / "knn.pkl"
    joblib.dump(KNeighborsRegressor().fit(X, y), path)
    with pytest.raises(NotImplementedError, match="KNeighborsRegressor"):
        ExplainPipeline(model_path=str(path))


def test_explainer_description_matches_the_model_type(forest_explainer):
    _, forest = forest_explainer
    assert "Tree" in explainer_description(forest)
    assert "Linear" in explainer_description(joblib.load("artifacts/model.pkl"))