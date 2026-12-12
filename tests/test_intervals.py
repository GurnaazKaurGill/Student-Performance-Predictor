"""
Tests for prediction intervals.

The important test is calibration: an "80% interval" must actually contain
about 80% of real scores on data it was NOT built from. Checking that is
the difference between an interval and a decoration.
"""

import os

import joblib
import pytest

from src.models.intervals import apply_interval, interval_coverage, load_intervals
from src.pipeline.fairness_audit import rebuild_test_set
from src.pipeline.predict_pipeline import PredictPipeline
from tests.test_explain_additivity import ALL_INPUTS

pytestmark = pytest.mark.skipif(
    not os.path.exists("artifacts/intervals.json"),
    reason="Retrain first: python -m src.pipeline.training_pipeline",
)


def test_interval_settings_exist_and_are_sensible():
    cfg = load_intervals()
    assert cfg["lower_offset"] < 0 < cfg["upper_offset"]
    assert 0.5 <= cfg["level"] < 1.0


def test_interval_is_calibrated_on_the_held_out_test_set():
    cfg = load_intervals()
    test_df = rebuild_test_set()
    X = joblib.load("artifacts/preprocessor.pkl").transform(test_df)
    preds = joblib.load("artifacts/model.pkl").predict(X)

    coverage, _ = interval_coverage(
        test_df["math_score"].values, preds, cfg["lower_offset"], cfg["upper_offset"]
    )
    # 200 test students: the standard error of a coverage estimate is about
    # 0.03, so a gap of 0.08 would signal a real calibration problem.
    assert abs(coverage - cfg["level"]) < 0.08, f"coverage was {coverage:.3f}"


def test_every_possible_input_gets_a_valid_interval():
    predictor = PredictPipeline()
    for inp in ALL_INPUTS:
        result = predictor.predict_with_interval(inp)
        low, high = result["interval"]["lower"], result["interval"]["upper"]
        assert 0 <= low <= result["prediction"] <= high <= 100


def test_apply_interval_clips_to_the_valid_score_range():
    assert apply_interval(95, -17, 17) == (78.0, 100.0)
    assert apply_interval(5, -17, 17) == (0.0, 22.0)