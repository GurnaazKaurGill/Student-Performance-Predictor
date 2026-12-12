"""
Tests for the analysis reports the dashboard reads: the fairness audit,
the wider model comparison, and the feature ablation.

These check structure and internal consistency (for example that group
counts add up to the test set), not specific model numbers, so they keep
passing after a legitimate retrain.
"""

import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.app import app

NEEDS_MODEL = pytest.mark.skipif(
    not os.path.exists("artifacts/model.pkl"),
    reason="Train the model first: python -m src.pipeline.training_pipeline",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def needs(path, command):
    return pytest.mark.skipif(not os.path.exists(path), reason=f"Run first: {command}")


@NEEDS_MODEL
def test_model_info_includes_interval_settings(client):
    body = client.get("/model-info").json()
    assert "intervals" in body
    if body["intervals"] is not None:
        assert 0 < body["intervals"]["test_coverage"] <= 1


@needs("reports/model_comparison.csv", "python -m src.models.compare_models")
def test_model_comparison_has_a_baseline_and_beats_it(client):
    rows = client.get("/model-comparison").json()["rows"]
    assert len(rows) >= 5
    baseline = [r for r in rows if "baseline" in r["model"].lower()]
    assert len(baseline) == 1
    best = min(r["cv_rmse_mean"] for r in rows)
    assert best < baseline[0]["cv_rmse_mean"], "no model beat guessing the average"


@needs("reports/feature_ablation.csv", "python -m src.models.feature_ablation")
def test_feature_importance_covers_all_five_features_largest_first(client):
    rows = client.get("/feature-importance").json()["rows"]
    assert len(rows) == 5
    increases = [r["rmse_increase"] for r in rows]
    assert increases == sorted(increases, reverse=True)


@needs("reports/fairness_audit.csv", "python -m src.pipeline.fairness_audit")
def test_fairness_audit_group_counts_add_up_to_the_test_set():
    audit = pd.read_csv("reports/fairness_audit.csv")
    totals = audit.groupby("group")["count"].sum()
    assert totals.nunique() == 1, f"groups disagree about test-set size: {totals.to_dict()}"
    assert int(totals.iloc[0]) == 200


@needs("reports/fairness_audit.csv", "python -m src.pipeline.fairness_audit")
def test_fairness_audit_reports_interval_coverage_between_zero_and_one():
    audit = pd.read_csv("reports/fairness_audit.csv")
    assert "interval_coverage" in audit.columns
    covered = audit["interval_coverage"].dropna()
    assert len(covered) == len(audit)
    assert covered.between(0, 1).all()