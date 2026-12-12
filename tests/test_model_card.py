"""
Tests for the model card.

The card's whole value is that its numbers come from the real artifacts and
reports. These tests check it stays consistent with them, so it cannot
quietly drift out of date or contradict the fairness audit.
"""

import json
import os
import re

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.app import app
from src.pipeline.model_card import build_model_card, render_markdown

pytestmark = pytest.mark.skipif(
    not os.path.exists("artifacts/metrics.json"),
    reason="Train the model first: python -m src.pipeline.training_pipeline",
)

SECTIONS = ["details", "intended_use", "data", "performance", "limitations", "ethics", "recommendations"]


@pytest.fixture(scope="module")
def card():
    return build_model_card()


def test_card_has_every_section(card):
    for section in SECTIONS:
        assert card[section], f"section '{section}' is empty"


def test_out_of_scope_uses_are_stated(card):
    assert len(card["intended_use"]["out_of_scope"]) >= 2


def test_headline_rmse_matches_the_saved_metrics(card):
    metrics = json.load(open("artifacts/metrics.json"))
    final = metrics["final_model"]
    scores = (metrics["tuned_random_forest"] if "tuned" in final.lower()
              else metrics["after_leakage_fix"][final])
    shown = next(m["value"] for m in card["performance"]["overall"] if m["label"] == "Test RMSE")
    assert shown == f"{scores['rmse']:.2f}"


def test_prediction_span_is_a_valid_score_range(card):
    text = next(x for x in card["limitations"] if x.startswith("Narrow output range"))
    low, high = map(float, re.search(r"between ([\d.]+) and ([\d.]+)", text).groups())
    assert 0 <= low < high <= 100


@pytest.mark.skipif(not os.path.exists("reports/fairness_audit.csv"), reason="Run the fairness audit first")
def test_group_summary_agrees_with_the_fairness_audit(card):
    audit = pd.read_csv("reports/fairness_audit.csv")
    for g in card["performance"]["groups"]:
        part = audit[audit["group"] == g["group"]]
        assert g["rmse_lowest"]["value"] == pytest.approx(part["rmse"].min())
        assert g["rmse_highest"]["value"] == pytest.approx(part["rmse"].max())
        assert g["smallest_group"] == int(part["count"].min())


def test_markdown_contains_every_heading_and_no_em_dashes(card):
    markdown = render_markdown(card)
    for heading in ["## Model details", "## Intended use", "## Data", "## Performance",
                    "## Limitations", "## Ethical considerations", "## Recommendations"]:
        assert heading in markdown
    assert "\u2014" not in markdown


def test_model_card_endpoint_serves_the_same_card(card):
    with TestClient(app) as client:
        response = client.get("/model-card")
    assert response.status_code == 200
    assert response.json()["title"] == card["title"]