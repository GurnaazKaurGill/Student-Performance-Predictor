"""
Subgroup Fairness Audit
------------------------
Runs the trained model and explainability pipeline across the entire
held-out test set, then aggregates the results by demographic and
behavioral group to check two separate questions:

  1. Does the model's reasoning (SHAP contribution) systematically
     favor or penalize any group, on average?
  2. Is the model's accuracy (RMSE) meaningfully different for any group?
  3. Do the prediction intervals deliver their promised coverage for every
     group, or only on average?

These are genuinely different questions. A model can be equally
*accurate* across groups while still *reasoning* about them differently,
and vice versa. Reporting both avoids drawing a conclusion that only one
metric would support.

Correction note: each feature's contribution is the SUM of its SHAP values
across ALL of its one-hot columns. An earlier version of this audit used
only the column of the category the student has, which understated
categorical effects (for example it halved the gender effect). The audit
now verifies, on every run, that base value plus the per-feature totals
reproduces the model's predictions exactly, and stops if it does not.

Run on demand from the project root:

    python -m src.pipeline.fairness_audit
"""

import os

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed, just saving files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.ingestion import DataIngestion
from src.data.validation import DataValidation
from src.features.engineering import FeatureEngineering
from src.models.intervals import interval_hits, load_intervals
from src.pipeline.explain_pipeline import ExplainPipeline, FEATURE_DISPLAY_NAMES
from src.utils.logger import get_logger

logger = get_logger(__name__)

CATEGORICAL = ["gender", "race/ethnicity", "parental_level_of_education"]
FLAGS = {"completed_prep": "Completed Test Prep", "standard_lunch": "Standard Lunch"}


def rebuild_test_set():
    """
    Reproduces the exact same train/test split used during training
    (same random_state), so the audit runs on the same held-out data the
    model was originally evaluated on, not a different sample.
    """
    df = DataIngestion(
        input_path="data/raw/students.csv",
        output_path="data/processed/cleaned.csv",
    ).run()
    DataValidation(df).validate()
    df = FeatureEngineering(df).create_features()
    _, test_df = train_test_split(df, test_size=0.2, random_state=42)
    return test_df


def plot_report(report: pd.DataFrame):
    """
    Saves one horizontal bar chart per feature, showing average SHAP
    contribution by category. Green for positive, red for negative,
    matching the color convention used in the dashboard.
    """
    for group_name in report["group"].unique():
        subset = report[report["group"] == group_name].sort_values("avg_shap_contribution")
        colors = ["#ef4444" if v < 0 else "#10b981" for v in subset["avg_shap_contribution"]]

        fig, ax = plt.subplots(figsize=(6, max(2, 0.5 * len(subset))))
        ax.barh(subset["category"], subset["avg_shap_contribution"], color=colors)
        ax.axvline(0, color="#999", linewidth=0.8)
        ax.set_xlabel("Average SHAP contribution (math score points)")
        ax.set_title(f"{group_name}: average model contribution by category")
        plt.tight_layout()

        filename = f"reports/fairness_{group_name.lower().replace(' ', '_').replace('/', '_')}.png"
        plt.savefig(filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved chart: {filename}")


def run_audit():
    logger.info("Rebuilding held-out test set for audit")
    test_df = rebuild_test_set()
    y_test = test_df["math_score"].values

    preprocessor = joblib.load("artifacts/preprocessor.pkl")
    model = joblib.load("artifacts/model.pkl")
    X_test = preprocessor.transform(test_df)

    explain_pipeline = ExplainPipeline()
    totals = explain_pipeline.feature_totals(X_test)  # one column per original feature

    predictions = model.predict(X_test)
    squared_errors = (predictions - y_test) ** 2

    # Safety check: the per-feature totals must reproduce every prediction.
    exact_base = float(explain_pipeline.explainer.expected_value)
    gap = np.abs(exact_base + totals.sum(axis=1).values - predictions).max()
    if gap > 1e-6:
        raise RuntimeError(f"SHAP additivity check failed (max gap {gap:.6f}); audit stopped.")
    logger.info(f"Additivity check passed (max gap {gap:.2e})")

    # Prediction-interval reliability per group (None if intervals not trained yet)
    intervals = load_intervals()
    hits = None
    if intervals is not None:
        hits = interval_hits(
            y_test, predictions, intervals["lower_offset"], intervals["upper_offset"]
        )

    rows = []

    def add_rows(display_name, labels, feature_key):
        labels = pd.Series(labels, index=test_df.index)
        for category in sorted(labels.unique()):
            mask = (labels == category).values
            rows.append({
                "group": display_name,
                "category": category,
                "count": int(mask.sum()),
                "avg_shap_contribution": round(float(totals.loc[mask, feature_key].mean()), 2),
                "rmse": round(float(np.sqrt(squared_errors[mask].mean())), 2),
                "interval_coverage": (
                    round(float(hits[mask].mean()), 3) if hits is not None else None
                ),
            })

    for col in CATEGORICAL:
        labels = test_df[col].map(explain_pipeline._title_case)
        add_rows(FEATURE_DISPLAY_NAMES[col], labels, col)

    for col, display in FLAGS.items():
        # Group by the real 0/1 value in the data, not the scaled model input.
        add_rows(display, test_df[col].map({1: "Yes", 0: "No"}), col)

    report = pd.DataFrame(rows).sort_values(
        ["group", "avg_shap_contribution"], ascending=[True, False]
    )
    overall_rmse = round(float(np.sqrt(squared_errors.mean())), 2)

    os.makedirs("reports", exist_ok=True)
    report.to_csv("reports/fairness_audit.csv", index=False)
    plot_report(report)

    logger.info(f"Overall test-set RMSE: {overall_rmse}")
    logger.info("Fairness audit report saved to reports/fairness_audit.csv")

    print(f"\nOverall test-set RMSE: {overall_rmse}\n")
    print(report.to_string(index=False))
    print("\nSaved to reports/fairness_audit.csv\n")
    return report


if __name__ == "__main__":
    run_audit()