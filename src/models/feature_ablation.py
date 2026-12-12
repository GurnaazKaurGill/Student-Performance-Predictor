"""
Feature ablation: how much does each feature actually contribute?
------------------------------------------------------------------
For each of the five features, refit the deployed model WITHOUT that
feature and measure how much the cross-validated error gets worse.

  - a big increase  -> the model genuinely relies on that feature
  - a tiny increase -> the feature adds little, so removing it costs almost
                       nothing (a strong argument for dropping sensitive
                       features such as race/ethnicity)

Conditions match compare_models.py: leakage-free features, preprocessing
refit inside every fold, repeated 5-fold cross-validation on the TRAINING
set only. The test set is not touched.

Run from the project root:
    python -m src.models.feature_ablation
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import RepeatedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.data.ingestion import DataIngestion
from src.features.engineering import FeatureEngineering
from src.features.preprocessing import DataPreprocessing
from src.pipeline.explain_pipeline import FEATURE_DISPLAY_NAMES


def cv_rmse(model, transformers, train_df, y_train, cv):
    pipe = Pipeline([
        ("pre", ColumnTransformer(transformers=transformers, remainder="drop")),
        ("model", clone(model)),
    ])
    scores = -cross_val_score(
        pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    )
    return float(scores.mean())


def main():
    df = DataIngestion("data/raw/students.csv", "data/processed/cleaned.csv").run()
    df = FeatureEngineering(df).create_features()
    train_df, _ = train_test_split(df, test_size=0.2, random_state=42)
    y_train = train_df["math_score"]

    deployed_model = joblib.load("artifacts/model.pkl")
    prep = DataPreprocessing()
    prep.create_pipeline()
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

    full = cv_rmse(deployed_model, prep.preprocessor.transformers, train_df, y_train, cv)
    print(f"All five features: CV RMSE {full:.2f}\n")

    rows = []
    for feature, display in FEATURE_DISPLAY_NAMES.items():
        reduced = []
        for name, pipe, cols in prep.preprocessor.transformers:
            kept = [c for c in cols if c != feature]
            if kept:
                reduced.append((name, pipe, kept))

        without = cv_rmse(deployed_model, reduced, train_df, y_train, cv)
        rows.append({
            "feature": display,
            "cv_rmse_without": round(without, 2),
            "cv_rmse_full": round(full, 2),
            "rmse_increase": round(without - full, 2),
            "increase_pct": round(100 * (without - full) / full, 1),
        })

    report = pd.DataFrame(rows).sort_values("rmse_increase", ascending=False)
    os.makedirs("reports", exist_ok=True)
    report.to_csv("reports/feature_ablation.csv", index=False)

    print(report.to_string(index=False))
    print("\nSaved to reports/feature_ablation.csv")


if __name__ == "__main__":
    main()