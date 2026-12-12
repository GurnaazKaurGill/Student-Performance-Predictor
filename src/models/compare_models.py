"""
Wider model comparison (sanity check on the original model choice)
-------------------------------------------------------------------
The main pipeline compares only Linear Regression and Random Forest.
This script asks a fair follow-up question: would any other common
regression model do meaningfully better on the same data?

Every model is evaluated under identical conditions:
  - same leakage-free features and the same train/test split
  - the same preprocessing, refit inside every cross-validation fold
    (so no information leaks between folds)
  - 5-fold cross-validation repeated 3 times on the TRAINING set, which is
    the fair basis for choosing a model
  - the held-out test set is touched only once per model, for reporting

Run from the project root:
    python -m src.models.compare_models
"""

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.data.ingestion import DataIngestion
from src.features.engineering import FeatureEngineering
from src.features.preprocessing import DataPreprocessing


def main():
    df = DataIngestion("data/raw/students.csv", "data/processed/cleaned.csv").run()
    df = FeatureEngineering(df).create_features()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    prep = DataPreprocessing()
    prep.create_pipeline()
    X_train, y_train = train_df, train_df["math_score"]
    X_test, y_test = test_df, test_df["math_score"]

    models = {
        "Mean guess (baseline)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "Decision Tree (depth 4)": DecisionTreeRegressor(max_depth=4, random_state=42),
        "Random Forest (default)": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
        "K-Nearest Neighbors (k=15)": KNeighborsRegressor(n_neighbors=15),
        "Support Vector Regression": SVR(kernel="rbf", C=10),
        "Neural Network (MLP)": MLPRegressor(
            hidden_layer_sizes=(32, 16), max_iter=3000, random_state=42
        ),
    }

    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rows = []

    for name, model in models.items():
        # A fresh preprocessor per model, inside the pipeline, so it is
        # refit on each cross-validation fold separately.
        pre = ColumnTransformer(
            transformers=prep.preprocessor.transformers, remainder="drop"
        )
        pipe = Pipeline([("pre", pre), ("model", model)])

        cv_scores = -cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        rows.append({
            "model": name,
            "cv_rmse_mean": round(cv_scores.mean(), 2),
            "cv_rmse_std": round(cv_scores.std(), 2),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
            "test_r2": round(float(r2_score(y_test, preds)), 3),
        })
        print(f"{name:30s} CV RMSE {rows[-1]['cv_rmse_mean']:6.2f} "
              f"(+/- {rows[-1]['cv_rmse_std']:.2f})  "
              f"test RMSE {rows[-1]['test_rmse']:6.2f}  R2 {rows[-1]['test_r2']:.3f}")

    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).sort_values("cv_rmse_mean").to_csv(
        "reports/model_comparison.csv", index=False
    )
    print("\nSaved to reports/model_comparison.csv")


if __name__ == "__main__":
    main()