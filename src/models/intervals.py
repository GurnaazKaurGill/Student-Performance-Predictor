"""
Prediction intervals from out-of-fold residuals
------------------------------------------------
A single predicted number implies more certainty than this model has, so
every prediction is reported with a range.

Method (simple, transparent, assumption-light):
  1. Run 5-fold cross-validation on the TRAINING data. Every training
     student is predicted by a model that never saw them, so the errors
     are honest, not flattered by memorisation.
  2. Take the spread of those errors (actual minus predicted). For an
     80% interval, keep the 10th and 90th percentiles.
  3. A new prediction's interval is  prediction + [lower_offset, upper_offset],
     clipped to the valid score range 0 to 100.

The held-out TEST set is not used to build the interval, only to check
afterwards whether about 80% of real scores actually land inside it.

Known limitation, stated on purpose: one set of offsets is applied to
every student, so the interval has the same width for everyone. The
fairness audit shows error is NOT the same for every group, so coverage
can be lower for some groups than the overall figure suggests.
"""

import json
import os

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline

INTERVALS_PATH = "artifacts/intervals.json"


def compute_interval_offsets(
    final_model, column_transformer, train_df, y_train,
    level=0.80, n_splits=5, random_state=42,
):
    """Returns the residual offsets for a central `level` interval."""
    # The preprocessing is refit inside every fold, so nothing leaks.
    pipe = Pipeline([
        ("pre", clone(column_transformer)),
        ("model", clone(final_model)),
    ])
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    out_of_fold = cross_val_predict(pipe, train_df, y_train, cv=cv)

    residuals = np.asarray(y_train, dtype=float) - out_of_fold
    alpha = (1 - level) / 2
    lower, upper = np.quantile(residuals, [alpha, 1 - alpha])

    return {
        "level": level,
        "lower_offset": round(float(lower), 2),
        "upper_offset": round(float(upper), 2),
        "n_residuals": int(len(residuals)),
        "residual_std": round(float(residuals.std()), 2),
        "method": "empirical quantiles of 5-fold out-of-fold residuals on the training set",
    }


def apply_interval(prediction, lower_offset, upper_offset):
    """Interval for one prediction, clipped to the valid 0 to 100 range."""
    lower = float(np.clip(prediction + lower_offset, 0, 100))
    upper = float(np.clip(prediction + upper_offset, 0, 100))
    return lower, upper


def interval_hits(y_true, y_pred, lower_offset, upper_offset):
    """Per-student True/False: did the real score land inside its interval?"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    lower = np.clip(y_pred + lower_offset, 0, 100)
    upper = np.clip(y_pred + upper_offset, 0, 100)
    return (y_true >= lower) & (y_true <= upper)


def interval_coverage(y_true, y_pred, lower_offset, upper_offset):
    """Share of true scores inside their interval, and the average width."""
    inside = interval_hits(y_true, y_pred, lower_offset, upper_offset)
    y_pred = np.asarray(y_pred, dtype=float)
    lower = np.clip(y_pred + lower_offset, 0, 100)
    upper = np.clip(y_pred + upper_offset, 0, 100)
    return float(inside.mean()), float((upper - lower).mean())


def save_intervals(intervals, path=INTERVALS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(intervals, f, indent=2)


def load_intervals(path=INTERVALS_PATH):
    """Returns the saved interval settings, or None if not trained yet."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)