import joblib
import numpy as np
import pandas as pd
import shap

from src.features.engineering import FeatureEngineering
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Maps each original feature to a short, human-readable label.
# Kept explicit rather than auto-derived so the display stays correct
# even if internal naming conventions change later.
FEATURE_DISPLAY_NAMES = {
    "completed_prep": "Completed Test Prep",
    "standard_lunch": "Standard Lunch",
    "gender": "Gender",
    "race/ethnicity": "Race/Ethnicity",
    "parental_level_of_education": "Parental Education",
}


class ExplainPipeline:
    """
    Computes SHAP-based feature contributions for predictions.

    SHAP explains a prediction by comparing it against a "background"
    reference (a real sample of training data) and measuring how much
    each input pushes the prediction away from that baseline, in the
    same units as the target (math score points). Because the final
    model is Linear Regression, shap.LinearExplainer computes these
    values exactly.

    IMPORTANT (additivity): one-hot encoding turns a single feature such
    as gender into several columns, and EVERY one of those columns carries
    part of the feature's effect, including the columns for categories the
    student does not have. The contribution of the original feature is the
    SUM across all of its columns. Summing per feature is what makes

        base_value + sum(feature contributions) == prediction

    hold exactly. An earlier version showed only the active column, which
    understated categorical effects and broke this identity.
    """

    def __init__(
        self,
        model_path="artifacts/model.pkl",
        preprocessor_path="artifacts/preprocessor.pkl",
        background_path="artifacts/background_data.pkl",
    ):
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        background_data = joblib.load(background_path)

        self.explainer = self._build_explainer(self.model, background_data)
        self.raw_feature_names = self.preprocessor.get_feature_names_out()
        # expected_value is a plain number for linear models but a length-1
        # array for tree models, so it is normalised once, here.
        self.exact_base_value = float(np.ravel(self.explainer.expected_value)[0])
        self.base_value = round(self.exact_base_value, 2)

        # feature -> list of (column index, category label or None)
        self.feature_columns = self._group_columns()

        logger.info("Explainability pipeline initialized")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _build_explainer(self, model, background_data):
        """
        Chooses the SHAP explainer that matches the model type, so the
        explanation code keeps working whichever model training selects:

          - linear models (Linear Regression, Ridge, Lasso): LinearExplainer
          - tree ensembles (Random Forest, gradient boosting): TreeExplainer

        Both give values that add up exactly to the model's prediction.
        Anything else is refused clearly rather than explained wrongly.
        """
        if hasattr(model, "coef_"):
            self.explainer_kind = "linear"
            return shap.LinearExplainer(model, background_data)
        if hasattr(model, "estimators_") or hasattr(model, "tree_"):
            self.explainer_kind = "tree"
            return shap.TreeExplainer(model)
        raise NotImplementedError(
            f"Explanations support linear and tree-based models, not "
            f"{type(model).__name__}. Add an explainer for it in "
            f"ExplainPipeline._build_explainer before using it."
        )

    def _title_case(self, text: str) -> str:
        """Capitalise each word without mangling apostrophes the way
        str.title() does ("bachelor's degree" -> "Bachelor's Degree")."""
        return " ".join(word[:1].upper() + word[1:] for word in text.split(" "))

    def _group_columns(self) -> dict:
        groups = {}
        for idx, raw_name in enumerate(self.raw_feature_names):
            name = raw_name.split("__", 1)[1]  # drop 'num__' / 'cat__'
            for col in FEATURE_DISPLAY_NAMES:
                if name == col:
                    groups.setdefault(col, []).append((idx, None))
                    break
                if name.startswith(col + "_"):
                    groups.setdefault(col, []).append((idx, name[len(col) + 1:]))
                    break
        return groups

    def feature_totals(self, X) -> pd.DataFrame:
        """
        Per-feature SHAP totals for every row of an already-preprocessed
        matrix X. Returns a DataFrame with one column per original feature
        (keyed by raw feature name). Each row satisfies

            base + row.sum() == model prediction   (exactly, up to float error)
        """
        shap_values = np.asarray(self.explainer.shap_values(X))
        totals = {
            col: shap_values[:, [idx for idx, _ in entries]].sum(axis=1)
            for col, entries in self.feature_columns.items()
        }
        return pd.DataFrame(totals)

    # ------------------------------------------------------------------
    # single prediction
    # ------------------------------------------------------------------
    def explain(self, input_dict: dict) -> dict:
        """
        Returns the base value (average prediction over the background
        sample) and each original feature's total contribution to this
        specific prediction, in math-score points, largest first.

        For categorical features the label names the category the student
        actually has; the number is the feature's full contribution
        (all of its one-hot columns combined).
        """
        df = pd.DataFrame([input_dict])
        df["math_score"] = 0  # placeholder; unused by feature engineering
        df = FeatureEngineering(df).create_features()

        X = self.preprocessor.transform(df)
        totals = self.feature_totals(X).iloc[0]

        contributions = []
        for col, entries in self.feature_columns.items():
            label = FEATURE_DISPLAY_NAMES[col]
            if entries[0][1] is not None:  # categorical: name the active category
                active = max(entries, key=lambda e: X[0, e[0]])
                label = f"{label}: {self._title_case(active[1])}"
            contributions.append({
                "feature": label,
                "contribution": round(float(totals[col]), 2),
            })

        contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
        logger.info(f"Explanation computed: {len(contributions)} features")

        return {
            "base_value": self.base_value,
            "contributions": contributions,
        }


def explainer_description(model) -> str:
    """One-line description of how a model's explanations are computed,
    for documentation such as the model card."""
    if hasattr(model, "coef_"):
        return "SHAP LinearExplainer (exact for a linear model)"
    if hasattr(model, "estimators_") or hasattr(model, "tree_"):
        return "SHAP TreeExplainer (exact for tree-based models)"
    return "No explainer available for this model type"