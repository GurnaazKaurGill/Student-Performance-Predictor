import pandas as pd
import joblib

from src.features.engineering import FeatureEngineering
from src.models.intervals import apply_interval, load_intervals
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PredictPipeline:
    """
    Loads the saved preprocessor and model, and turns a single new
    student's details into a predicted math_score.

    This is the piece that was missing before: train.py could produce a
    model.pkl file, but there was no code anywhere that actually loaded
    it back up and used it on new, unseen input. Without this class,
    the project stopped at "we trained something" rather than reaching
    "we can use it."
    """

    def __init__(
        self,
        model_path="artifacts/model.pkl",
        preprocessor_path="artifacts/preprocessor.pkl",
    ):
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        # Prediction-interval settings saved by the training pipeline.
        # None if the model was trained before intervals existed.
        self.interval = load_intervals()
        logger.info("Model and preprocessor loaded for inference")

    def predict(self, input_dict: dict) -> float:
        """
        input_dict should look like:
        {
            "gender": "female",
            "race/ethnicity": "group B",
            "parental_level_of_education": "bachelor's degree",
            "lunch": "standard",
            "test_preparation_course": "completed"
        }

        Note: math_score, reading_score, writing_score are NOT expected
        here, on purpose. A real caller of this API would not have them.
        """
        df = pd.DataFrame([input_dict])

        # FeatureEngineering expects a math_score column to exist because
        # it was built for training data, so we add a dummy placeholder
        # value here purely so the same class can be reused. It has no
        # effect on the output, since these engineered columns don't
        # touch math_score, reading_score, or writing_score at all.
        df["math_score"] = 0

        fe = FeatureEngineering(df)
        df = fe.create_features()

        X = self.preprocessor.transform(df)
        prediction = self.model.predict(X)[0]

        logger.info(f"Prediction made: {prediction:.2f}")
        return round(float(prediction), 2)

    def predict_with_interval(self, input_dict: dict) -> dict:
        """
        Returns the point prediction together with a prediction interval:

            {"prediction": 73.92,
             "interval": {"lower": 57.3, "upper": 91.1, "level": 0.8}}

        "interval" is None if no interval settings have been trained yet.
        """
        prediction = self.predict(input_dict)
        if self.interval is None:
            return {"prediction": prediction, "interval": None}

        lower, upper = apply_interval(
            prediction, self.interval["lower_offset"], self.interval["upper_offset"]
        )
        return {
            "prediction": prediction,
            "interval": {
                "lower": round(lower, 1),
                "upper": round(upper, 1),
                "level": self.interval["level"],
            },
        }