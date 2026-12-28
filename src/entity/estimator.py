import sys

import pandas as pd
from sklearn.pipeline import Pipeline

from src.exception import MyException
from src.logger import logging


class MyModel:
    """Keeps the fitted preprocessor and the trained model in ONE object,
    so they're always saved, loaded and used together."""

    def __init__(self, preprocessing_object: Pipeline, trained_model_object: object):
        self.preprocessing_object = preprocessing_object   # the fitted scaler (from preprocessing.pkl)
        self.trained_model_object = trained_model_object   # the trained Random Forest

    def predict(self, dataframe: pd.DataFrame):
        """Input must already have the custom steps applied
        (gender map, dummies, renamed columns). This only scales, then predicts."""
        try:
            logging.info("Starting prediction: scaling input with the saved preprocessor")
            transformed_feature = self.preprocessing_object.transform(dataframe)
            logging.info("Predicting with the trained model")
            return self.trained_model_object.predict(transformed_feature)
        except Exception as e:
            raise MyException(e, sys) from e

    def __repr__(self):
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self):
        return f"{type(self.trained_model_object).__name__}()"