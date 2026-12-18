"""Serving wrapper that returns the probability of default and the decision."""

import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema
from sklearn.base import BaseEstimator


def serving_types(X: pd.DataFrame) -> pd.DataFrame:
    """Return X with categories as plain strings and every other column as float64."""
    frame = X.copy()
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            frame[column] = frame[column].astype("object")
        else:
            frame[column] = frame[column].astype("float64")
    return frame


def build_signature(X: pd.DataFrame) -> ModelSignature:
    """Return the signature of the served model: the features in, probability and decision out."""
    inputs = [
        ColSpec(
            "string" if isinstance(X[column].dtype, pd.CategoricalDtype) else "double",
            column,
            required=False,
        )
        for column in X.columns
    ]
    outputs = [ColSpec("double", "probability"), ColSpec("long", "decision")]
    return ModelSignature(inputs=Schema(inputs), outputs=Schema(outputs))


class ScoringModel(mlflow.pyfunc.PythonModel):
    """A fitted pipeline and its decision threshold, served as one model."""

    def __init__(self, pipeline: BaseEstimator, threshold: float, features: pd.DataFrame) -> None:
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.columns = list(features.columns)
        # The pipeline splits on pandas categories, which a JSON request turns into strings.
        self.categories = {
            column: list(features[column].cat.categories)
            for column in features.columns
            if isinstance(features[column].dtype, pd.CategoricalDtype)
        }

    def _prepare(self, model_input: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.columns if column not in model_input]
        if missing:
            raise ValueError(f"missing features: {missing[:5]}")
        frame = model_input[self.columns].copy()
        for column in self.columns:
            if column in self.categories:
                values = frame[column].astype("object")
                values = values.where(values.isin(self.categories[column]))
                frame[column] = pd.Categorical(values, categories=self.categories[column])
            else:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        return frame

    def predict(
        self, context: object, model_input: pd.DataFrame, params: object = None
    ) -> pd.DataFrame:
        """Return the probability of default and the decision, 1 meaning refuse the application."""
        probability = self.pipeline.predict_proba(self._prepare(model_input))[:, 1]
        return pd.DataFrame(
            {
                "probability": probability.astype("float64"),
                "decision": np.asarray(probability >= self.threshold, dtype="int64"),
            }
        )
