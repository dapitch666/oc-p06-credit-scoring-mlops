"""Preprocessing pipeline, fitted inside each cross-validation fold."""

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Unlisted-category shares that are 0 or missing for every client, so they only repeat a flag.
CONSTANT_COLUMNS = (
    "PREV_STATUS_OTHER_SHARE",
    "PREV_YIELD_OTHER_SHARE",
    "PREV_PRODUCT_OTHER_SHARE",
)


def _category_columns(X: pd.DataFrame) -> list[str]:
    return [
        column
        for column in X.select_dtypes(include=["category", "object", "string"]).columns
        if column not in CONSTANT_COLUMNS
    ]


def _number_columns(X: pd.DataFrame) -> list[str]:
    return [
        column
        for column in X.select_dtypes(exclude=["category", "object", "string"]).columns
        if column not in CONSTANT_COLUMNS
    ]


def build_pipeline(model: BaseEstimator, *, impute: bool = False, scale: bool = False) -> Pipeline:
    """Drop the constant columns, encode categories, then impute and scale only when asked."""
    if scale:
        categories = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        # A missing or unseen category gets its own code, -1, which trees can split on.
        categories = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
        )
    numbers: list[tuple[str, BaseEstimator]] = []
    if impute:
        numbers.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
    if scale:
        numbers.append(("scale", StandardScaler()))
    preprocessing = ColumnTransformer(
        [
            ("categories", categories, _category_columns),
            ("numbers", Pipeline(numbers) if numbers else "passthrough", _number_columns),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessing", preprocessing), ("model", model)])
