import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from oc_p06_credit_scoring_mlops.preprocessing import CONSTANT_COLUMNS, build_pipeline


def make_frame() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 60
    frame = pd.DataFrame(
        {
            "AMOUNT": rng.normal(size=n),
            "HOLES": np.where(np.arange(n) % 4 == 0, np.nan, rng.normal(size=n)),
            "KIND": pd.Categorical(np.where(np.arange(n) % 3 == 0, "a", "b")),
            "CITY": pd.Categorical(np.where(np.arange(n) % 5 == 0, None, "x")),
        }
    )
    for column in CONSTANT_COLUMNS:
        frame[column] = 0.0
    return frame, pd.Series(np.arange(n) % 2)


def test_constant_columns_are_dropped():
    X, y = make_frame()
    pipeline = build_pipeline(DecisionTreeClassifier(), impute=False).fit(X, y)
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    assert not any(name.endswith(CONSTANT_COLUMNS) for name in names)
    assert len(names) == 4


def test_tree_variant_keeps_missing_values_and_handles_unseen_categories():
    X, y = make_frame()
    pipeline = build_pipeline(DecisionTreeClassifier(), impute=False).fit(X, y)
    new = X.head(3).copy()
    new["KIND"] = pd.Categorical(["unseen"] * 3)
    assert pipeline.predict_proba(new).shape == (3, 2)
    encoded = pipeline.named_steps["preprocessing"].transform(X)
    assert np.isnan(encoded).any()


def test_linear_variant_imputes_scales_and_one_hot_encodes():
    X, y = make_frame()
    pipeline = build_pipeline(LogisticRegression(), impute=True, scale=True).fit(X, y)
    encoded = pipeline.named_steps["preprocessing"].transform(X)
    assert not np.isnan(encoded).any()
    names = list(pipeline.named_steps["preprocessing"].get_feature_names_out())
    assert any(name.startswith("categories__KIND_") for name in names)
    assert any("missingindicator_HOLES" in name for name in names)


def test_native_categories_keep_their_dtype():
    X, y = make_frame()
    pipeline = build_pipeline(DecisionTreeClassifier(), categorical="native")
    encoded = pipeline.named_steps["preprocessing"].fit_transform(X, y)
    assert isinstance(encoded, pd.DataFrame)
    assert isinstance(encoded["KIND"].dtype, pd.CategoricalDtype)
    assert isinstance(encoded["CITY"].dtype, pd.CategoricalDtype)
    assert encoded["CITY"].isna().any()
    assert not any(column in encoded for column in CONSTANT_COLUMNS)
    assert list(encoded["KIND"].cat.categories) == list(X["KIND"].cat.categories)


def test_native_categories_reject_invalid_options():
    with pytest.raises(ValueError, match="native"):
        build_pipeline(LogisticRegression(), scale=True, impute=True, categorical="native")
    with pytest.raises(ValueError, match="categorical"):
        build_pipeline(LogisticRegression(), categorical="other")
