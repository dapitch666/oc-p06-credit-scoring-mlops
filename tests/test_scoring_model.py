from functools import partial

import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops import tuning
from oc_p06_credit_scoring_mlops.models import EarlyStoppingLGBM
from oc_p06_credit_scoring_mlops.scoring_model import ScoringModel, build_signature, serving_types

PARAMS = {"num_leaves": 4, "min_child_samples": 5}


@pytest.fixture(autouse=True)
def small_trees(monkeypatch):
    monkeypatch.setattr(
        tuning, "EarlyStoppingLGBM", partial(EarlyStoppingLGBM, n_estimators=30, patience=10)
    )


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 400
    y = pd.Series((rng.random(n) < 0.2).astype(int))
    X = pd.DataFrame(
        {
            "SIGNAL": rng.normal(size=n) + y,
            "COUNT": rng.integers(0, 5, n).astype("int16"),
            "KIND": pd.Categorical(np.where(y == 1, "a", rng.choice(["a", "b", "c"], n))),
        }
    )
    return X, y


@pytest.fixture
def served(data):
    X, y = data
    pipeline = tuning.build_estimator(PARAMS).fit(X, y)
    return ScoringModel(pipeline, 0.2, X), X


def test_predict_returns_the_probability_and_the_decision(served):
    model, X = served
    out = model.predict(None, serving_types(X.head(20)))
    assert list(out.columns) == ["probability", "decision"]
    assert out["probability"].between(0, 1).all()
    assert (out["decision"] == (out["probability"] >= 0.2)).all()
    assert out["decision"].dtype == "int64"


def test_strings_give_the_scores_of_the_categories(served):
    model, X = served
    direct = model.pipeline.predict_proba(X.head(20))[:, 1]
    served_scores = model.predict(None, serving_types(X.head(20)))["probability"]
    assert np.allclose(direct, served_scores)


def test_a_missing_value_and_an_unseen_category_are_scored(served):
    model, X = served
    row = serving_types(X.head(2))
    row["COUNT"] = [np.nan, 3.0]
    row["KIND"] = [None, "unseen"]
    out = model.predict(None, row)
    assert out["probability"].notna().all()


def test_an_unseen_category_is_treated_as_missing(served):
    model, X = served
    row = serving_types(X.head(2))
    row["KIND"] = ["unseen", None]
    prepared = model._prepare(row)
    assert prepared["KIND"].isna().all()
    assert list(prepared["KIND"].cat.categories) == list(X["KIND"].cat.categories)
    scores = model.predict(None, row)["probability"]
    assert scores.iloc[0] == pytest.approx(scores.iloc[1])


def test_a_missing_feature_is_refused(served):
    model, X = served
    with pytest.raises(ValueError, match="missing features"):
        model.predict(None, serving_types(X.drop(columns="SIGNAL").head(3)))


def test_the_signature_types_follow_the_columns(data):
    X, _ = data
    signature = build_signature(X)
    types = {spec.name: spec.type.name for spec in signature.inputs.inputs}
    assert types == {"SIGNAL": "double", "COUNT": "double", "KIND": "string"}
    assert [spec.name for spec in signature.outputs.inputs] == ["probability", "decision"]


def test_serving_types_leaves_the_input_untouched(data):
    X, _ = data
    out = serving_types(X)
    assert out["COUNT"].dtype == "float64"
    assert out["KIND"].dtype == object
    assert X["COUNT"].dtype == "int16"
