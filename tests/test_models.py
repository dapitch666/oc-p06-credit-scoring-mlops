import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

from oc_p06_credit_scoring_mlops.evaluation import cross_validate_oof
from oc_p06_credit_scoring_mlops.models import EarlyStoppingLGBM
from oc_p06_credit_scoring_mlops.preprocessing import build_pipeline


def make_data(n: int = 600) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(n) < 0.2).astype(int))
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=n) + 1.5 * y,
            "noise": rng.normal(size=n),
            "KIND": pd.Categorical(np.where(y == 1, "a", rng.choice(["a", "b", "c"], n))),
        }
    )
    return X, y


SMALL = {"n_estimators": 300, "num_leaves": 8, "max_depth": 4, "patience": 20}


def test_stops_early_and_records_the_trees():
    X, y = make_data()
    model = EarlyStoppingLGBM(**SMALL).fit(X, y)
    assert 1 <= model.n_trees_ < 300
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert roc_auc_score(y, proba[:, 1]) > 0.7


def test_is_reproducible():
    X, y = make_data()
    first = EarlyStoppingLGBM(**SMALL).fit(X, y)
    second = EarlyStoppingLGBM(**SMALL).fit(X, y)
    assert first.n_trees_ == second.n_trees_
    assert np.allclose(first.predict_proba(X), second.predict_proba(X))


def test_class_weight_changes_the_probabilities():
    X, y = make_data()
    plain = EarlyStoppingLGBM(**SMALL).fit(X, y).predict_proba(X)[:, 1]
    balanced = EarlyStoppingLGBM(**SMALL, class_weight="balanced").fit(X, y).predict_proba(X)[:, 1]
    assert balanced.mean() > plain.mean()


def test_works_with_native_categories_inside_the_folds():
    X, y = make_data()
    pipeline = build_pipeline(EarlyStoppingLGBM(**SMALL), categorical="native")
    result = cross_validate_oof(
        pipeline, X, y, collect=lambda m: {"n_trees": m.named_steps["model"].n_trees_}
    )
    assert len(result.extras["n_trees"]) == 5
    assert not np.isnan(result.proba).any()
    assert roc_auc_score(y, result.proba) > 0.7


def test_predict_before_fit_raises():
    X, _ = make_data()
    with pytest.raises(NotFittedError):
        EarlyStoppingLGBM().predict_proba(X)
