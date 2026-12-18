import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

from oc_p06_credit_scoring_mlops.evaluation import cross_validate_oof
from oc_p06_credit_scoring_mlops.models import (
    EarlyStoppingCatBoost,
    EarlyStoppingLGBM,
    EarlyStoppingXGB,
    inner_split,
)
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


def test_early_stopping_watches_the_auc_only():
    X, y = make_data()
    model = EarlyStoppingLGBM(**SMALL).fit(X, y)
    assert list(model.model_.evals_result_["valid_0"]) == ["auc"]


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


SMALL_XGB = {"n_estimators": 300, "max_depth": 3, "patience": 20, "n_jobs": 2}
SMALL_CAT = {"iterations": 300, "depth": 4, "patience": 20, "thread_count": 2}


def test_inner_split_is_stratified_and_reproducible():
    y = np.array([0] * 90 + [1] * 10)
    fit_rows, stop_rows = inner_split(y, 0.2, 1)
    assert len(stop_rows) == 20
    assert y[stop_rows].sum() == 2
    assert not set(fit_rows) & set(stop_rows)
    assert np.array_equal(stop_rows, inner_split(y, 0.2, 1)[1])


@pytest.mark.parametrize(
    ("model", "categorical"),
    [
        (EarlyStoppingXGB(**SMALL_XGB), "encode"),
        (EarlyStoppingCatBoost(**SMALL_CAT), "native"),
    ],
)
def test_boosters_stop_early_inside_the_folds(model, categorical):
    X, y = make_data()
    X.loc[::7, "KIND"] = np.nan
    X.loc[::5, "noise"] = np.nan
    pipeline = build_pipeline(model, categorical=categorical)
    result = cross_validate_oof(
        pipeline, X, y, collect=lambda m: {"n_trees": m.named_steps["model"].n_trees_}
    )
    assert len(result.extras["n_trees"]) == 5
    assert all(1 <= n < 300 for n in result.extras["n_trees"])
    assert not np.isnan(result.proba).any()
    assert roc_auc_score(y, result.proba) > 0.7


@pytest.mark.parametrize(
    "model", [EarlyStoppingXGB(**SMALL_XGB), EarlyStoppingCatBoost(**SMALL_CAT)]
)
def test_boosters_are_reproducible_and_check_fit(model):
    X, y = make_data()
    X = (
        X.assign(KIND=X["KIND"].cat.codes.astype(float))
        if isinstance(model, EarlyStoppingXGB)
        else X
    )
    with pytest.raises(NotFittedError):
        model.predict_proba(X)
    first = clone(model).fit(X, y)
    second = clone(model).fit(X, y)
    assert first.n_trees_ == second.n_trees_
    assert np.allclose(first.predict_proba(X), second.predict_proba(X))


def test_catboost_gives_a_missing_category_its_own_value():
    X, y = make_data()
    model = EarlyStoppingCatBoost(**SMALL_CAT).fit(X, y)
    unseen = X.head(5).copy()
    unseen["KIND"] = pd.Categorical([None, "a", "b", None, "c"], categories=["a", "b", "c"])
    prepared = model._prepare(unseen)
    assert prepared["KIND"].tolist() == ["missing", "a", "b", "missing", "c"]
    assert model.predict_proba(unseen).shape == (5, 2)


def test_bagging_and_leaf_size_reach_the_booster_and_default_to_lightgbm_values():
    X, y = make_data()
    defaults = EarlyStoppingLGBM(**SMALL).fit(X, y).model_.get_params()
    assert (defaults["min_child_samples"], defaults["subsample"]) == (20, 1.0)
    assert defaults["subsample_freq"] == 0
    model = EarlyStoppingLGBM(**SMALL, min_child_samples=50, subsample=0.7, subsample_freq=1)
    params = model.fit(X, y).model_.get_params()
    assert (params["min_child_samples"], params["subsample"], params["subsample_freq"]) == (
        50,
        0.7,
        1,
    )
