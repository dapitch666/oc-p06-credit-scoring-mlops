import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from oc_p06_credit_scoring_mlops.comparison import (
    fold_scores,
    load_fold_scores,
    paired_difference,
    twin_features,
)
from oc_p06_credit_scoring_mlops.tracking import run_model

TAGS = {
    "model_family": "dummy",
    "feature_set": "demo",
    "imbalance_handling": "none",
    "data_scope": "full",
    "stage": "x",
}


def make_scores(n_folds: int = 5, size: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.tile([0] * 8 + [1] * 2, n_folds * size // 10)
    folds = np.repeat(np.arange(n_folds), size)
    return y, folds, rng


def test_fold_scores_of_a_perfect_model():
    y, folds, _ = make_scores()
    table = fold_scores(y, y.astype(float), folds)
    assert list(table.index) == [0, 1, 2, 3, 4]
    assert (table["auc"] == 1.0).all()
    assert (table["cost"] == 0.0).all()


def test_fold_scores_uses_the_threshold_of_the_other_folds():
    y, folds, rng = make_scores()
    proba = np.where(y == 1, rng.uniform(0.4, 1, len(y)), rng.uniform(0, 0.6, len(y)))
    table = fold_scores(y, proba, folds)
    assert table["auc"].between(0.5, 1).all()
    # Refusing nobody costs 10 * default rate, so a useful model stays below it.
    assert (table["cost"] < 10 * y.mean()).all()


@pytest.mark.parametrize(
    "folds",
    [np.zeros(200), np.arange(10)],
    ids=["one fold", "wrong length"],
)
def test_fold_scores_rejects_bad_folds(folds):
    y, _, _ = make_scores()
    with pytest.raises(ValueError):
        fold_scores(y, y.astype(float), folds)


def test_fold_scores_rejects_a_fold_with_one_class():
    y = np.array([0, 1] * 10 + [0] * 20)
    folds = np.repeat([0, 1], 20)
    with pytest.raises(ValueError, match="single class"):
        fold_scores(y, y.astype(float), folds)


def table(auc, cost):
    return pd.DataFrame({"auc": auc, "cost": cost}).rename_axis("fold")


def test_paired_difference_mean_standard_error_and_worse_folds():
    scores = {
        "ref": table([0.80, 0.80, 0.80, 0.80], [0.50, 0.50, 0.50, 0.50]),
        "model": table([0.79, 0.81, 0.78, 0.82], [0.52, 0.48, 0.54, 0.52]),
    }
    result = paired_difference(scores, "ref")
    auc = result[result["measure"] == "auc"].iloc[0]
    cost = result[result["measure"] == "cost"].iloc[0]
    assert auc["difference"] == pytest.approx(0.0)
    assert auc["standard_error"] == pytest.approx(0.0091287, rel=1e-4)
    assert auc["folds_worse"] == 2
    assert cost["difference"] == pytest.approx(0.015)
    assert cost["folds_worse"] == 3
    assert cost["per_fold"] == pytest.approx((0.02, -0.02, 0.04, 0.02))
    assert set(result["model"]) == {"model"}


def test_a_tie_has_no_worse_fold_and_no_error():
    same = table([0.8, 0.8, 0.8], [0.5, 0.5, 0.5])
    result = paired_difference({"ref": same, "twin": same.copy()}, "ref")
    assert (result["difference"] == 0).all()
    assert (result["standard_error"] == 0).all()
    assert (result["folds_worse"] == 0).all()


def test_paired_difference_rejects_an_unknown_reference_and_other_folds():
    base = table([0.8, 0.8], [0.5, 0.5])
    with pytest.raises(ValueError, match="reference"):
        paired_difference({"a": base}, "b")
    shifted = base.set_axis([1, 2], axis=0)
    with pytest.raises(ValueError, match="same folds"):
        paired_difference({"a": base, "b": shifted}, "a")


def small_runs(uri):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=200)})
    y = pd.Series(np.tile([0] * 8 + [1] * 2, 20))
    ids = {}
    for name in ("first", "second"):
        outcome = run_model(name, "d", TAGS, DummyClassifier(strategy="prior"), X, y, uri=uri)
        ids[name] = outcome.run_id
    return y, pd.DataFrame({"run_id": ids}).rename_axis("name")


def test_load_fold_scores_reads_the_logged_predictions(uri):
    y, runs = small_runs(uri)
    scores = load_fold_scores(runs, y, uri)
    assert set(scores) == {"first", "second"}
    assert len(scores["first"]) == 5
    assert (scores["first"]["auc"] == 0.5).all()


def test_load_fold_scores_rejects_a_run_of_another_length(uri):
    y, runs = small_runs(uri)
    with pytest.raises(ValueError, match="predictions"):
        load_fold_scores(runs, y.iloc[:100], uri)


def make_features():
    rng = np.random.default_rng(0)
    base = rng.normal(size=500)
    X = pd.DataFrame(
        {
            "v1_base": base,
            "v1_other": rng.normal(size=500),
            "v2_copy": np.exp(base),
            "v2_new": rng.normal(size=500),
            "v2_gappy": np.where(rng.random(500) < 0.3, np.nan, base**3),
            "KIND": pd.Categorical(rng.choice(["a", "b"], 500)),
        }
    )
    return X


def test_twin_features_finds_a_monotone_copy_and_ignores_independent_ones():
    result = twin_features(
        make_features(), ["v2_copy", "v2_new", "v2_gappy"], ["v1_base", "v1_other", "KIND"]
    ).set_index("feature")
    assert result.loc["v2_copy", "twin"] == "v1_base"
    assert result.loc["v2_copy", "correlation"] == pytest.approx(1.0)
    assert result.loc["v2_copy", "duplicate"]
    assert result.loc["v2_gappy", "twin"] == "v1_base"
    assert result.loc["v2_gappy", "duplicate"]
    assert not result.loc["v2_new", "duplicate"]


def test_twin_features_never_returns_the_candidate_itself():
    result = twin_features(make_features(), ["v1_base"], ["v1_base", "v1_other"])
    assert result.loc[0, "twin"] == "v1_other"
    assert not result.loc[0, "duplicate"]


def test_twin_features_threshold_and_errors():
    X = make_features()
    strict = twin_features(X, ["v2_gappy"], ["v1_base"], threshold=1.01)
    assert not strict.loc[0, "duplicate"]
    with pytest.raises(ValueError, match="absent"):
        twin_features(X, ["nope"], ["v1_base"])
    with pytest.raises(ValueError, match="numeric"):
        twin_features(X, ["KIND"], ["v1_base"])


def test_twin_features_without_a_numeric_reference_gives_no_twin():
    result = twin_features(make_features(), ["v2_new"], ["KIND"])
    assert result.loc[0, "twin"] is None
    assert not result.loc[0, "duplicate"]
