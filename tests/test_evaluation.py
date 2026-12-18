import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from oc_p06_credit_scoring_mlops.evaluation import (
    cross_validate_oof,
    development_rows,
    holdout_rows,
    mean_importance,
    select_top_features,
    stratified_sample,
    summarize,
)
from oc_p06_credit_scoring_mlops.preprocessing import build_pipeline

SEEN: list[tuple[str, np.ndarray]] = []


class Spy(ClassifierMixin, BaseEstimator):
    """Records the row ids it is fitted and scored on."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        SEEN.append(("fit", X["ROW_ID"].to_numpy()))
        return self

    def predict_proba(self, X):
        SEEN.append(("predict", X["ROW_ID"].to_numpy()))
        p = np.full(len(X), 0.5)
        return np.column_stack([1 - p, p])


def make_train(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = np.tile([0, 0, 0, 0, 1], n // 5)
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": target,
            "IS_HOLDOUT": np.isin(np.arange(n) % 10, (3, 9)),
            "ROW_ID": np.arange(n),
            "AMOUNT": rng.normal(100, 30, n) + 40 * target,
        }
    )


def test_development_rows_excludes_holdout_and_non_features():
    train = make_train()
    X, y = development_rows(train)
    assert len(X) == len(y) == 80
    assert list(X.columns) == ["ROW_ID", "AMOUNT"]
    holdout_ids = set(train.loc[train["IS_HOLDOUT"], "ROW_ID"])
    assert holdout_ids.isdisjoint(X["ROW_ID"])


def test_development_rows_needs_the_flag():
    with pytest.raises(ValueError, match="IS_HOLDOUT"):
        development_rows(make_train().drop(columns="IS_HOLDOUT"))


def test_no_holdout_row_reaches_the_estimator():
    train = make_train()
    X, y = development_rows(train)
    SEEN.clear()
    cross_validate_oof(Spy(), X, y)
    holdout_ids = set(train.loc[train["IS_HOLDOUT"], "ROW_ID"])
    assert SEEN
    assert all(holdout_ids.isdisjoint(ids) for _, ids in SEEN)


def test_every_row_is_predicted_once_outside_its_training_rows():
    X, y = development_rows(make_train())
    SEEN.clear()
    result = cross_validate_oof(Spy(), X, y)
    assert not np.isnan(result.proba).any()
    assert sorted(np.unique(result.folds)) == [0, 1, 2, 3, 4]
    fits = [ids for kind, ids in SEEN if kind == "fit"]
    predicts = [ids for kind, ids in SEEN if kind == "predict"]
    assert len(fits) == 5
    validation = [ids for ids in predicts if len(ids) == 16]
    assert sorted(np.concatenate(validation)) == sorted(X["ROW_ID"])
    for fit_ids, validation_ids in zip(fits, validation, strict=True):
        assert set(fit_ids).isdisjoint(validation_ids)


class MeanSpy(ClassifierMixin, BaseEstimator):
    """Records the column means of the data it is fitted on."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        MEANS.append(np.asarray(X).mean(axis=0))
        return self

    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5)


MEANS: list[np.ndarray] = []


def test_scaler_is_fitted_inside_each_fold():
    X, y = development_rows(make_train())
    MEANS.clear()
    cross_validate_oof(build_pipeline(MeanSpy(), impute=True, scale=True), X, y)
    assert len(MEANS) == 5
    # A scaler fitted on all rows would leave a non-zero mean on each fold's training rows.
    assert all(np.abs(means[:2]).max() < 1e-8 for means in MEANS)


def test_summarize_reports_threshold_and_extra_metrics():
    X, y = development_rows(make_train())
    result = cross_validate_oof(
        build_pipeline(LogisticRegression(), impute=True, scale=True), X[["AMOUNT"]], y
    )
    metrics = summarize(y, result)
    assert 0 < metrics["best_threshold"] < 1
    assert metrics["business_cost"] <= metrics["cost_crossfit"] + 0.1
    assert metrics["business_cost"] <= 1.0
    for key in (
        "roc_auc",
        "recall",
        "precision",
        "accuracy",
        "f1",
        "train_auc",
        "fit_time_total_s",
    ):
        assert key in metrics


def test_prior_dummy_is_the_cheaper_of_accept_all_and_refuse_all():
    X, y = development_rows(make_train())
    metrics = summarize(y, cross_validate_oof(DummyClassifier(strategy="prior"), X, y))
    assert metrics["roc_auc"] == pytest.approx(0.5)
    rate = y.mean()
    assert metrics["business_cost"] == pytest.approx(min(10 * rate, 1 - rate))


def test_fixed_threshold_is_not_optimized():
    X, y = development_rows(make_train())
    result = cross_validate_oof(DummyClassifier(strategy="prior"), X, y)
    metrics = summarize(y, result, threshold=0.5)
    assert metrics["best_threshold"] == 0.5
    assert metrics["business_cost"] == metrics["cost_crossfit"]


def test_leak_warning():
    train = make_train()
    train["AMOUNT"] = train["TARGET"] * 100.0
    X, y = development_rows(train)
    result = cross_validate_oof(
        build_pipeline(LogisticRegression(), impute=True, scale=True), X[["AMOUNT"]], y
    )
    with pytest.warns(UserWarning, match="leak"):
        metrics = summarize(y, result)
    assert metrics["leak_suspected"]


def test_no_warning_below_the_limit(recwarn):
    X, y = development_rows(make_train())
    summarize(y, cross_validate_oof(DummyClassifier(strategy="prior"), X, y))
    assert not [w for w in recwarn if "leak" in str(w.message)]


def test_stratified_sample_keeps_the_rate_and_is_reproducible():
    X, y = development_rows(make_train(200))
    sample_x, sample_y = stratified_sample(X, y, 50)
    again_x, _ = stratified_sample(X, y, 50)
    assert len(sample_x) == len(sample_y) == 50
    assert sample_y.mean() == pytest.approx(y.mean(), abs=0.02)
    assert sample_x.equals(again_x)
    assert stratified_sample(X, y, 10_000)[0] is X
    with pytest.raises(ValueError):
        stratified_sample(X, y, 0)


def test_collect_runs_once_per_fold():
    X, y = development_rows(make_train())
    result = cross_validate_oof(
        DummyClassifier(strategy="prior"),
        X,
        y,
        collect=lambda model: {"prior": float(model.class_prior_[1])},
    )
    assert list(result.extras) == ["prior"]
    assert len(result.extras["prior"]) == 5
    assert cross_validate_oof(DummyClassifier(), X, y).extras == {}


def test_fold_ids_match_the_folds_of_the_cross_validation():
    from oc_p06_credit_scoring_mlops.evaluation import fold_ids

    X, y = development_rows(make_train())
    result = cross_validate_oof(DummyClassifier(strategy="prior"), X, y)
    assert (fold_ids(y) == result.folds).all()


def test_on_fold_gets_one_call_per_fold():
    X, y = development_rows(make_train())
    calls = []
    cross_validate_oof(
        DummyClassifier(strategy="prior"), X, y, on_fold=lambda *args: calls.append(args)
    )
    assert [call[:2] for call in calls] == [(n, 5) for n in range(1, 6)]
    assert all(0 <= call[3] <= 1 for call in calls)


def test_importance_is_read_once_per_fold_from_the_fitted_model():
    X, y = development_rows(make_train())
    seen = []

    def importance(model):
        seen.append(model)
        return pd.Series({"ROW_ID": 1.0, "AMOUNT": 3.0})

    result = cross_validate_oof(Spy(), X, y, importance=importance)
    assert len(result.importances) == 5
    assert len({id(model) for model in seen}) == 5
    assert cross_validate_oof(Spy(), X, y).importances == []


def test_mean_importance_averages_the_folds_and_sorts():
    folds = [
        pd.Series({"a": 1.0, "b": 3.0}),
        pd.Series({"a": 3.0, "b": 5.0, "c": 6.0}),
    ]
    result = mean_importance(folds)
    assert result.index.tolist() == ["b", "c", "a"]
    assert result.loc["b", "gain_mean"] == 4
    # A feature never used in a fold counts as zero gain there.
    assert result.loc["c", "gain_mean"] == 3
    assert result.loc["c", "folds_used"] == 1
    assert result["gain_share"].sum() == pytest.approx(1)


def test_mean_importance_needs_at_least_one_fold():
    with pytest.raises(ValueError, match="no importance"):
        mean_importance([])


def test_top_features_keep_the_best_ranked_in_the_column_order_of_x():
    X = pd.DataFrame({"a": [1], "b": [2], "c": [3], "d": [4]})
    ranking = pd.DataFrame({"gain_mean": [9, 7, 5]}, index=["c", "a", "d"])
    assert list(select_top_features(X, ranking, 2).columns) == ["a", "c"]
    assert list(select_top_features(X, ranking, 10).columns) == ["a", "c", "d"]


def test_top_features_reject_a_bad_count_and_an_unknown_feature():
    X = pd.DataFrame({"a": [1], "b": [2]})
    ranking = pd.DataFrame({"gain_mean": [2, 1]}, index=["a", "zzz"])
    with pytest.raises(ValueError, match="positive"):
        select_top_features(X, ranking, 0)
    with pytest.raises(ValueError, match="zzz"):
        select_top_features(X, ranking, 2)


def test_after_fold_gets_the_partial_predictions():
    X, y = development_rows(make_train())
    seen = []

    def after_fold(done, proba, folds):
        seen.append((done, int((folds >= 0).sum()), int((~np.isnan(proba)).sum())))

    cross_validate_oof(DummyClassifier(strategy="prior"), X, y, after_fold=after_fold)
    assert [item[0] for item in seen] == [1, 2, 3, 4, 5]
    assert all(scored == predicted for _, scored, predicted in seen)
    assert seen[0][1] < seen[-1][1] == len(y)


def test_after_fold_can_stop_the_run():
    X, y = development_rows(make_train())

    def after_fold(done, proba, folds):
        if done == 2:
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        cross_validate_oof(Spy(), X, y, after_fold=after_fold)


def test_the_fold_seed_changes_the_folds():
    X, y = development_rows(make_train())
    one = cross_validate_oof(DummyClassifier(), X, y, seed=1).folds
    two = cross_validate_oof(DummyClassifier(), X, y, seed=2).folds
    assert (one != two).any()


def test_holdout_rows_returns_only_the_flagged_rows():
    train = make_train()
    X, y = holdout_rows(train)
    development, _ = development_rows(train)
    assert len(X) == train["IS_HOLDOUT"].sum() == len(y)
    assert set(X["ROW_ID"]).isdisjoint(development["ROW_ID"])
    assert "TARGET" not in X and "IS_HOLDOUT" not in X


def test_holdout_rows_needs_the_flag():
    with pytest.raises(ValueError, match="IS_HOLDOUT"):
        holdout_rows(make_train().drop(columns="IS_HOLDOUT"))
