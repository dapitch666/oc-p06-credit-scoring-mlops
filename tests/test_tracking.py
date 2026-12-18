import json
import time
import warnings

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from oc_p06_credit_scoring_mlops import tracking
from oc_p06_credit_scoring_mlops.tracking import (
    EXPERIMENT,
    REQUIRED_TAGS,
    assert_same_dataset,
    development_dataset,
    latest_clean_run_id,
    latest_runs,
    load_importance,
    load_oof_proba,
    log_run,
    run_model,
)

TAGS = dict.fromkeys(REQUIRED_TAGS, "x")
METRICS = {"business_cost": 0.5, "best_threshold": 0.4, "roc_auc": 0.7, "leak_suspected": False}


def test_log_run(uri):
    y = pd.Series([0, 1, 0, 1, 0, 0])
    proba = np.array([0.1, 0.8, 0.3, 0.45, 0.2, 0.5])
    run_id = log_run("demo", "A demo run.", TAGS, {"strategy": "prior"}, METRICS, y, proba, 7, uri)
    client = mlflow.MlflowClient(uri)
    run = client.get_run(run_id)
    assert client.get_experiment_by_name(EXPERIMENT) is not None
    assert run.info.run_name == "demo"
    assert run.data.metrics["business_cost"] == 0.5
    assert run.data.params["strategy"] == "prior"
    assert run.data.params["n_features"] == "7"
    assert run.data.tags["stage"] == "x"
    assert run.data.tags["mlflow.note.content"] == "A demo run."
    assert run.data.tags["leak_suspected"] == "false"
    artifacts = {item.path for item in client.list_artifacts(run_id)}
    assert artifacts == {"roc_curve_oof.png", "confusion_matrix_oof.png", "oof_proba.npy"}


def test_missing_tag(uri):
    tags = {key: value for key, value in TAGS.items() if key != "stage"}
    with pytest.raises(ValueError, match="stage"):
        log_run("demo", "d", tags, {}, METRICS, pd.Series([0, 1]), np.array([0.1, 0.9]), 1, uri)


def test_run_model_logs_extras_time_and_memory(uri):
    from sklearn.dummy import DummyClassifier

    from oc_p06_credit_scoring_mlops.tracking import run_model

    y = pd.Series([0, 0, 0, 0, 1] * 20)
    X = pd.DataFrame({"a": np.arange(100.0)})
    outcome = run_model(
        "demo",
        "A demo run.",
        TAGS,
        DummyClassifier(strategy="prior"),
        X,
        y,
        params={"strategy": "prior"},
        collect=lambda model: {"prior": float(model.class_prior_[1])},
        uri=uri,
    )
    run = mlflow.MlflowClient(uri).get_run(outcome.run_id)
    assert run.data.metrics["wall_time_s"] > 0
    assert run.data.metrics["peak_memory_gb"] > 0
    assert run.data.metrics["prior_mean"] == pytest.approx(0.2)
    assert run.data.params["prior_per_fold"] == "0.2,0.2,0.2,0.2,0.2"
    assert run.data.params["strategy"] == "prior"
    assert outcome.result.extras["prior"] == [0.2] * 5


class SlowDummy(DummyClassifier):
    def fit(self, X, y, sample_weight=None):
        time.sleep(0.3)
        return super().fit(X, y, sample_weight)


def small_data():
    return pd.DataFrame({"a": np.arange(100.0)}), pd.Series([0, 0, 0, 0, 1] * 20)


def test_run_duration_covers_the_cross_validation(uri):
    X, y = small_data()
    outcome = run_model("slow", "d", TAGS, SlowDummy(strategy="prior"), X, y, uri=uri)
    run = mlflow.MlflowClient(uri).get_run(outcome.run_id)
    fit_ms = run.data.metrics["fit_time_total_s"] * 1000
    assert fit_ms >= 1400
    assert run.info.end_time - run.info.start_time >= fit_ms
    assert run.data.metrics["fit_time_mean_s"] > 0.25


def test_run_model_logs_the_development_dataset(uri, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    X, y = small_data()
    source = tmp_path / "data" / "processed" / "train.parquet"
    source.parent.mkdir(parents=True)
    X.assign(TARGET=y).to_parquet(source)
    dataset = development_dataset(X, y, source)
    outcome = run_model(
        "demo", "d", TAGS, DummyClassifier(strategy="prior"), X, y, dataset=dataset, uri=uri
    )
    client = mlflow.MlflowClient(uri)
    (logged,) = client.get_run(outcome.run_id).inputs.dataset_inputs
    assert logged.dataset.name == "train.parquet"
    assert logged.dataset.digest == dataset.digest
    assert dataset.digest
    assert dataset.profile["num_rows"] == 100
    assert json.loads(logged.dataset.source) == {"uri": "data/processed/train.parquet"}
    assert str(tmp_path) not in logged.dataset.source
    assert {tag.value for tag in logged.tags} == {"development"}
    assert not [a for a in client.list_artifacts(outcome.run_id) if "parquet" in a.path]


def test_a_source_outside_the_repository_is_stored_by_name(tmp_path):
    X, y = small_data()
    source = tmp_path / "elsewhere" / "train.parquet"
    source.parent.mkdir()
    X.assign(TARGET=y).to_parquet(source)
    dataset = development_dataset(X, y, source)
    assert json.loads(dataset.source.to_json()) == {"uri": "train.parquet"}


def test_a_failing_fit_closes_the_run_as_failed(uri):
    class Broken(DummyClassifier):
        def fit(self, X, y, sample_weight=None):
            raise RuntimeError("boom")

    X, y = small_data()
    with pytest.raises(RuntimeError):
        run_model("broken", "d", TAGS, Broken(), X, y, uri=uri)
    client = mlflow.MlflowClient(uri)
    (run,) = client.search_runs([client.get_experiment_by_name(EXPERIMENT).experiment_id])
    assert run.info.status == "FAILED"
    assert run.data.tags["stage"] == "x"


def test_run_model_checks_the_tags_before_opening_a_run(uri):
    X, y = small_data()
    tags = {key: value for key, value in TAGS.items() if key != "stage"}
    with pytest.raises(ValueError, match="stage"):
        run_model("demo", "d", tags, DummyClassifier(), X, y, uri=uri)
    assert mlflow.MlflowClient(uri).get_experiment_by_name(EXPERIMENT) is None


def run_demo(uri, name="demo", stage="x", digest_source=None, X=None, y=None, dirty="false"):
    X, y = small_data() if X is None else (X, y)
    tags = {**TAGS, "stage": stage, "data_scope": "full", "git_dirty": dirty}
    dataset = development_dataset(X, y, digest_source) if digest_source else None
    return run_model(
        name, "d", tags, DummyClassifier(strategy="prior"), X, y, dataset=dataset, uri=uri
    )


def test_oof_probabilities_round_trip(uri):
    outcome = run_demo(uri)
    loaded = load_oof_proba(outcome.run_id, uri)
    assert loaded.dtype == np.float32
    assert loaded == pytest.approx(outcome.result.proba, abs=1e-6)


def test_latest_runs_keeps_the_newest_run_of_each_name(uri):
    first = run_demo(uri, "a", "baseline")
    second = run_demo(uri, "a", "baseline")
    run_demo(uri, "b", "reference")
    run_demo(uri, "c", "tuning")
    runs = latest_runs(["reference", "baseline"], uri=uri)
    assert sorted(runs.index) == ["a", "b"]
    assert runs.loc["a", "run_id"] == second.run_id != first.run_id
    assert "metrics.business_cost" in runs.columns


def test_latest_runs_errors(uri):
    with pytest.raises(ValueError, match="not found"):
        latest_runs(["baseline"], uri=uri)
    run_demo(uri)
    with pytest.raises(ValueError, match="no finished sample run"):
        latest_runs(["x"], data_scope="sample", uri=uri)


def test_latest_runs_rejects_a_dirty_run(uri):
    run_demo(uri, "a", "baseline")
    run_demo(uri, "b", "baseline", dirty="true")
    run_demo(uri, "c", "tuning", dirty="true")
    with pytest.raises(ValueError, match=r"clean git tree.*\['b'\]"):
        latest_runs(["baseline"], uri=uri)
    run_demo(uri, "b", "baseline")
    assert sorted(latest_runs(["baseline"], uri=uri).index) == ["a", "b"]


def test_latest_runs_rejects_a_run_without_the_tag(uri):
    log_run(
        "old",
        "d",
        {**TAGS, "stage": "baseline", "data_scope": "full"},
        {},
        METRICS,
        pd.Series([0, 1]),
        np.array([0.1, 0.9]),
        1,
        uri,
    )
    with pytest.raises(ValueError, match="clean git tree"):
        latest_runs(["baseline"], uri=uri)


def test_assert_same_dataset(uri, tmp_path):
    X, y = small_data()
    source = tmp_path / "train.parquet"
    X.assign(TARGET=y).to_parquet(source)
    outcome = run_demo(uri, digest_source=source, X=X, y=y)
    digest = development_dataset(X, y, source).digest
    assert_same_dataset(outcome.run_id, digest, uri)
    with pytest.raises(ValueError, match="not"):
        assert_same_dataset(outcome.run_id, "0000", uri)
    with pytest.raises(ValueError, match="no logged dataset"):
        assert_same_dataset(run_demo(uri).run_id, digest, uri)


def test_on_fold_is_reported_by_run_model(uri):
    X, y = small_data()
    calls = []
    run_model(
        "demo",
        "d",
        TAGS,
        DummyClassifier(strategy="prior"),
        X,
        y,
        uri=uri,
        on_fold=lambda *args: calls.append(args),
    )
    assert [call[0] for call in calls] == [1, 2, 3, 4, 5]
    assert all(call[1] == 5 and call[2] >= 0 for call in calls)


def test_latest_clean_run_and_its_importance(uri):
    y = pd.Series([0, 0, 0, 0, 1] * 20)
    X = pd.DataFrame({"a": np.arange(100.0)})

    def run(dirty, gain):
        tags = {**TAGS, "data_scope": "full", "git_dirty": dirty}
        return run_model(
            "demo",
            "d",
            tags,
            DummyClassifier(),
            X,
            y,
            uri=uri,
            importance=lambda model: pd.Series({"a": gain}),
        ).run_id

    clean = run("false", 2.0)
    run("true", 5.0)
    assert latest_clean_run_id("demo", uri=uri) == clean
    table = load_importance(clean, uri)
    assert table.index.tolist() == ["a"]
    assert table.loc["a", "gain_mean"] == 2


def test_no_clean_run_raises(uri):
    log_run(
        "demo",
        "d",
        {**TAGS, "data_scope": "full", "git_dirty": "true"},
        {},
        METRICS,
        pd.Series([0, 1]),
        np.array([0.1, 0.9]),
        1,
        uri,
    )
    with pytest.raises(ValueError, match="clean git tree"):
        latest_clean_run_id("demo", uri=uri)
    with pytest.raises(ValueError, match="clean git tree"):
        latest_clean_run_id("other", uri=uri)


def test_the_development_dataset_source_raises_no_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    X, y = small_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = development_dataset(X, y, tmp_path / "data" / "train.parquet")
    assert dataset.source.to_dict() == {"uri": "data/train.parquet"}


def test_quiet_library_warnings_hides_only_the_known_ones():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tracking.quiet_library_warnings()
        for text, category, module in (
            (
                "Hint: Inferred schema contains integer column(s).",
                UserWarning,
                "mlflow.types.utils",
            ),
            ("Operation with range is deprecated.", Warning, "mlflow.models.utils"),
            ("Hint: Inferred schema contains integer column(s).", UserWarning, "elsewhere"),
            ("Another hint.", UserWarning, "mlflow.types.utils"),
        ):
            warnings.warn_explicit(text, category, "file.py", 1, module=module)
    assert [str(item.message) for item in caught] == [
        "Hint: Inferred schema contains integer column(s).",
        "Another hint.",
    ]
