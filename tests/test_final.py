import json
from functools import partial

import mlflow
import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops import final, tuning
from oc_p06_credit_scoring_mlops.final import (
    MODEL_NAME,
    TUNING_RUN,
    Adopted,
    adopted_cost,
    config_key,
    holdout_commits,
    holdout_scores,
    main,
    read_adopted,
)
from oc_p06_credit_scoring_mlops.models import EarlyStoppingLGBM
from oc_p06_credit_scoring_mlops.tracking import EXPERIMENT, IMPORTANCE_ARTIFACT

PARAMS = {
    "learning_rate": 0.1,
    "num_leaves": 4,
    "min_child_samples": 5,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "reg_alpha": 0.01,
    "reg_lambda": 1.0,
    "min_split_gain": 0.0,
}


@pytest.fixture(autouse=True)
def small_trees(monkeypatch):
    monkeypatch.setattr(
        tuning, "EarlyStoppingLGBM", partial(EarlyStoppingLGBM, n_estimators=30, patience=10)
    )


def make_train(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    target = (rng.random(n) < 0.2).astype(int)
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": target,
            "IS_HOLDOUT": np.arange(n) % 5 == 0,
            "SIGNAL": rng.normal(size=n) + target,
            "NOISE": rng.normal(size=n),
            "KIND": pd.Categorical(np.where(target == 1, "a", rng.choice(["a", "b"], n))),
        }
    )


def make_tuning_run(uri: str, tags: dict[str, str] | None = None) -> str:
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="ranking") as ranking:
        ranking_table = "feature,gain_mean\nSIGNAL,3\nNOISE,2\nKIND,1\n"
        mlflow.log_text(ranking_table, IMPORTANCE_ARTIFACT)
    base = {
        "data_scope": "full",
        "git_dirty": "false",
        "adopted": "trial-032",
        "adopted_params": json.dumps(PARAMS),
    }
    with mlflow.start_run(run_name=TUNING_RUN, tags={**base, **(tags or {})}) as parent:
        mlflow.log_params({"top_n": 200, "ranking_run_id": ranking.info.run_id})
        with mlflow.start_run(run_name=f"{TUNING_RUN}__trial-032", nested=True):
            mlflow.log_metric("cost_crossfit", 0.5)
    return parent.info.run_id


@pytest.fixture
def workspace(uri, tmp_path, monkeypatch):
    folder = tmp_path / "processed"
    folder.mkdir()
    make_train().to_parquet(folder / "train_v2.parquet")
    monkeypatch.setattr(final, "processed_dir", lambda: folder)
    monkeypatch.setattr(final, "git_state", lambda cwd=None: ("abc1234", False))
    monkeypatch.setattr(final, "assert_same_dataset", lambda *args, **kwargs: None)
    make_tuning_run(uri)
    return uri


def final_runs(uri: str):
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(
        [mlflow.get_experiment_by_name(EXPERIMENT).experiment_id],
        filter_string="tags.stage = 'final'",
    )
    return runs


def test_read_adopted_reads_the_tags(uri):
    run_id = make_tuning_run(uri)
    adopted = read_adopted(uri)
    assert adopted.run_id == run_id
    assert adopted.label == "trial-032"
    assert adopted.params == PARAMS
    assert adopted.top_n == 200


def test_read_adopted_needs_the_adopted_params_tag(uri):
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(
        run_name=TUNING_RUN, tags={"data_scope": "full", "git_dirty": "false", "adopted": "x"}
    ):
        mlflow.log_params({"top_n": 200, "ranking_run_id": "r"})
    with pytest.raises(ValueError, match="adopted_params"):
        read_adopted(uri)


def test_read_adopted_ignores_a_dirty_tuning_run(uri):
    make_tuning_run(uri, {"git_dirty": "true"})
    with pytest.raises(ValueError, match="clean git tree"):
        read_adopted(uri)


def test_config_key_is_stable_and_follows_the_configuration():
    base = Adopted("run", "trial-001", {"a": 1.0}, 200, "rank")
    assert config_key(base) == config_key(Adopted("run", "trial-001", {"a": 1.0}, 200, "rank"))
    assert config_key(base) != config_key(Adopted("run", "trial-001", {"a": 2.0}, 200, "rank"))
    assert config_key(base) != config_key(Adopted("run", "trial-001", {"a": 1.0}, 100, "rank"))
    assert config_key(base) != config_key(Adopted("other", "trial-001", {"a": 1.0}, 200, "rank"))


def test_holdout_scores_counts_and_cost():
    y = [1, 1, 0, 0, 0, 0]
    proba = [0.9, 0.1, 0.8, 0.2, 0.1, 0.1]
    scores = holdout_scores(y, proba, 0.5)
    assert (scores["true_positives"], scores["false_negatives"]) == (1, 1)
    assert (scores["false_positives"], scores["true_negatives"]) == (1, 3)
    assert scores["business_cost"] == pytest.approx((10 * 1 + 1) / 6)
    assert scores["accuracy"] == pytest.approx(4 / 6)
    assert scores["recall"] == 0.5


def test_holdout_commits_is_empty_before_any_run(uri):
    assert holdout_commits("nothing", uri) == []


def test_dry_run_logs_nothing(workspace, capsys):
    before = len(mlflow.search_runs([mlflow.get_experiment_by_name(EXPERIMENT).experiment_id]))
    assert main(["--dry-run", "--tracking-uri", workspace]) == 0
    after = len(mlflow.search_runs([mlflow.get_experiment_by_name(EXPERIMENT).experiment_id]))
    assert before == after
    assert "dry run" in capsys.readouterr().out


def test_main_scores_the_holdout_and_registers_the_champion(workspace):
    assert main(["--tracking-uri", workspace]) == 0
    runs = final_runs(workspace)
    assert len(runs) == 1
    run = runs.iloc[0]
    assert run["tags.holdout_scored"] == "true"
    assert run["tags.data_scope"] == "full"
    for name in ("business_cost", "roc_auc", "accuracy", "recall", "precision"):
        assert not np.isnan(run[f"metrics.holdout_{name}"])
        assert not np.isnan(run[f"metrics.cv_{name}"])
    assert run["metrics.reproduction_gap"] >= 0
    threshold = float(run["params.threshold"])
    client = mlflow.MlflowClient(workspace)
    version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    assert float(version.tags["threshold"]) == pytest.approx(threshold, abs=1e-6)
    served = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    frame = final.serving_types(make_train().drop(columns=["SK_ID_CURR", "TARGET", "IS_HOLDOUT"]))
    out = served.predict(frame.head(10))
    assert list(out.columns) == ["probability", "decision"]
    assert (out["decision"] == (out["probability"] >= threshold)).all()


def test_main_refuses_a_second_holdout_score(workspace, capsys):
    assert main(["--tracking-uri", workspace]) == 0
    assert main(["--tracking-uri", workspace]) == 1
    message = capsys.readouterr().out
    assert "refusing to score the holdout again" in message
    assert "abc1234" in message
    assert len(final_runs(workspace)) == 1


def test_force_holdout_scores_again_and_moves_the_alias(workspace):
    assert main(["--tracking-uri", workspace]) == 0
    assert main(["--force-holdout", "--tracking-uri", workspace]) == 0
    runs = final_runs(workspace)
    assert len(runs) == 2
    assert (runs["tags.holdout_forced"] == "true").sum() == 1
    version = mlflow.MlflowClient(workspace).get_model_version_by_alias(MODEL_NAME, "champion")
    assert int(version.version) == 2


def test_a_deleted_run_still_holds_the_holdout(workspace, capsys):
    assert main(["--tracking-uri", workspace]) == 0
    mlflow.MlflowClient(workspace).delete_run(final_runs(workspace).iloc[0]["run_id"])
    assert final_runs(workspace).empty
    assert main(["--tracking-uri", workspace]) == 1
    assert "refusing to score the holdout again" in capsys.readouterr().out


def test_adopted_cost_reads_the_trial_of_the_adopted_run(uri):
    make_tuning_run(uri)
    adopted = read_adopted(uri)
    assert adopted_cost(adopted, uri) == 0.5
    stray = Adopted("other-run", adopted.label, adopted.params, 200, "rank")
    assert adopted_cost(stray, uri) is None


def test_main_refuses_a_dirty_tree(workspace, monkeypatch):
    monkeypatch.setattr(final, "git_state", lambda cwd=None: ("abc1234", True))
    assert main(["--tracking-uri", workspace]) == 1
    assert final_runs(workspace).empty


def test_sample_skips_the_holdout_and_the_registration(workspace, monkeypatch):
    monkeypatch.setattr(final, "git_state", lambda cwd=None: ("abc1234", True))
    assert main(["--sample", "400", "--tracking-uri", workspace]) == 0
    run = final_runs(workspace).iloc[0]
    assert run["tags.data_scope"] == "sample"
    assert "tags.holdout_scored" not in run or pd.isna(run["tags.holdout_scored"])
    assert "metrics.holdout_business_cost" not in run or pd.isna(
        run["metrics.holdout_business_cost"]
    )
    assert mlflow.MlflowClient(workspace).search_registered_models() == []
    assert holdout_commits(config_key(read_adopted(workspace)), workspace) == []


def test_main_stops_when_the_tuning_run_is_missing(uri, capsys):
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    assert main(["--tracking-uri", uri]) == 1
    assert "cannot read the adopted configuration" in capsys.readouterr().out
