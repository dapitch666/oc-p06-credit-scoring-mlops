import subprocess

import mlflow
import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops import train
from oc_p06_credit_scoring_mlops.train import (
    GROUPS,
    REGISTRY,
    build_parser,
    git_state,
    main,
    resolve_models,
    run_name,
)


def test_parser_defaults_and_options():
    args = build_parser().parse_args(["lightgbm", "--sample", "500", "--stage", "tuning"])
    assert args.models == ["lightgbm"]
    assert args.sample == 500
    assert args.stage == "tuning"
    assert not args.dry_run
    assert build_parser().parse_args([]).models == []


@pytest.mark.parametrize("argv", [["--sample", "0"], ["--sample", "x"], ["--stage", " "]])
def test_parser_rejects_bad_values(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["dummy-prior", *argv])


def test_no_argument_prints_the_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out


def test_unknown_model_exits_with_the_valid_names(capsys):
    with pytest.raises(SystemExit):
        main(["nope"])
    assert "lightgbm-balanced" in capsys.readouterr().err


def test_registry_is_consistent():
    assert list(REGISTRY) == list(dict.fromkeys(REGISTRY))
    assert set(GROUPS["all"]) == set(REGISTRY)
    assert set(GROUPS["comparison"]) <= set(REGISTRY)
    assert len(GROUPS["comparison"]) == 6
    for name, config in REGISTRY.items():
        assert config.name == name
        assert config.stage in {"reference", "baseline", "comparison"}
        assert hasattr(config.build(), "fit")
        assert dict(config.params) == dict(REGISTRY[name].params)
    assert REGISTRY["logreg-C0.1-balanced"].params["class_weight"] == "balanced"
    assert REGISTRY["lightgbm"].params["class_weight"] is None
    assert REGISTRY["business-rule"].threshold == 0.5
    assert REGISTRY["lightgbm"].threshold is None


def test_resolve_models_expands_groups_without_repeats():
    names = [c.name for c in resolve_models(["references", "dummy-prior", "lightgbm"])]
    assert names == ["dummy-prior", "business-rule", "lightgbm"]
    assert len(resolve_models(["all"])) == 10
    with pytest.raises(ValueError, match="unknown"):
        resolve_models(["nope"])


def test_run_name_marks_samples():
    assert run_name("lightgbm") == "lightgbm__all-features"
    assert run_name("lightgbm", 500) == "lightgbm-sample__all-features"


def test_run_name_marks_the_feature_set():
    assert run_name("lightgbm", features="v2") == "lightgbm__features-v2"
    assert run_name("lightgbm", 500, "v2") == "lightgbm-sample__features-v2"
    with pytest.raises(KeyError):
        run_name("lightgbm", features="v3")


def test_features_option_defaults_to_v1_and_rejects_unknown_sets():
    assert build_parser().parse_args(["lightgbm"]).features == "v1"
    assert build_parser().parse_args(["lightgbm", "--features", "v2"]).features == "v2"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["lightgbm", "--features", "v3"])


def test_top_n_names_the_run_and_the_feature_tag():
    assert run_name("lightgbm", features="v2", top_n=50) == "lightgbm__features-v2-top50"
    assert run_name("lightgbm", 300, "v2", 100) == "lightgbm-sample__features-v2-top100"
    assert build_parser().parse_args(["lightgbm", "--top-n", "50"]).top_n == 50
    assert build_parser().parse_args(["lightgbm"]).top_n is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["lightgbm", "--top-n", "0"])


def test_every_new_model_logs_its_thread_count():
    for name in ("random-forest", "hist-gradient-boosting", "xgboost", "catboost", "lightgbm"):
        assert REGISTRY[name].params["threads"] >= 1
    assert REGISTRY["random-forest"].params["threads"] == train.THREADS
    assert REGISTRY["catboost"].build().named_steps["model"].thread_count == train.THREADS
    assert REGISTRY["xgboost"].build().named_steps["model"].n_jobs == train.THREADS
    assert REGISTRY["random-forest"].build().named_steps["model"].n_jobs == train.THREADS


def git(folder, *args):
    subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True)


def test_git_state_clean_dirty_and_unknown(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("a")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "first")
    commit, dirty = git_state(repo)
    assert commit and dirty is False
    (repo / "a.txt").write_text("b")
    assert git_state(repo) == (commit, True)
    outside = tmp_path / "plain"
    outside.mkdir()
    assert git_state(outside) == ("unknown", None)


def synthetic_train(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    target = (np.arange(n) % 5 == 0).astype("int8")
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": target,
            "IS_HOLDOUT": np.arange(n) % 10 == 1,
            "EXT_SOURCE_MEAN": rng.random(n) - 0.2 * target,
            "INSTAL_RECENT_LATE_SHARE": np.where(rng.random(n) < 0.3, 0.5, np.nan),
            "POS_RECENT_LATE_SHARE": np.where(rng.random(n) < 0.1, 0.5, np.nan),
            "BUREAU_ACTIVE_CREDIT_DAY_OVERDUE_MAX": np.where(rng.random(n) < 0.1, 5.0, np.nan),
            "AMOUNT": rng.normal(size=n) + target,
            "KIND": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        }
    )


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    synthetic_train().to_parquet(processed / "train.parquet")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))


def test_dry_run_reads_and_logs_nothing(uri, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "missing"))
    assert main(["references", "--dry-run", "--tracking-uri", uri]) == 0
    out = capsys.readouterr().out
    assert "dummy-prior__all-features" in out
    assert "dry run" in out
    assert mlflow.MlflowClient(uri).get_experiment_by_name("credit-scoring") is None


def test_end_to_end_on_a_sample(uri, data_dir, capsys):
    code = main(["all", "--sample", "300", "--tracking-uri", uri])
    assert code == 0
    out = capsys.readouterr().out
    assert "[10/10] catboost-sample__all-features" in out
    assert "fold 5/5" in out
    client = mlflow.MlflowClient(uri)
    experiment = client.get_experiment_by_name("credit-scoring")
    runs = {r.info.run_name: r for r in client.search_runs([experiment.experiment_id])}
    assert set(runs) == {run_name(n, 300) for n in REGISTRY}
    commit, dirty = git_state()
    for run in runs.values():
        assert run.info.status == "FINISHED"
        assert run.data.tags["data_scope"] == "sample"
        assert run.data.tags["git_commit"] == commit
        assert run.data.tags["git_dirty"] == str(dirty).lower()
        assert run.data.params["n_rows"] == "300"
        (logged,) = run.inputs.dataset_inputs
        assert logged.dataset.name == "train.parquet-sample-300"
    assert runs["dummy-prior-sample__all-features"].data.tags["stage"] == "reference"
    assert runs["lightgbm-sample__all-features"].data.tags["stage"] == "baseline"
    assert "n_trees_per_fold" in runs["lightgbm-sample__all-features"].data.params
    assert "n_iter_per_fold" in runs["logreg-C0.1-sample__all-features"].data.params
    assert (
        "score_threshold_clean_all_rows" in runs["business-rule-sample__all-features"].data.params
    )


def test_v2_reads_its_own_file_and_names_the_run(uri, data_dir, tmp_path, capsys):
    processed = tmp_path / "data" / "processed"
    synthetic_train().assign(NEW_FEATURE=1.0).to_parquet(processed / "train_v2.parquet")
    (processed / "train.parquet").unlink()
    args = ["lightgbm", "--features", "v2", "--stage", "features", "--sample", "300"]
    assert main([*args, "--tracking-uri", uri]) == 0
    client = mlflow.MlflowClient(uri)
    (run,) = client.search_runs([client.get_experiment_by_name("credit-scoring").experiment_id])
    assert run.info.run_name == "lightgbm-sample__features-v2"
    assert run.data.tags["feature_set"] == "features-v2"
    assert run.data.tags["stage"] == "features"
    (logged,) = run.inputs.dataset_inputs
    assert logged.dataset.name == "train_v2.parquet-sample-300"
    assert int(run.data.params["n_features"]) == len(synthetic_train().columns) - 3 + 1


def test_only_lightgbm_runs_log_the_gain_per_feature(uri, data_dir):
    main(["lightgbm", "logreg-C0.1", "--sample", "300", "--tracking-uri", uri])
    client = mlflow.MlflowClient(uri)
    runs = {
        r.info.run_name: r
        for r in client.search_runs([client.get_experiment_by_name("credit-scoring").experiment_id])
    }
    lightgbm = {
        a.path for a in client.list_artifacts(runs["lightgbm-sample__all-features"].info.run_id)
    }
    logreg = {
        a.path for a in client.list_artifacts(runs["logreg-C0.1-sample__all-features"].info.run_id)
    }
    assert "feature_importance_gain.csv" in lightgbm
    assert "feature_importance_gain.csv" not in logreg


def test_top_n_accepts_models_without_a_gain(uri, data_dir, monkeypatch):
    ranking = pd.DataFrame({"gain_mean": [3.0, 2.0]}, index=["AMOUNT", "KIND"])
    monkeypatch.setattr(train, "ranking_for", lambda features, uri=None: ("rank123", ranking))
    args = ["xgboost", "--top-n", "2", "--stage", "comparison", "--sample", "300"]
    assert main([*args, "--tracking-uri", uri]) == 0
    client = mlflow.MlflowClient(uri)
    (run,) = client.search_runs([client.get_experiment_by_name("credit-scoring").experiment_id])
    assert run.data.params["n_features"] == "2"
    assert run.data.params["threads"] == str(train.THREADS)


def test_top_n_keeps_the_ranked_features_and_logs_the_ranking_run(uri, data_dir, monkeypatch):
    ranking = pd.DataFrame({"gain_mean": [3.0, 2.0, 1.0]}, index=["AMOUNT", "KIND", "NOPE"])
    monkeypatch.setattr(train, "ranking_for", lambda features, uri=None: ("rank123", ranking))
    with pytest.raises(ValueError, match="NOPE"):
        main(["lightgbm", "--top-n", "3", "--sample", "300", "--tracking-uri", uri])
    args = ["lightgbm", "--top-n", "2", "--stage", "selection", "--sample", "300"]
    assert main([*args, "--tracking-uri", uri]) == 0
    client = mlflow.MlflowClient(uri)
    (run,) = client.search_runs([client.get_experiment_by_name("credit-scoring").experiment_id])
    assert run.info.run_name == "lightgbm-sample__all-features-top2"
    assert run.data.tags["feature_set"] == "all-features-top2"
    assert run.data.params["n_features"] == "2"
    assert run.data.params["ranking_run_id"] == "rank123"
    assert run.data.params["top_n"] == "2"
    (logged,) = run.inputs.dataset_inputs
    assert logged.dataset.name == "train.parquet-top2-sample-300"


def test_stage_override_and_dirty_warning(uri, data_dir, capsys, monkeypatch):
    monkeypatch.setattr(train, "git_state", lambda: ("abc1234", True))
    main(["dummy-prior", "--stage", "tuning", "--sample", "300", "--tracking-uri", uri])
    assert "uncommitted" in capsys.readouterr().out
    client = mlflow.MlflowClient(uri)
    (run,) = client.search_runs([client.get_experiment_by_name("credit-scoring").experiment_id])
    assert run.data.tags["stage"] == "tuning"
    assert run.data.tags["git_commit"] == "abc1234"
    assert run.data.tags["git_dirty"] == "true"


def test_iteration_limit_hits():
    from oc_p06_credit_scoring_mlops.train import iteration_limit_hits

    assert iteration_limit_hits({"n_iter": [300.0, 120.0, 300.0]}, 300) == 2
    assert iteration_limit_hits({"n_iter": [100.0]}, 300) == 0
    assert iteration_limit_hits({"n_trees": [300.0]}, 300) == 0
    assert iteration_limit_hits({"n_iter": [300.0]}, None) == 0
