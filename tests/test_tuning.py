from functools import partial

import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops import tuning
from oc_p06_credit_scoring_mlops.comparison import fold_scores
from oc_p06_credit_scoring_mlops.models import EarlyStoppingLGBM
from oc_p06_credit_scoring_mlops.tracking import EXPERIMENT
from oc_p06_credit_scoring_mlops.tuning import (
    CONFIRM_SEED,
    REFERENCE,
    SEARCHED,
    Confirmed,
    build_parser,
    confirm,
    create_study,
    finished_count,
    main,
    make_objective,
    partial_cost,
    reference_params,
    reference_trial,
    select_adopted,
    selection_table,
    suggest_params,
    top_trials,
    trial_scores,
)

TAGS = {
    "model_family": "lightgbm",
    "feature_set": "features-v2-top200",
    "imbalance_handling": "none",
    "data_scope": "sample",
    "stage": "tuning",
}


@pytest.fixture(autouse=True)
def small_trees(monkeypatch):
    monkeypatch.setattr(
        tuning, "EarlyStoppingLGBM", partial(EarlyStoppingLGBM, n_estimators=40, patience=10)
    )


def make_data(n: int = 1000) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(n) < 0.2).astype(int))
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=n) + 1.0 * y,
            "noise": rng.normal(size=n),
            "KIND": pd.Categorical(np.where(y == 1, "a", rng.choice(["a", "b", "c"], n))),
        }
    )
    return X, y


def confirmed(costs, aucs, gap=0.1) -> Confirmed:
    return Confirmed(pd.DataFrame({"auc": aucs, "cost": costs}).rename_axis("fold"), gap)


BASE_COST = [0.50, 0.48, 0.52, 0.49, 0.51]
BASE_AUC = [0.78, 0.79, 0.77, 0.80, 0.78]


def shifted(cost_shift, auc_shift, gap=0.1, noise=(0.0, 0.002, -0.002, 0.001, -0.001)):
    costs = [c + cost_shift + n for c, n in zip(BASE_COST, noise, strict=True)]
    aucs = [a + auc_shift for a in BASE_AUC]
    return confirmed(costs, aucs, gap)


def test_suggested_params_stay_in_the_search_space():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(lambda trial: len(suggest_params(trial)) * 0.0, n_trials=30)
    assert all(set(t.params) == set(SEARCHED) for t in study.trials)
    assert all(16 <= t.params["num_leaves"] <= 128 for t in study.trials)
    assert all(isinstance(t.params["min_child_samples"], int) for t in study.trials)
    assert all(0.03 <= t.params["learning_rate"] <= 0.10 for t in study.trials)


def test_the_reference_params_are_inside_the_search_space():
    study = optuna.create_study()
    study.enqueue_trial(reference_params())
    study.optimize(lambda trial: len(suggest_params(trial)) * 0.0, n_trials=1)
    assert study.trials[0].params == reference_params()


def test_partial_cost_ignores_the_folds_not_scored_yet():
    X, y = make_data()
    rng = np.random.default_rng(1)
    proba = np.where(y == 1, rng.uniform(0.3, 1, len(y)), rng.uniform(0, 0.7, len(y)))
    folds = np.arange(len(y)) % 5
    full = fold_scores(y.to_numpy(), proba, folds)["cost"].mean()
    assert partial_cost(y, proba, folds) == pytest.approx(full)
    first_two = np.where(folds < 2, folds, -1)
    masked = np.where(folds < 2, proba, np.nan)
    expected = fold_scores(y.to_numpy()[folds < 2], proba[folds < 2], folds[folds < 2])["cost"]
    assert partial_cost(y, masked, first_two) == pytest.approx(expected.mean())


def test_partial_cost_needs_two_folds():
    y = np.tile([0, 0, 0, 1], 10)
    proba = np.where(y == 1, 0.9, 0.1)
    with pytest.raises(ValueError):
        partial_cost(y, proba, np.zeros(len(y), dtype=int))


def test_the_study_starts_with_the_reference_and_resumes_from_its_file(tmp_path):
    path = tmp_path / "tuning" / "study.db"
    study = create_study(path, "demo")
    assert path.exists()
    assert [t.state for t in study.trials] == [optuna.trial.TrialState.WAITING]
    assert study.trials[0].system_attrs["fixed_params"] == reference_params()
    assert len(create_study(path, "demo").trials) == 1


def test_the_objective_logs_one_nested_run_per_trial(tmp_path, uri):
    X, y = make_data()
    study = create_study(tmp_path / "study.db", "demo")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="parent") as parent:
        study.optimize(make_objective(X, y, "demo", TAGS), n_trials=2)
    first = study.trials[0]
    assert first.value == pytest.approx(np.mean(first.user_attrs["fold_cost"]))
    assert len(first.user_attrs["fold_auc"]) == 5
    assert {"roc_auc", "auc_gap", "cost_crossfit"} <= set(first.user_attrs)
    runs = mlflow.search_runs(
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'", output_format="pandas"
    )
    assert sorted(runs["tags.mlflow.runName"]) == ["demo__trial-000", "demo__trial-001"]
    assert (runs["tags.stage"] == "tuning").all()
    assert (runs["tags.trial_state"] == "complete").all()
    assert runs["metrics.accuracy"].notna().all()
    assert runs["metrics.business_cost"].notna().all()
    assert runs["metrics.auc_gap"].notna().all()
    assert runs["params.num_leaves"].notna().all()
    assert not mlflow.MlflowClient().search_logged_models([runs["experiment_id"][0]])


def test_a_pruned_trial_stops_after_the_second_fold(tmp_path, uri):
    X, y = make_data()
    study = optuna.create_study(
        storage=f"sqlite:///{tmp_path / 'p.db'}", pruner=optuna.pruners.ThresholdPruner(upper=-1)
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="parent"):
        study.optimize(make_objective(X, y, "demo", TAGS), n_trials=1)
    trial = study.trials[0]
    assert trial.state == optuna.trial.TrialState.PRUNED
    assert sorted(trial.intermediate_values) == [2]
    assert finished_count(study) == 1
    runs = mlflow.search_runs(output_format="pandas")
    assert "pruned" in set(runs["tags.trial_state"])


def completed_study(values, stale=0):
    """A study whose first completed trial is the reference, after `stale` trials left RUNNING."""
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(stale):
        study.enqueue_trial(reference_params())
        study.ask()
    study.enqueue_trial(reference_params())
    queue = iter(values)

    def objective(trial):
        suggest_params(trial)
        trial.set_user_attr("fold_cost", BASE_COST)
        trial.set_user_attr("fold_auc", BASE_AUC)
        return next(queue)

    study.optimize(objective, n_trials=len(values))
    return study


def test_top_trials_leave_the_reference_out_and_sort_by_cost():
    study = completed_study([0.40, 0.50, 0.45, 0.47, 0.49])
    assert [t.number for t in top_trials(study)] == [2, 3, 4]
    assert [t.number for t in top_trials(study, 1)] == [2]


def test_a_stale_first_trial_is_not_taken_for_the_reference():
    study = completed_study([0.50, 0.45, 0.48], stale=1)
    assert study.trials[0].state == optuna.trial.TrialState.RUNNING
    assert reference_trial(study).number == 1
    assert [t.number for t in top_trials(study)] == [2, 3]
    table = selection_table(study, top_trials(study))
    assert set(table["model"]) == {"trial-002", "trial-003"}


def test_the_study_queues_the_reference_again_when_its_trial_died(tmp_path):
    path = tmp_path / "study.db"
    study = create_study(path, "demo")
    study.ask()
    states = [t.state for t in create_study(path, "demo").trials]
    assert states == [optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING]
    assert len(create_study(path, "demo").trials) == 2


def test_trial_scores_and_the_selection_table():
    study = completed_study([0.5, 0.45])
    table = selection_table(study, top_trials(study))
    assert list(trial_scores(study.trials[0]).columns) == ["auc", "cost"]
    assert set(table["model"]) == {"trial-001"}
    assert set(table["measure"]) == {"auc", "cost"}


def test_selection_table_needs_a_completed_reference():
    study = optuna.create_study()
    study.enqueue_trial(reference_params())
    with pytest.raises(ValueError):
        selection_table(study, [])


def test_nothing_is_adopted_when_no_trial_beats_the_reference_within_one_error():
    candidates = {
        REFERENCE: shifted(0.0, 0.0),
        "trial-001": shifted(0.05, 0.01),
    }
    assert select_adopted(candidates) is None


def test_a_clear_win_is_adopted():
    candidates = {REFERENCE: shifted(0.0, 0.0), "trial-001": shifted(-0.05, 0.01)}
    assert select_adopted(candidates) == "trial-001"


def test_a_lower_auc_disqualifies_a_cheaper_trial():
    candidates = {
        REFERENCE: shifted(0.0, 0.0),
        "trial-001": shifted(-0.05, -0.01),
        "trial-002": shifted(-0.02, 0.005),
    }
    assert select_adopted(candidates) == "trial-002"


def test_the_smallest_gap_wins_among_trials_within_one_error():
    candidates = {
        REFERENCE: shifted(0.0, 0.0),
        "trial-001": shifted(-0.05, 0.01, gap=0.15),
        "trial-002": shifted(-0.049, 0.01, gap=0.05, noise=(0.01, -0.01, 0.01, -0.01, 0.0)),
        "trial-003": shifted(-0.01, 0.01, gap=0.01),
    }
    assert select_adopted(candidates) == "trial-002"


def test_a_cost_slightly_above_the_reference_is_accepted_within_one_error():
    noisy = (0.02, -0.02, 0.03, -0.03, 0.0)
    candidates = {REFERENCE: shifted(0.0, 0.0), "trial-001": shifted(0.004, 0.01, noise=noisy)}
    assert select_adopted(candidates) == "trial-001"


def test_confirmation_refits_every_candidate_on_the_other_folds(tmp_path, uri):
    X, y = make_data()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    candidates = {REFERENCE: reference_params(), "trial-001": reference_params()}
    with mlflow.start_run(run_name="parent") as parent:
        result = confirm(X, y, candidates, "demo", TAGS)
    assert list(result) == [REFERENCE, "trial-001"]
    assert len(result[REFERENCE].scores) == 5
    assert result[REFERENCE].auc_gap > 0
    runs = mlflow.search_runs(
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'", output_format="pandas"
    )
    assert sorted(runs["tags.mlflow.runName"]) == [
        "demo__confirm-reference",
        "demo__confirm-trial-001",
    ]
    assert (runs["params.confirm_seed"] == str(CONFIRM_SEED)).all()


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.n_trials, args.timeout, args.sample) == (60, 6000, None)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--n-trials", "0"])


def test_dry_run_reads_and_logs_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert main(["--dry-run"]) == 0
    assert not (tmp_path / "tuning").exists()


def test_a_full_study_refuses_to_start_on_a_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tuning, "git_state", lambda: ("abc1234", True))
    assert main(["--n-trials", "1"]) == 1
    assert not (tmp_path / "tuning").exists()
