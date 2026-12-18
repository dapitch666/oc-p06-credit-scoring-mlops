"""Optuna search on LightGBM: uv run python -m oc_p06_credit_scoring_mlops.tuning."""

import argparse
import gc
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
from optuna.trial import FrozenTrial, TrialState

from oc_p06_credit_scoring_mlops.comparison import fold_scores, paired_difference
from oc_p06_credit_scoring_mlops.config import SEED, processed_dir, tracking_uri, tuning_dir
from oc_p06_credit_scoring_mlops.evaluation import (
    N_SPLITS,
    OofResult,
    cross_validate_oof,
    development_rows,
    select_top_features,
    stratified_sample,
    summarize,
)
from oc_p06_credit_scoring_mlops.models import EarlyStoppingLGBM
from oc_p06_credit_scoring_mlops.preprocessing import build_pipeline
from oc_p06_credit_scoring_mlops.tracking import (
    EXPERIMENT,
    assert_same_dataset,
    development_dataset,
    latest_clean_run_id,
    quiet_library_warnings,
)
from oc_p06_credit_scoring_mlops.train import (
    FEATURE_SETS,
    feature_tag,
    git_state,
    n_trees,
    ranking_for,
    run_name,
)

FEATURES = "v2"
TOP_N = 200
STAGE = "tuning"
DEFAULT_TRIALS = 60
DEFAULT_TIMEOUT = 6000
REFERENCE = "reference"
# The confirmation folds are a second split of the same development rows.
CONFIRM_SEED = SEED + 1
N_CONFIRMED = 3
# No pruning before ten trials, and none before the second fold is scored.
STARTUP_TRIALS = 10
PRUNE_WARMUP_STEPS = 1
FIXED = {"subsample_freq": 1}
SEARCHED = (
    "learning_rate",
    "num_leaves",
    "min_child_samples",
    "colsample_bytree",
    "subsample",
    "reg_alpha",
    "reg_lambda",
    "min_split_gain",
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Confirmed:
    """A configuration refitted on the confirmation folds."""

    scores: pd.DataFrame
    auc_gap: float


def suggest_params(trial: optuna.Trial) -> dict[str, float | int]:
    """Draw the searched LightGBM parameters of one trial."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.10, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.2),
    }


def reference_params() -> dict[str, float | int]:
    """Return the searched parameters of the current LightGBM run, the first trial of a study."""
    defaults = EarlyStoppingLGBM().get_params()
    return {name: defaults[name] for name in SEARCHED}


def build_estimator(params: Mapping[str, float | int]) -> object:
    """Return the LightGBM pipeline of a trial, with early stopping on an inner split."""
    return build_pipeline(EarlyStoppingLGBM(**params, **FIXED), categorical="native")


def partial_cost(y: object, proba: object, folds: object) -> float:
    """Return the cross-fitted cost over the folds scored so far, NaN rows being unscored."""
    true, scores, fold = np.asarray(y), np.asarray(proba, dtype=float), np.asarray(folds)
    scored = fold >= 0
    return float(fold_scores(true[scored], scores[scored], fold[scored])["cost"].mean())


def create_study(path: Path, name: str) -> optuna.Study:
    """Open or create the study stored in a SQLite file, with the reference as its first trial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name,
        storage=f"sqlite:///{path}",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=STARTUP_TRIALS, n_warmup_steps=PRUNE_WARMUP_STEPS
        ),
        direction="minimize",
        load_if_exists=True,
    )
    usable = (TrialState.COMPLETE, TrialState.WAITING)
    # A trial left RUNNING by a dead process never finishes, so the reference is queued again.
    if not any(t.state in usable and _is_reference(t) for t in study.trials):
        study.enqueue_trial(reference_params())
    return study


def _is_reference(trial: FrozenTrial) -> bool:
    # A queued trial holds its values as fixed params until it runs.
    return (trial.params or trial.system_attrs.get("fixed_params")) == reference_params()


def reference_trial(study: optuna.Study) -> FrozenTrial | None:
    """Return the first completed trial that ran the reference parameters, if there is one."""
    return next(
        (t for t in study.trials if t.state == TrialState.COMPLETE and _is_reference(t)), None
    )


def finished_count(study: optuna.Study) -> int:
    """Count the trials that ran to the end or were pruned."""
    return sum(t.state in (TrialState.COMPLETE, TrialState.PRUNED) for t in study.trials)


def _pruning_hook(
    trial: optuna.Trial, y: np.ndarray
) -> Callable[[int, np.ndarray, np.ndarray], None]:
    def hook(done: int, proba: np.ndarray, folds: np.ndarray) -> None:
        if done < 2 or done == N_SPLITS:
            return
        trial.report(partial_cost(y, proba, folds), done)
        if trial.should_prune():
            raise optuna.TrialPruned

    return hook


def _fold_metrics(scores: pd.DataFrame) -> dict[str, float]:
    return {f"fold_{n}_{m}": float(scores.loc[n, m]) for n in scores.index for m in scores.columns}


def _scored_metrics(
    y: pd.Series, result: OofResult, scores: pd.DataFrame
) -> tuple[dict[str, float], float]:
    metrics = summarize(y, result)
    logged = {key: float(value) for key, value in metrics.items() if key != "leak_suspected"}
    logged["auc_gap"] = logged["train_auc"] - logged["validation_auc"]
    logged["n_trees_mean"] = float(np.mean(result.extras["n_trees"]))
    return {**logged, **_fold_metrics(scores)}, float(scores["cost"].mean())


def make_objective(
    X: pd.DataFrame, y: pd.Series, stem: str, tags: Mapping[str, str]
) -> Callable[[optuna.Trial], float]:
    """Return the objective: the mean cross-fitted cost of a trial, logged as a nested run."""
    true = y.to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        pruned = False
        with mlflow.start_run(
            run_name=f"{stem}__trial-{trial.number:03d}",
            nested=True,
            tags={
                **tags,
                "trial_number": str(trial.number),
                "mlflow.note.content": "LightGBM trial of the Optuna search, five folds.",
            },
        ):
            mlflow.log_params({**params, **FIXED})
            start = time.perf_counter()
            try:
                result = cross_validate_oof(
                    build_estimator(params),
                    X,
                    y,
                    collect=n_trees,
                    after_fold=_pruning_hook(trial, true),
                )
            except optuna.TrialPruned:
                pruned = True
                mlflow.set_tag("trial_state", "pruned")
            else:
                scores = fold_scores(true, result.proba, result.folds)
                metrics, cost = _scored_metrics(y, result, scores)
                metrics["wall_time_s"] = time.perf_counter() - start
                mlflow.log_metrics(metrics)
                mlflow.set_tag("trial_state", "complete")
                trial.set_user_attr("fold_cost", scores["cost"].tolist())
                trial.set_user_attr("fold_auc", scores["auc"].tolist())
                for key in ("cost_crossfit", "roc_auc", "auc_gap", "fit_time_mean_s"):
                    trial.set_user_attr(key, metrics[key])
        gc.collect()
        if pruned:
            raise optuna.TrialPruned
        return cost

    return objective


def trial_scores(trial: FrozenTrial) -> pd.DataFrame:
    """Return the fold scores stored by a completed trial, in the layout of fold_scores."""
    table = pd.DataFrame(
        {"auc": trial.user_attrs["fold_auc"], "cost": trial.user_attrs["fold_cost"]}
    )
    return table.rename_axis("fold")


def top_trials(study: optuna.Study, n: int = N_CONFIRMED) -> list[FrozenTrial]:
    """Return the n completed trials of lowest cost, the reference trials left out."""
    done = [t for t in study.trials if t.state == TrialState.COMPLETE and not _is_reference(t)]
    return sorted(done, key=lambda t: t.value)[:n]


def selection_table(study: optuna.Study, trials: Sequence[FrozenTrial]) -> pd.DataFrame:
    """Compare trials to the reference trial on the folds used to select them."""
    first = reference_trial(study)
    if first is None:
        raise ValueError("the reference trial did not complete")
    scores = {REFERENCE: trial_scores(first)}
    scores |= {f"trial-{t.number:03d}": trial_scores(t) for t in trials}
    return paired_difference(scores, REFERENCE)


def select_adopted(confirmed: Mapping[str, Confirmed], reference: str = REFERENCE) -> str | None:
    """Return the configuration to adopt on the confirmation folds, or None to keep the reference.

    A configuration qualifies when its cost is not above the reference by more than one standard
    error and its AUC is not lower. The cheapest one wins, unless others are within one standard
    error of it, in which case the smallest AUC gap wins.
    """
    scores = {name: item.scores for name, item in confirmed.items()}
    versus = paired_difference(scores, reference).set_index(["model", "measure"])
    qualified = []
    for name in scores:
        if name == reference:
            continue
        cost, auc = versus.loc[(name, "cost")], versus.loc[(name, "auc")]
        if cost["difference"] <= cost["standard_error"] and auc["difference"] >= 0:
            qualified.append(name)
    if not qualified:
        return None
    best = min(qualified, key=lambda name: scores[name]["cost"].mean())
    close = [best]
    for name in qualified:
        if name == best:
            continue
        gap = paired_difference({best: scores[best], name: scores[name]}, best)
        cost = gap.set_index("measure").loc["cost"]
        if cost["difference"] <= cost["standard_error"]:
            close.append(name)
    return min(close, key=lambda name: (confirmed[name].auc_gap, scores[name]["cost"].mean()))


def confirm(
    X: pd.DataFrame,
    y: pd.Series,
    candidates: Mapping[str, Mapping[str, float | int]],
    stem: str,
    tags: Mapping[str, str],
) -> dict[str, Confirmed]:
    """Refit each configuration on the confirmation folds, one nested run each."""
    true = y.to_numpy()
    result = {}
    for name, params in candidates.items():
        with mlflow.start_run(
            run_name=f"{stem}__confirm-{name}",
            nested=True,
            tags={
                **tags,
                "trial_state": "confirmation",
                "mlflow.note.content": "Refit on a second split of the development rows.",
            },
        ):
            mlflow.log_params({**params, **FIXED, "confirm_seed": CONFIRM_SEED})
            fitted = cross_validate_oof(
                build_estimator(params), X, y, seed=CONFIRM_SEED, collect=n_trees
            )
            scores = fold_scores(true, fitted.proba, fitted.folds)
            metrics, _ = _scored_metrics(y, fitted, scores)
            mlflow.log_metrics(metrics)
        result[name] = Confirmed(scores, metrics["auc_gap"])
        gc.collect()
    return result


def _log_once(params: Mapping[str, object]) -> None:
    """Log params to the active run, skipping the ones it holds since an earlier invocation."""
    held = mlflow.get_run(mlflow.active_run().info.run_id).data.params
    new = {}
    for key, value in params.items():
        if key not in held:
            new[key] = value
        elif held[key] != str(value):
            log.warning("parameter %s keeps its earlier value %s, not %s", key, held[key], value)
    mlflow.log_params(new)


def _log_trial(study: optuna.Study, trial: FrozenTrial) -> None:
    minutes = trial.duration.total_seconds() / 60 if trial.duration else float("nan")
    if trial.state != TrialState.COMPLETE:
        log.info("trial %d %s after %.1f min", trial.number, trial.state.name.lower(), minutes)
        return
    best = study.best_trial
    log.info(
        "trial %d: cost %.4f, AUC %.4f, gap %.3f, %.1f min, best %.4f (trial %d)",
        trial.number,
        trial.value,
        trial.user_attrs["roc_auc"],
        trial.user_attrs["auc_gap"],
        minutes,
        best.value,
        best.number,
    )


def _log_comparison(table: pd.DataFrame, label: str) -> None:
    for row in table.itertuples():
        log.info(
            "%s %s %s: %+.4f (standard error %.4f), worse in %d of %d folds",
            label,
            row.model,
            row.measure,
            row.difference,
            row.standard_error,
            row.folds_worse,
            len(row.per_fold),
        )


def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m oc_p06_credit_scoring_mlops.tuning",
        description="Search LightGBM parameters on the v2 top 200 features and log to MLflow.",
    )
    parser.add_argument("--n-trials", type=_positive, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--timeout", type=_positive, default=DEFAULT_TIMEOUT, help="seconds before the search stops"
    )
    parser.add_argument("--sample", type=_positive, help="run on a stratified sample of N rows")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and log nothing")
    parser.add_argument("--tracking-uri", help="MLflow tracking URI, default: MLFLOW_TRACKING_URI")
    return parser


def _configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.handlers.clear()
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """Run or resume the study, confirm its best trials and return the exit code."""
    args = build_parser().parse_args(argv)
    _configure_logging()
    quiet_library_warnings()
    stem = run_name("lightgbm-tuning", args.sample, FEATURES, TOP_N)
    path = tuning_dir() / f"{stem}.db"
    scope = "sample" if args.sample else "full"
    commit, dirty = git_state()
    uri = args.tracking_uri or tracking_uri()
    mlflow.set_tracking_uri(uri)
    log.info("commit %s, dirty tree: %s, tracking %s", commit, dirty, uri)
    log.info("plan: %s, %d trials, timeout %d s, data=%s", stem, args.n_trials, args.timeout, scope)
    log.info("study file: %s", path)
    if args.dry_run:
        log.info("dry run: nothing was read or logged")
        return 0
    # A sample study is only a smoke test, so a dirty tree is tolerated there.
    if scope == "full" and dirty is not False:
        log.error("refusing to start: the working tree is not clean, commit first")
        return 1

    source = processed_dir() / FEATURE_SETS[FEATURES][1]
    X, y = development_rows(pd.read_parquet(source))
    ranking_run_id, ranking = ranking_for(FEATURES, uri)
    X = select_top_features(X, ranking, TOP_N)
    dataset_name = f"{source.name}-top{TOP_N}"
    if args.sample:
        X, y = stratified_sample(X, y, args.sample)
        dataset_name += f"-sample-{args.sample}"
    dataset = development_dataset(X, y, source, name=dataset_name)
    log.info("%s rows, %d columns, default rate %.1f%%", f"{len(X):,}", X.shape[1], 100 * y.mean())

    reference_cost = None
    if scope == "full":
        reference_id = latest_clean_run_id(run_name("lightgbm", None, FEATURES, TOP_N), uri=uri)
        assert_same_dataset(reference_id, dataset.digest, uri)
        reference_cost = mlflow.get_run(reference_id).data.metrics["cost_crossfit"]

    study = create_study(path, stem)
    stored = study.user_attrs.get("git_commit")
    if stored and stored != commit:
        log.error(
            "the study was started at commit %s, this is %s: refusing to resume", stored, commit
        )
        return 1
    tags = {
        "model_family": "lightgbm",
        "feature_set": feature_tag(FEATURES, TOP_N),
        "imbalance_handling": "none",
        "data_scope": scope,
        "stage": STAGE,
        "git_commit": commit,
        "git_dirty": str(bool(dirty)).lower(),
    }
    mlflow.set_experiment(EXPERIMENT)
    run_id = study.user_attrs.get("mlflow_run_id")
    parent = (
        mlflow.start_run(run_id=run_id)
        if run_id
        else mlflow.start_run(
            run_name=stem,
            tags={
                **tags,
                "mlflow.note.content": "Optuna search on LightGBM, one nested run per trial.",
            },
        )
    )
    with parent:
        if not run_id:
            study.set_user_attr("mlflow_run_id", parent.info.run_id)
            study.set_user_attr("git_commit", commit)
            mlflow.log_input(dataset, context="development")
        _log_once(
            {
                "seed": SEED,
                "n_rows": len(X),
                "n_features": X.shape[1],
                "top_n": TOP_N,
                "ranking_run_id": ranking_run_id,
                "sampler": "TPE",
                "pruner": f"median, {STARTUP_TRIALS} startup trials, from fold 2",
                "n_trials_planned": args.n_trials,
                "confirm_seed": CONFIRM_SEED,
            }
        )
        remaining = max(0, args.n_trials - finished_count(study))
        log.info("%d trials done, %d to run", finished_count(study), remaining)
        if remaining:
            study.optimize(
                make_objective(X, y, stem, tags),
                n_trials=remaining,
                timeout=args.timeout,
                callbacks=[_log_trial],
                gc_after_trial=True,
            )
        if finished_count(study) < args.n_trials:
            log.warning("the timeout stopped the search early, rerun the command to continue")
        _conclude(study, X, y, stem, tags, reference_cost)
    log.info("finished")
    return 0


def _conclude(
    study: optuna.Study,
    X: pd.DataFrame,
    y: pd.Series,
    stem: str,
    tags: Mapping[str, str],
    reference_cost: float | None,
) -> None:
    states = [t.state for t in study.trials]
    mlflow.log_metrics(
        {
            "n_trials_complete": float(states.count(TrialState.COMPLETE)),
            "n_trials_pruned": float(states.count(TrialState.PRUNED)),
        }
    )
    best = study.best_trial
    mlflow.set_tag("best_params", json.dumps(best.params, sort_keys=True))
    mlflow.log_metrics(
        {"best_cost": best.user_attrs["cost_crossfit"], "best_auc_gap": best.user_attrs["auc_gap"]}
    )
    mlflow.set_tag("best_trial", str(best.number))
    first_trial = reference_trial(study)
    if reference_cost is not None and first_trial is not None:
        first = first_trial.user_attrs["cost_crossfit"]
        mlflow.log_metric("reference_reproduction_gap", abs(first - reference_cost))
        log.info(
            "the reference trial differs from the reference run by %.5f in cost",
            abs(first - reference_cost),
        )

    top = top_trials(study)
    if not top:
        mlflow.set_tag("adopted", REFERENCE)
        mlflow.set_tag("adopted_params", json.dumps(reference_params(), sort_keys=True))
        log.info("no trial besides the reference: keeping the reference parameters")
        return
    _log_comparison(selection_table(study, top), "selection folds,")
    numbers = [t.number for t in top]
    done = study.user_attrs.get("confirmed")
    if done and done["trials"] == numbers:
        adopted = done["adopted"]
        log.info("these trials were already confirmed: adopted %s", adopted)
    else:
        candidates = {REFERENCE: reference_params()}
        candidates |= {f"trial-{t.number:03d}": t.params for t in top}
        confirmed = confirm(X, y, candidates, stem, tags)
        table = paired_difference({n: c.scores for n, c in confirmed.items()}, REFERENCE)
        _log_comparison(table, "confirmation folds,")
        for row in table.itertuples():
            mlflow.log_metrics(
                {
                    f"confirm_{row.measure}_difference_{row.model}": row.difference,
                    f"confirm_{row.measure}_standard_error_{row.model}": row.standard_error,
                }
            )
        adopted = select_adopted(confirmed) or REFERENCE
        study.set_user_attr("confirmed", {"trials": numbers, "adopted": adopted})
    mlflow.set_tag("adopted", adopted)
    if adopted == REFERENCE:
        log.info("no confirmed trial qualifies: keeping the reference parameters")
        mlflow.set_tag("adopted_params", json.dumps(reference_params(), sort_keys=True))
    else:
        chosen = next(t for t in top if f"trial-{t.number:03d}" == adopted)
        log.info("adopted %s", adopted)
        mlflow.set_tag("adopted_params", json.dumps(chosen.params, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
