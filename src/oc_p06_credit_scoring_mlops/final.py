"""Final LightGBM: refit, fixed threshold, one holdout score, registration."""

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.entities import ViewType
from mlflow.exceptions import MlflowException
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from oc_p06_credit_scoring_mlops.config import SEED, processed_dir, tracking_uri
from oc_p06_credit_scoring_mlops.cost import (
    FALSE_NEGATIVE_WEIGHT,
    FALSE_POSITIVE_WEIGHT,
    business_cost,
)
from oc_p06_credit_scoring_mlops.evaluation import (
    OofResult,
    cross_validate_oof,
    development_rows,
    holdout_rows,
    select_top_features,
    stratified_sample,
    summarize,
)
from oc_p06_credit_scoring_mlops.scoring_model import ScoringModel, build_signature, serving_types
from oc_p06_credit_scoring_mlops.tracking import (
    EXPERIMENT,
    assert_same_dataset,
    development_dataset,
    latest_clean_run_id,
    load_importance,
    quiet_library_warnings,
)
from oc_p06_credit_scoring_mlops.train import FEATURE_SETS, git_state, n_trees, run_name
from oc_p06_credit_scoring_mlops.tuning import FEATURES, TOP_N, build_estimator

STAGE = "final"
MODEL_NAME = "credit-scoring"
ALIAS = "champion"
TUNING_RUN = run_name("lightgbm-tuning", None, FEATURES, TOP_N)
EXAMPLE_ROWS = 5
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Adopted:
    """The configuration the tuning run adopted, as its tags and params record it."""

    run_id: str
    label: str
    params: dict[str, float | int]
    top_n: int
    ranking_run_id: str


def read_adopted(uri: str | None = None) -> Adopted:
    """Read the adopted configuration from the latest clean full tuning run."""
    run_id = latest_clean_run_id(TUNING_RUN, uri=uri)
    data = mlflow.get_run(run_id).data
    for key in ("adopted", "adopted_params"):
        if key not in data.tags:
            raise ValueError(f"tuning run {run_id} has no {key!r} tag")
    for key in ("top_n", "ranking_run_id"):
        if key not in data.params:
            raise ValueError(f"tuning run {run_id} has no {key!r} param")
    return Adopted(
        run_id=run_id,
        label=data.tags["adopted"],
        params=json.loads(data.tags["adopted_params"]),
        top_n=int(data.params["top_n"]),
        ranking_run_id=data.params["ranking_run_id"],
    )


def config_key(adopted: Adopted) -> str:
    """Return a short hash of everything that defines the final model and its feature list."""
    payload = {
        "tuning_run": adopted.run_id,
        "params": adopted.params,
        "top_n": adopted.top_n,
        "ranking_run": adopted.ranking_run_id,
        "seed": SEED,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def holdout_commits(key: str, uri: str | None = None) -> list[str]:
    """Return the commits of the runs that already scored the holdout for this configuration."""
    mlflow.set_tracking_uri(uri or tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    runs = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.config_key = '{key}' AND tags.holdout_scored = 'true'",
        # A deleted run still spent the holdout.
        run_view_type=ViewType.ALL,
    )
    if runs.empty:
        return []
    return [str(commit) for commit in runs["tags.git_commit"].fillna("unknown")]


def adopted_cost(adopted: Adopted, uri: str | None = None) -> float | None:
    """Return the cross-fitted cost the search logged for the adopted trial, if it has one."""
    if not adopted.label.startswith("trial-"):
        return None
    mlflow.set_tracking_uri(uri or tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    runs = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.mlflow.runName = '{TUNING_RUN}__{adopted.label}' "
            f"AND tags.mlflow.parentRunId = '{adopted.run_id}'"
        ),
        max_results=1,
    )
    if runs.empty or "metrics.cost_crossfit" not in runs:
        return None
    return float(runs.loc[0, "metrics.cost_crossfit"])


def cross_validated(
    estimator: BaseEstimator, X: pd.DataFrame, y: pd.Series
) -> tuple[OofResult, dict[str, float | bool]]:
    """Return the out-of-fold result and the metrics, with the threshold best on those rows."""
    result = cross_validate_oof(estimator, X, y, collect=n_trees)
    return result, summarize(y, result)


def holdout_scores(y: object, proba: object, threshold: float) -> dict[str, float]:
    """Return the metrics of the rule 'refuse if proba >= threshold' on the holdout set."""
    true = np.asarray(y)
    scores = np.asarray(proba, dtype=float)
    refuse = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(true, refuse, labels=[0, 1]).ravel()
    return {
        "business_cost": business_cost(true, refuse),
        "roc_auc": float(roc_auc_score(true, scores)),
        "accuracy": float(accuracy_score(true, refuse)),
        "recall": float(recall_score(true, refuse, zero_division=0)),
        "precision": float(precision_score(true, refuse, zero_division=0)),
        "f1": float(f1_score(true, refuse, zero_division=0)),
        "true_negatives": float(tn),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_positives": float(tp),
    }


def _confusion_figure(y: object, proba: object, threshold: float) -> Figure:
    figure = Figure(figsize=(5, 4))
    refuse = (np.asarray(proba, dtype=float) >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        np.asarray(y), refuse, ax=figure.subplots(), display_labels=["accepted", "refused"]
    )
    return figure


def _prefixed(prefix: str, metrics: Mapping[str, float | bool]) -> dict[str, float]:
    return {
        f"{prefix}_{key}": float(value) for key, value in metrics.items() if key != "leak_suspected"
    }


def log_model(
    pipeline: BaseEstimator, threshold: float, X: pd.DataFrame, register: bool
) -> str | None:
    """Log the serving model, and register it with the champion alias when asked."""
    example = serving_types(X.head(EXAMPLE_ROWS))
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=ScoringModel(pipeline, threshold, X),
        signature=build_signature(X),
        input_example=example,
        registered_model_name=MODEL_NAME if register else None,
    )
    if not register:
        return None
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
    client.set_model_version_tag(MODEL_NAME, version, "threshold", f"{threshold:.6f}")
    return version


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m oc_p06_credit_scoring_mlops.final",
        description="Fit the final LightGBM, score the holdout once and register the model.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        help="run on a stratified sample of N rows, without the holdout or the registration",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan and log nothing")
    parser.add_argument(
        "--force-holdout",
        action="store_true",
        help="score the holdout again for this configuration",
    )
    parser.add_argument("--tracking-uri", help="MLflow tracking URI, default: MLFLOW_TRACKING_URI")
    return parser


def _configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.handlers.clear()
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def main(argv: Sequence[str] | None = None) -> int:
    """Run the final step and return the exit code."""
    args = build_parser().parse_args(argv)
    if args.sample is not None and args.sample <= 0:
        build_parser().error("--sample must be a positive integer")
    _configure_logging()
    quiet_library_warnings()
    scope = "sample" if args.sample else "full"
    commit, dirty = git_state()
    uri = args.tracking_uri or tracking_uri()
    mlflow.set_tracking_uri(uri)
    log.info("commit %s, dirty tree: %s, tracking %s", commit, dirty, uri)
    try:
        adopted = read_adopted(uri)
        spent = holdout_commits(config_key(adopted), uri)
    except (ValueError, MlflowException) as error:
        log.error("cannot read the adopted configuration: %s", error)
        return 1
    key = config_key(adopted)
    stem = run_name("lightgbm-final", args.sample, FEATURES, adopted.top_n)
    log.info("plan: %s, data=%s, configuration %s", stem, scope, key)
    log.info("adopted %s of tuning run %s", adopted.label, adopted.run_id)
    log.info("parameters: %s", json.dumps(adopted.params, sort_keys=True))
    log.info("holdout: %s", "skipped on a sample" if args.sample else "scored once, last")
    if spent:
        log.info("the holdout was already scored for this configuration at: %s", ", ".join(spent))
    if args.dry_run:
        log.info("dry run: nothing was read or logged")
        return 0
    if scope == "full" and dirty is not False:
        log.error("refusing to start: the working tree is not clean, commit first")
        return 1
    if scope == "full" and spent and not args.force_holdout:
        log.error(
            "refusing to score the holdout again for configuration %s, already scored at "
            "commit %s. Use --force-holdout to score it again.",
            key,
            ", ".join(spent),
        )
        return 1

    source = processed_dir() / FEATURE_SETS[FEATURES][1]
    train = pd.read_parquet(source)
    X, y = development_rows(train)
    X_holdout, y_holdout = holdout_rows(train) if scope == "full" else (None, None)
    del train
    X = select_top_features(X, load_importance(adopted.ranking_run_id, uri), adopted.top_n)
    dataset_name = f"{source.name}-top{adopted.top_n}"
    if args.sample:
        X, y = stratified_sample(X, y, args.sample)
        dataset_name += f"-sample-{args.sample}"
    dataset = development_dataset(X, y, source, name=dataset_name)
    if scope == "full":
        assert_same_dataset(adopted.run_id, dataset.digest, uri)
        X_holdout = X_holdout[list(X.columns)]
    log.info("%s rows, %d columns, default rate %.1f%%", f"{len(X):,}", X.shape[1], 100 * y.mean())

    tags = {
        "model_family": "lightgbm",
        "feature_set": f"features-v2-top{adopted.top_n}",
        "imbalance_handling": "none",
        "data_scope": scope,
        "stage": STAGE,
        "git_commit": commit,
        "git_dirty": str(bool(dirty)).lower(),
        "config_key": key,
        "tuning_run_id": adopted.run_id,
        "mlflow.note.content": (
            "Final LightGBM on all development rows with the adopted parameters. The threshold "
            "comes from the out-of-fold predictions of a refit on the five folds."
        ),
    }
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=stem, tags=tags):
        mlflow.log_input(dataset, context="development")
        mlflow.log_params(
            {
                **adopted.params,
                "subsample_freq": 1,
                "seed": SEED,
                "n_rows": len(X),
                "n_features": X.shape[1],
                "top_n": adopted.top_n,
                "ranking_run_id": adopted.ranking_run_id,
                "adopted": adopted.label,
                "false_negative_weight": FALSE_NEGATIVE_WEIGHT,
                "false_positive_weight": FALSE_POSITIVE_WEIGHT,
            }
        )
        mlflow.log_text("\n".join(X.columns) + "\n", "features.txt")

        log.info("cross-validation of the adopted configuration, for the threshold")
        result, cv = cross_validated(build_estimator(adopted.params), X, y)
        threshold = float(cv["best_threshold"])
        mlflow.log_metrics(_prefixed("cv", cv))
        mlflow.log_metric("cv_n_trees_mean", float(np.mean(result.extras["n_trees"])))
        mlflow.log_param("threshold", threshold)
        log.info("threshold %.4f, cross-fitted cost %.4f", threshold, cv["cost_crossfit"])
        trial_cost = adopted_cost(adopted, uri)
        if trial_cost is not None:
            gap = abs(float(cv["cost_crossfit"]) - trial_cost)
            mlflow.log_metric("reproduction_gap", gap)
            log.info("the refit differs from the tuning trial by %.5f in cost", gap)

        log.info("final fit on all development rows")
        model = build_estimator(adopted.params).fit(X, y)
        mlflow.log_param("n_trees_final", model.named_steps["model"].n_trees_)

        if scope == "full":
            if spent:
                mlflow.set_tag("holdout_forced", "true")
            # The tag comes before the score, so a crash after it still leaves the trace.
            mlflow.set_tag("holdout_scored", "true")
            proba = model.predict_proba(X_holdout)[:, 1]
            scores = holdout_scores(y_holdout, proba, threshold)
            mlflow.log_metrics(_prefixed("holdout", scores))
            mlflow.log_metric(
                "holdout_cost_minus_cv", scores["business_cost"] - float(cv["cost_crossfit"])
            )
            mlflow.log_figure(
                _confusion_figure(y_holdout, proba, threshold), "confusion_matrix_holdout.png"
            )
            log.info(
                "holdout: cost %.4f, AUC %.4f, accuracy %.4f, recall %.4f, precision %.4f",
                scores["business_cost"],
                scores["roc_auc"],
                scores["accuracy"],
                scores["recall"],
                scores["precision"],
            )
        version = log_model(model, threshold, X, register=scope == "full")
        if version:
            log.info("registered %s version %s with the alias %s", MODEL_NAME, version, ALIAS)
    log.info("finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
