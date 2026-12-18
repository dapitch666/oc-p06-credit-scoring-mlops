"""Train and log the registered models: uv run python -m oc_p06_credit_scoring_mlops.train."""

import argparse
import logging
import os
import subprocess
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from oc_p06_credit_scoring_mlops.baselines import RULE_THRESHOLD, BusinessRule, make_dummy
from oc_p06_credit_scoring_mlops.config import PROJECT_ROOT, SEED, processed_dir, tracking_uri
from oc_p06_credit_scoring_mlops.evaluation import (
    development_rows,
    select_top_features,
    stratified_sample,
)
from oc_p06_credit_scoring_mlops.models import (
    EarlyStoppingCatBoost,
    EarlyStoppingLGBM,
    EarlyStoppingXGB,
)
from oc_p06_credit_scoring_mlops.preprocessing import build_pipeline
from oc_p06_credit_scoring_mlops.tracking import (
    development_dataset,
    latest_clean_run_id,
    load_importance,
    quiet_library_warnings,
    run_model,
)

# Feature set key: the tag and run name suffix, then the file read from the processed folder.
FEATURE_SETS = {
    "v1": ("all-features", "train.parquet"),
    "v2": ("features-v2", "train_v2.parquet"),
}
LOGREG = {"C": 0.1, "max_iter": 300, "solver": "lbfgs"}
# Physical cores of the development machine, set explicitly where the library takes a count.
THREADS = 6
# Libraries without a thread option use every logical core through OpenMP.
OPENMP_THREADS = os.cpu_count() or 1
RANDOM_FOREST = {
    "n_estimators": 300,
    "min_samples_leaf": 50,
    "max_features": "sqrt",
    "n_jobs": THREADS,
    "random_state": SEED,
}
HIST_GRADIENT_BOOSTING = {
    "learning_rate": 0.05,
    "max_iter": 2000,
    "max_leaf_nodes": 31,
    "early_stopping": True,
    "n_iter_no_change": 100,
    "validation_fraction": 0.1,
    "scoring": "roc_auc",
    "categorical_features": "from_dtype",
    "random_state": SEED,
}
log = logging.getLogger(__name__)


def n_iterations(model: BaseEstimator) -> dict[str, float]:
    """Return the lbfgs iterations of a fitted logistic regression pipeline."""
    return {"n_iter": float(model.named_steps["model"].n_iter_[0])}


def n_trees(model: BaseEstimator) -> dict[str, float]:
    """Return the number of trees kept by early stopping in a fitted LightGBM pipeline."""
    return {"n_trees": float(model.named_steps["model"].n_trees_)}


def hist_gradient_boosting_trees(model: BaseEstimator) -> dict[str, float]:
    """Return trees grown, including the patience trees after the best iteration."""
    return {"n_trees": float(model.named_steps["model"].n_iter_)}


def lightgbm_gain(model: BaseEstimator) -> pd.Series:
    """Return the gain of each feature in a fitted LightGBM pipeline."""
    booster = model.named_steps["model"].model_.booster_
    return pd.Series(booster.feature_importance("gain"), index=booster.feature_name())


def rule_thresholds(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Fit the rule once on all given rows, to show its two score thresholds."""
    rule = BusinessRule().fit(X, y)
    return {
        "score_threshold_clean_all_rows": round(rule.clean_threshold_, 4),
        "score_threshold_incident_all_rows": round(rule.incident_threshold_, 4),
    }


@dataclass(frozen=True)
class ModelConfig:
    """One named model: how to build it and how to describe its run."""

    name: str
    family: str
    stage: str
    description: str
    build: Callable[[], BaseEstimator]
    params: Mapping[str, object] = field(default_factory=dict)
    imbalance_handling: str = "none"
    threshold: float | None = None
    collect: Callable[[BaseEstimator], dict[str, float]] | None = None
    describe: Callable[[pd.DataFrame, pd.Series], dict[str, float]] | None = None
    importance: Callable[[BaseEstimator], pd.Series] | None = None


def _logreg(name: str, weight: str | None) -> ModelConfig:
    return ModelConfig(
        name=name,
        family="logistic-regression",
        stage="baseline",
        description="Logistic regression, median imputation, one-hot and scaling per fold.",
        build=lambda: build_pipeline(
            LogisticRegression(class_weight=weight, **LOGREG), impute=True, scale=True
        ),
        params={**LOGREG, "class_weight": weight, "preprocessing": "impute, one-hot, scale"},
        imbalance_handling="class_weight" if weight else "none",
        collect=n_iterations,
    )


def _lightgbm(name: str, weight: str | None) -> ModelConfig:
    return ModelConfig(
        name=name,
        family="lightgbm",
        stage="baseline",
        description="LightGBM, native categories, early stopping on an inner split of the fold.",
        build=lambda: build_pipeline(EarlyStoppingLGBM(class_weight=weight), categorical="native"),
        params={
            **EarlyStoppingLGBM(class_weight=weight).get_params(),
            "categorical": "native",
            "threads": OPENMP_THREADS,
        },
        imbalance_handling="class_weight" if weight else "none",
        collect=n_trees,
        importance=lightgbm_gain,
    )


def _comparison(
    name: str,
    family: str,
    description: str,
    build: Callable[[], BaseEstimator],
    params: Mapping[str, object],
    collect: Callable[[BaseEstimator], dict[str, float]] | None = n_trees,
) -> ModelConfig:
    return ModelConfig(
        name=name,
        family=family,
        stage="comparison",
        description=description,
        build=build,
        params=params,
        collect=collect,
    )


REGISTRY: dict[str, ModelConfig] = {
    config.name: config
    for config in (
        ModelConfig(
            name="dummy-prior",
            family="dummy",
            stage="reference",
            description="Dummy classifier that predicts the default rate.",
            build=make_dummy,
            params={"strategy": "prior"},
        ),
        ModelConfig(
            name="business-rule",
            family="business-rule",
            stage="reference",
            description="Credit-analyst rule, two learned score thresholds, fixed 0/1 decision.",
            build=BusinessRule,
            params={"decision_threshold": "fixed"},
            threshold=RULE_THRESHOLD,
            describe=rule_thresholds,
        ),
        _logreg("logreg-C0.1", None),
        _logreg("logreg-C0.1-balanced", "balanced"),
        _lightgbm("lightgbm", None),
        _lightgbm("lightgbm-balanced", "balanced"),
        _comparison(
            "random-forest",
            "random-forest",
            "Random forest, ordinal categories, missing values handled by the trees.",
            lambda: build_pipeline(RandomForestClassifier(**RANDOM_FOREST)),
            {**RANDOM_FOREST, "categorical": "encode", "threads": THREADS},
            collect=None,
        ),
        _comparison(
            "hist-gradient-boosting",
            "hist-gradient-boosting",
            "HistGradientBoosting, native categories, built-in early stopping. "
            "The tree count includes the patience trees grown after the best iteration.",
            lambda: build_pipeline(
                HistGradientBoostingClassifier(**HIST_GRADIENT_BOOSTING), categorical="native"
            ),
            {**HIST_GRADIENT_BOOSTING, "categorical": "native", "threads": OPENMP_THREADS},
            collect=hist_gradient_boosting_trees,
        ),
        _comparison(
            "xgboost",
            "xgboost",
            "XGBoost, hist method, ordinal categories, early stopping on an inner split.",
            lambda: build_pipeline(EarlyStoppingXGB()),
            {**EarlyStoppingXGB().get_params(), "categorical": "encode", "threads": THREADS},
        ),
        _comparison(
            "catboost",
            "catboost",
            "CatBoost, native categories, early stopping on an inner split.",
            lambda: build_pipeline(EarlyStoppingCatBoost(), categorical="native"),
            {**EarlyStoppingCatBoost().get_params(), "categorical": "native", "threads": THREADS},
        ),
    )
}
GROUPS: dict[str, tuple[str, ...]] = {
    "references": ("dummy-prior", "business-rule"),
    "baselines": ("logreg-C0.1", "logreg-C0.1-balanced", "lightgbm", "lightgbm-balanced"),
    "comparison": (
        "logreg-C0.1",
        "lightgbm",
        "random-forest",
        "hist-gradient-boosting",
        "xgboost",
        "catboost",
    ),
    "all": tuple(REGISTRY),
}


def feature_tag(features: str = "v1", top_n: int | None = None) -> str:
    """Return the feature set tag, with the number of kept features when a top is selected."""
    return FEATURE_SETS[features][0] + (f"-top{top_n}" if top_n else "")


def run_name(
    name: str, sample: int | None = None, features: str = "v1", top_n: int | None = None
) -> str:
    """Return the MLflow run name of a model, with a suffix when it runs on a sample."""
    return f"{name}{'-sample' if sample else ''}__{feature_tag(features, top_n)}"


def ranking_for(features: str, uri: str | None = None) -> tuple[str, pd.DataFrame]:
    """Return the id and the gain ranking of the clean full LightGBM run on a feature set."""
    run_id = latest_clean_run_id(run_name("lightgbm", None, features), uri=uri)
    return run_id, load_importance(run_id, uri)


def resolve_models(selection: Sequence[str]) -> list[ModelConfig]:
    """Expand group names, keep the order and drop repeats."""
    unknown = [name for name in selection if name not in REGISTRY and name not in GROUPS]
    if unknown:
        valid = ", ".join([*GROUPS, *REGISTRY])
        raise ValueError(f"unknown model {unknown}, choose from: {valid}")
    names = [n for item in selection for n in GROUPS.get(item, (item,))]
    return [REGISTRY[name] for name in dict.fromkeys(names)]


def git_state(cwd: Path | None = None) -> tuple[str, bool | None]:
    """Return the short commit and whether the tree has uncommitted or untracked files."""
    folder = cwd or PROJECT_ROOT
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=folder,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=folder,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None
    return commit, bool(status.strip())


def iteration_limit_hits(extras: Mapping[str, Sequence[float]], max_iter: object) -> int:
    """Count the folds whose logistic regression used all its iterations."""
    if "n_iter" not in extras or max_iter is None:
        return 0
    return sum(count >= float(max_iter) for count in extras["n_iter"])


def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _stage(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return text.strip()


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m oc_p06_credit_scoring_mlops.train",
        description="Cross-validate registered models and log each one to MLflow.",
        epilog=f"models: {', '.join(REGISTRY)}. groups: {', '.join(GROUPS)}.",
    )
    parser.add_argument("models", nargs="*", help="model or group names, 'all' to run everything")
    parser.add_argument("--stage", type=_stage, help="stage tag, default: the model's own stage")
    parser.add_argument("--sample", type=_positive, help="run on a stratified sample of N rows")
    parser.add_argument(
        "--features", choices=list(FEATURE_SETS), default="v1", help="feature set, default: v1"
    )
    parser.add_argument(
        "--top-n",
        type=_positive,
        help="keep the N best features by gain of the clean full LightGBM run on the feature set",
    )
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


def _format_dirty(dirty: bool | None) -> str:
    return "unknown" if dirty is None else str(dirty).lower()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected models and return the exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.models:
        parser.print_help()
        return 0
    try:
        configs = resolve_models(args.models)
    except ValueError as error:
        parser.error(str(error))
    _configure_logging()
    quiet_library_warnings()
    # The iteration counts are logged and reported below, so the warning would only clutter the log.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    commit, dirty = git_state()
    scope = "sample" if args.sample else "full"
    uri = args.tracking_uri or tracking_uri()
    log.info("commit %s, dirty tree: %s, tracking %s", commit, _format_dirty(dirty), uri)
    if dirty:
        log.warning("the working tree has uncommitted or untracked files")
    for config in configs:
        stage = args.stage or config.stage
        name = run_name(config.name, args.sample, args.features, args.top_n)
        log.info("plan: %s, stage=%s, data=%s", name, stage, scope)
    if args.dry_run:
        log.info("dry run: nothing was read or logged")
        return 0

    source = processed_dir() / FEATURE_SETS[args.features][1]
    log.info("reading the development rows from %s", source)
    X, y = development_rows(pd.read_parquet(source))
    dataset_name = None
    ranking_run_id = None
    if args.top_n:
        ranking_run_id, ranking = ranking_for(args.features, uri)
        X = select_top_features(X, ranking, args.top_n)
        dataset_name = f"{source.name}-top{args.top_n}"
        log.info("kept the %d best features of run %s", X.shape[1], ranking_run_id)
    if args.sample:
        X, y = stratified_sample(X, y, args.sample)
        dataset_name = f"{dataset_name or source.name}-sample-{args.sample}"
    dataset = development_dataset(X, y, source, name=dataset_name)
    log.info("%s rows, %s columns, default rate %.1f%%", f"{len(X):,}", X.shape[1], 100 * y.mean())

    def on_fold(number: int, total: int, seconds: float, auc: float) -> None:
        log.info("  fold %d/%d: fit %.1f s, validation AUC %.4f", number, total, seconds, auc)

    for position, config in enumerate(configs, start=1):
        stage = args.stage or config.stage
        name = run_name(config.name, args.sample, args.features, args.top_n)
        log.info("[%d/%d] %s", position, len(configs), name)
        tags = {
            "model_family": config.family,
            "feature_set": feature_tag(args.features, args.top_n),
            "imbalance_handling": config.imbalance_handling,
            "data_scope": scope,
            "stage": stage,
            "git_commit": commit,
            "git_dirty": _format_dirty(dirty),
        }
        params = {**config.params, **(config.describe(X, y) if config.describe else {})}
        if args.top_n:
            params |= {"top_n": args.top_n, "ranking_run_id": ranking_run_id}
        outcome = run_model(
            name,
            config.description,
            tags,
            config.build(),
            X,
            y,
            params=params,
            threshold=config.threshold,
            collect=config.collect,
            dataset=dataset,
            uri=uri,
            on_fold=on_fold,
            importance=config.importance,
        )
        m = outcome.metrics
        log.info(
            "  done: cost %.3f, AUC %.3f, %.1f min, peak memory so far %.1f GB",
            m["business_cost"],
            m["roc_auc"],
            outcome.wall_seconds / 60,
            outcome.peak_memory_gb,
        )
        hits = iteration_limit_hits(outcome.result.extras, config.params.get("max_iter"))
        if hits:
            log.warning("  %d fold(s) used all %s iterations", hits, config.params["max_iter"])
    log.info("finished %d run(s)", len(configs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
