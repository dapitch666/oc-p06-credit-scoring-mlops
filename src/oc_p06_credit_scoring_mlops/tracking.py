"""MLflow logging of one evaluated model."""

import io
import resource
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.artifacts
import mlflow.data
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mlflow.data.dataset_source import DatasetSource
from mlflow.data.dataset_source_registry import get_registered_sources
from mlflow.data.pandas_dataset import PandasDataset
from sklearn.base import BaseEstimator
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sqlalchemy.exc import SADeprecationWarning

from oc_p06_credit_scoring_mlops.config import PROJECT_ROOT, SEED, tracking_uri
from oc_p06_credit_scoring_mlops.cost import FALSE_NEGATIVE_WEIGHT, FALSE_POSITIVE_WEIGHT
from oc_p06_credit_scoring_mlops.evaluation import (
    OofResult,
    cross_validate_oof,
    mean_importance,
    summarize,
)

EXPERIMENT = "credit-scoring"
OOF_ARTIFACT = "oof_proba.npy"
IMPORTANCE_ARTIFACT = "feature_importance_gain.csv"
REQUIRED_TAGS = ("model_family", "feature_set", "imbalance_handling", "data_scope", "stage")


def quiet_library_warnings() -> None:
    """Hide the library warnings we cannot fix. Keep in step with pyproject.toml."""
    # The integer hint comes from the development frame. Casting it would change the digest.
    warnings.filterwarnings(
        "ignore", "Hint: Inferred schema contains integer column", UserWarning, "mlflow.types.utils"
    )
    # MLflow compares the columns of a DataFrame input example with a range.
    warnings.filterwarnings(
        "ignore", "Operation with range is deprecated", Warning, "mlflow.models.utils"
    )
    # The MLflow SQLite store uses a loader strategy that SQLAlchemy deprecated.
    warnings.filterwarnings(
        "ignore",
        "The ``noload`` loader strategy is deprecated",
        SADeprecationWarning,
        "mlflow.store.tracking.sqlalchemy_store",
    )


def _roc_figure(y: np.ndarray, proba: np.ndarray) -> Figure:
    figure = Figure(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y, proba, ax=figure.subplots(), name="out-of-fold")
    return figure


def _confusion_figure(y: np.ndarray, refuse: np.ndarray) -> Figure:
    figure = Figure(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, refuse, ax=figure.subplots(), display_labels=["accepted", "refused"]
    )
    return figure


def _open_run(
    name: str, description: str, tags: Mapping[str, str], uri: str | None
) -> mlflow.ActiveRun:
    """Check the tags, select the experiment and start a named run."""
    missing = [tag for tag in REQUIRED_TAGS if tag not in tags]
    if missing:
        raise ValueError(f"missing tags: {missing}")
    mlflow.set_tracking_uri(uri or tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.start_run(run_name=name, tags={**tags, "mlflow.note.content": description})


def _log_outcome(
    params: Mapping[str, object],
    metrics: Mapping[str, float | bool],
    y: pd.Series,
    proba: np.ndarray,
    n_features: int,
) -> None:
    """Log the params, metrics and figures of an evaluated model into the active run."""
    true = y.to_numpy()
    refuse = (proba >= metrics["best_threshold"]).astype(int)
    fixed = {
        "seed": SEED,
        "n_rows": len(y),
        "n_features": n_features,
        "false_negative_weight": FALSE_NEGATIVE_WEIGHT,
        "false_positive_weight": FALSE_POSITIVE_WEIGHT,
    }
    mlflow.set_tag("leak_suspected", str(bool(metrics.get("leak_suspected", False))).lower())
    mlflow.log_params({**fixed, **params})
    mlflow.log_metrics(
        {key: float(value) for key, value in metrics.items() if key != "leak_suspected"}
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / OOF_ARTIFACT
        np.save(path, proba.astype(np.float32))
        mlflow.log_artifact(str(path))
    mlflow.log_figure(_roc_figure(true, proba), "roc_curve_oof.png")
    mlflow.log_figure(_confusion_figure(true, refuse), "confusion_matrix_oof.png")


def log_run(
    name: str,
    description: str,
    tags: Mapping[str, str],
    params: Mapping[str, object],
    metrics: Mapping[str, float | bool],
    y: pd.Series,
    proba: np.ndarray,
    n_features: int,
    uri: str | None = None,
) -> str:
    """Log one run of the credit-scoring experiment and return its run id."""
    with _open_run(name, description, tags, uri) as run:
        _log_outcome(params, metrics, y, proba, n_features)
    return run.info.run_id


def development_dataset(
    X: pd.DataFrame, y: pd.Series, source: Path | str, name: str | None = None
) -> PandasDataset:
    """Describe the development rows for MLflow, named after their parquet file by default.

    The source is stored relative to the repository root. A file outside it is stored by name only.
    """
    path = Path(source).resolve()
    try:
        recorded = path.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        recorded = Path(path.name)
    frame = X.assign(TARGET=y.to_numpy())
    return mlflow.data.from_pandas(
        frame, source=_local_source(str(recorded)), targets="TARGET", name=name or path.name
    )


def _local_source(path: str) -> DatasetSource | str:
    """Return the local source of a path, built here because MLflow lists that source twice.

    A string source goes through the registry, which finds two matches and warns. The class is
    not importable by name, so it is taken from the registry.
    """
    for source in get_registered_sources():
        if source._get_source_type() == "local":
            return source(path)
    return path


@dataclass(frozen=True)
class RunOutcome:
    """What run_model returns: the run id, the metrics, the predictions and the cost of the run."""

    run_id: str
    metrics: dict[str, float | bool]
    result: OofResult
    wall_seconds: float
    peak_memory_gb: float


def peak_memory_gb() -> float:
    """Return the peak memory of this process so far, which never goes down."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes and Linux reports kilobytes.
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def run_model(
    name: str,
    description: str,
    tags: Mapping[str, str],
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    params: Mapping[str, object] | None = None,
    threshold: float | None = None,
    collect: Callable[[BaseEstimator], dict[str, float]] | None = None,
    dataset: PandasDataset | None = None,
    uri: str | None = None,
    on_fold: Callable[[int, int, float, float], None] | None = None,
    importance: Callable[[BaseEstimator], pd.Series] | None = None,
) -> RunOutcome:
    """Run a model inside one MLflow run, so that its duration covers the cross-validation."""
    with _open_run(name, description, tags, uri) as run:
        if dataset is not None:
            mlflow.log_input(dataset, context="development")
        start = time.perf_counter()
        result = cross_validate_oof(
            estimator, X, y, collect=collect, on_fold=on_fold, importance=importance
        )
        metrics = summarize(y, result, threshold)
        wall = time.perf_counter() - start
        memory = peak_memory_gb()
        metrics = {**metrics, "wall_time_s": wall, "peak_memory_gb": memory}
        logged = dict(params or {})
        for key, values in result.extras.items():
            metrics[f"{key}_mean"] = float(sum(values) / len(values))
            logged[f"{key}_per_fold"] = ",".join(f"{value:g}" for value in values)
        _log_outcome(logged, metrics, y, result.proba, X.shape[1])
        if result.importances:
            table = mean_importance(result.importances).to_csv(float_format="%.6g")
            mlflow.log_text(table, IMPORTANCE_ARTIFACT)
    return RunOutcome(run.info.run_id, metrics, result, wall, memory)


def latest_runs(
    stages: Sequence[str], data_scope: str = "full", uri: str | None = None
) -> pd.DataFrame:
    """Return the latest finished run of each name for the given stages, all from a clean tree."""
    mlflow.set_tracking_uri(uri or tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError(f"experiment {EXPERIMENT!r} not found")
    runs = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.data_scope = '{data_scope}' AND attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    if runs.empty:
        raise ValueError(f"no finished {data_scope} run in {EXPERIMENT!r}")
    runs = runs[runs["tags.stage"].isin(list(stages))]
    runs = runs.drop_duplicates("tags.mlflow.runName").set_index("tags.mlflow.runName")
    flag = runs["tags.git_dirty"] if "tags.git_dirty" in runs else pd.Series(index=runs.index)
    dirty = sorted(runs.index[flag.ne("false")])
    if dirty:
        raise ValueError(f"latest runs not made from a clean git tree: {dirty}")
    return runs


def latest_clean_run_id(name: str, data_scope: str = "full", uri: str | None = None) -> str:
    """Return the id of the latest finished run of that name made from a clean git tree."""
    mlflow.set_tracking_uri(uri or tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError(f"experiment {EXPERIMENT!r} not found")
    runs = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.mlflow.runName = '{name}' AND tags.data_scope = '{data_scope}' "
            "AND tags.git_dirty = 'false' AND attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise ValueError(f"no finished {data_scope} run {name!r} from a clean git tree")
    return str(runs.loc[0, "run_id"])


def load_importance(run_id: str, uri: str | None = None) -> pd.DataFrame:
    """Return the gain per feature logged by a run, the largest first."""
    mlflow.set_tracking_uri(uri or tracking_uri())
    text = mlflow.artifacts.load_text(f"runs:/{run_id}/{IMPORTANCE_ARTIFACT}")
    return pd.read_csv(io.StringIO(text), index_col="feature")


def assert_same_dataset(run_id: str, digest: str, uri: str | None = None) -> None:
    """Raise if the run did not use the dataset with this digest."""
    mlflow.set_tracking_uri(uri or tracking_uri())
    run = mlflow.get_run(run_id)
    digests = {item.dataset.digest for item in run.inputs.dataset_inputs}
    if not digests:
        raise ValueError(f"run {run_id} has no logged dataset")
    if digests != {digest}:
        raise ValueError(f"run {run_id} used dataset {sorted(digests)}, not {digest}")


def load_oof_proba(run_id: str, uri: str | None = None) -> np.ndarray:
    """Return the out-of-fold probabilities logged by a run, as float32."""
    mlflow.set_tracking_uri(uri or tracking_uri())
    with tempfile.TemporaryDirectory() as folder:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=OOF_ARTIFACT, dst_path=folder
        )
        return np.load(path)
