"""MLflow logging of one evaluated model."""

from collections.abc import Mapping

import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from oc_p06_credit_scoring_mlops.config import SEED, tracking_uri
from oc_p06_credit_scoring_mlops.cost import FALSE_NEGATIVE_WEIGHT, FALSE_POSITIVE_WEIGHT

EXPERIMENT = "credit-scoring"
REQUIRED_TAGS = ("model_family", "feature_set", "imbalance_handling", "data_scope", "stage")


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
    missing = [tag for tag in REQUIRED_TAGS if tag not in tags]
    if missing:
        raise ValueError(f"missing tags: {missing}")
    mlflow.set_tracking_uri(uri or tracking_uri())
    mlflow.set_experiment(EXPERIMENT)

    true = y.to_numpy()
    refuse = (proba >= metrics["best_threshold"]).astype(int)
    fixed = {
        "seed": SEED,
        "n_rows": len(y),
        "n_features": n_features,
        "false_negative_weight": FALSE_NEGATIVE_WEIGHT,
        "false_positive_weight": FALSE_POSITIVE_WEIGHT,
    }
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({**tags, "mlflow.note.content": description})
        mlflow.set_tag("leak_suspected", str(bool(metrics.get("leak_suspected", False))).lower())
        mlflow.log_params({**fixed, **params})
        mlflow.log_metrics(
            {key: float(value) for key, value in metrics.items() if key != "leak_suspected"}
        )
        mlflow.log_figure(_roc_figure(true, proba), "roc_curve_oof.png")
        mlflow.log_figure(_confusion_figure(true, refuse), "confusion_matrix_oof.png")
    return run.info.run_id
