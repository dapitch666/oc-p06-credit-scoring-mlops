"""Cross-validated evaluation with out-of-fold predictions and the business cost."""

import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from oc_p06_credit_scoring_mlops.config import SEED
from oc_p06_credit_scoring_mlops.cost import business_cost
from oc_p06_credit_scoring_mlops.threshold import best_threshold

LEAK_AUC = 0.82
N_SPLITS = 5
NON_FEATURES = ("SK_ID_CURR", "TARGET", "IS_HOLDOUT")


@dataclass(frozen=True)
class OofResult:
    """Out-of-fold probabilities with the fold of each row and the per-fold timings and AUCs."""

    proba: np.ndarray
    folds: np.ndarray
    fit_seconds: list[float]
    train_auc: list[float]
    validation_auc: list[float]


def development_rows(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the features and target of the train rows outside the holdout set."""
    missing = [column for column in NON_FEATURES if column not in train]
    if missing:
        raise ValueError(f"train table lacks the columns {missing}")
    development = train[~train["IS_HOLDOUT"].astype(bool)].reset_index(drop=True)
    return development.drop(columns=list(NON_FEATURES)), development["TARGET"].astype("int8")


def stratified_sample(
    X: pd.DataFrame, y: pd.Series, n: int, seed: int = SEED
) -> tuple[pd.DataFrame, pd.Series]:
    """Return n rows with the same default rate, for development on a small table."""
    if n <= 0:
        raise ValueError("n must be positive")
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    if n >= len(X):
        return X, y
    kept, _ = train_test_split(np.arange(len(X)), train_size=n, random_state=seed, stratify=y)
    kept = np.sort(kept)
    return X.iloc[kept].reset_index(drop=True), y.iloc[kept].reset_index(drop=True)


def cross_validate_oof(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> OofResult:
    """Fit a fresh clone per stratified fold and return the out-of-fold probabilities."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    proba = np.full(len(X), np.nan)
    folds = np.full(len(X), -1, dtype=np.int8)
    seconds, train_auc, validation_auc = [], [], []
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for number, (fit_rows, validation_rows) in enumerate(splitter.split(X, y)):
        model = clone(estimator)
        start = time.perf_counter()
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        seconds.append(time.perf_counter() - start)
        proba[validation_rows] = model.predict_proba(X.iloc[validation_rows])[:, 1]
        folds[validation_rows] = number
        train_auc.append(
            roc_auc_score(y.iloc[fit_rows], model.predict_proba(X.iloc[fit_rows])[:, 1])
        )
        validation_auc.append(roc_auc_score(y.iloc[validation_rows], proba[validation_rows]))
    return OofResult(proba, folds, seconds, train_auc, validation_auc)


def _crossfit_cost(y: np.ndarray, result: OofResult) -> float:
    """Cost when each fold uses the threshold chosen on the other folds' predictions."""
    refuse = np.zeros(len(y), dtype=int)
    for number in np.unique(result.folds):
        inside = result.folds == number
        threshold, _ = best_threshold(y[~inside], result.proba[~inside])
        refuse[inside] = result.proba[inside] >= threshold
    return business_cost(y, refuse)


def summarize(
    y: pd.Series, result: OofResult, threshold: float | None = None
) -> dict[str, float | bool]:
    """Return the metrics of a run, with the best threshold unless a fixed one is given."""
    true = y.to_numpy()
    if threshold is None:
        threshold, cost = best_threshold(true, result.proba)
        crossfit = _crossfit_cost(true, result)
    else:
        cost = crossfit = business_cost(true, result.proba >= threshold)
    refuse = (result.proba >= threshold).astype(int)
    auc = float(roc_auc_score(true, result.proba))
    leak = auc > LEAK_AUC
    if leak:
        warnings.warn(
            f"out-of-fold AUC {auc:.3f} is above {LEAK_AUC}: suspect a leak", stacklevel=2
        )
    return {
        "business_cost": cost,
        "cost_crossfit": crossfit,
        "best_threshold": float(threshold),
        "roc_auc": auc,
        "recall": float(recall_score(true, refuse, zero_division=0)),
        "precision": float(precision_score(true, refuse, zero_division=0)),
        "accuracy": float(accuracy_score(true, refuse)),
        "f1": float(f1_score(true, refuse, zero_division=0)),
        "train_auc": float(np.mean(result.train_auc)),
        "validation_auc": float(np.mean(result.validation_auc)),
        "fit_time_mean_s": float(np.mean(result.fit_seconds)),
        "fit_time_total_s": float(np.sum(result.fit_seconds)),
        "leak_suspected": leak,
    }
