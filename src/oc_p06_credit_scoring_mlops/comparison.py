"""Paired fold-by-fold comparison of logged runs, and the twins of a feature."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from oc_p06_credit_scoring_mlops.cost import business_cost
from oc_p06_credit_scoring_mlops.evaluation import fold_ids
from oc_p06_credit_scoring_mlops.threshold import best_threshold
from oc_p06_credit_scoring_mlops.tracking import load_oof_proba

MEASURES = ("auc", "cost")


def fold_scores(y: object, proba: object, folds: object) -> pd.DataFrame:
    """Return the AUC and the cross-fitted cost of each fold, one row per fold.

    The cost of a fold uses the threshold chosen on the predictions of the other folds.
    """
    true, scores, fold = np.asarray(y), np.asarray(proba, dtype=float), np.asarray(folds)
    if not len(true) == len(scores) == len(fold):
        raise ValueError("y, proba and folds must have the same length")
    numbers = np.unique(fold)
    if len(numbers) < 2:
        raise ValueError("at least two folds are needed")
    rows = {}
    for number in numbers:
        inside = fold == number
        if len(np.unique(true[inside])) < 2:
            raise ValueError(f"fold {number} holds a single class")
        threshold, _ = best_threshold(true[~inside], scores[~inside])
        rows[number] = {
            "auc": float(roc_auc_score(true[inside], scores[inside])),
            "cost": business_cost(true[inside], scores[inside] >= threshold),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fold")


def paired_difference(scores: Mapping[str, pd.DataFrame], reference: str) -> pd.DataFrame:
    """Compare each model to the reference fold by fold, with the standard error.

    The difference is the model minus the reference. A fold is worse when the AUC is lower
    or the cost is higher. The result has one row per model and measure.
    """
    if reference not in scores:
        raise ValueError(f"reference {reference!r} is not among the models")
    base = scores[reference]
    rows = []
    for name, table in scores.items():
        if name == reference:
            continue
        if not table.index.equals(base.index):
            raise ValueError(f"{name!r} was not scored on the same folds as the reference")
        for measure in MEASURES:
            difference = (table[measure] - base[measure]).to_numpy()
            worse = difference < 0 if measure == "auc" else difference > 0
            rows.append(
                {
                    "model": name,
                    "measure": measure,
                    "difference": float(difference.mean()),
                    "standard_error": float(difference.std(ddof=1) / np.sqrt(len(difference))),
                    "folds_worse": int(worse.sum()),
                    "per_fold": tuple(float(value) for value in difference),
                }
            )
    return pd.DataFrame(rows)


def load_fold_scores(
    runs: pd.DataFrame, y: pd.Series, uri: str | None = None
) -> dict[str, pd.DataFrame]:
    """Return the fold scores of each run, from its logged out-of-fold probabilities.

    runs is indexed by the name to show and holds a run_id column. The folds are the ones
    cross_validate_oof draws from y.
    """
    folds = fold_ids(y)
    result = {}
    for name, run_id in runs["run_id"].items():
        proba = load_oof_proba(run_id, uri)
        if len(proba) != len(y):
            raise ValueError(f"run {name!r} logged {len(proba)} predictions for {len(y)} rows")
        result[name] = fold_scores(y.to_numpy(), proba, folds)
    return result


def twin_features(
    X: pd.DataFrame,
    candidates: Sequence[str],
    references: Sequence[str],
    threshold: float = 0.9,
) -> pd.DataFrame:
    """Return the reference feature with the highest rank correlation to each candidate.

    A candidate is a duplicate when that correlation, in absolute value, is above the threshold.
    Only numeric references are compared, and a candidate is never its own twin.
    """
    missing = [name for name in [*candidates, *references] if name not in X]
    if missing:
        raise ValueError(f"columns absent from X: {missing[:5]}")
    numeric = X.select_dtypes(include="number").columns
    pool = [name for name in references if name in numeric]
    ranks = X[[*dict.fromkeys([*candidates, *pool])]].rank()
    rows = []
    for candidate in candidates:
        if candidate not in numeric:
            raise ValueError(f"candidate {candidate!r} is not numeric")
        others = [name for name in pool if name != candidate]
        correlation = ranks[others].corrwith(ranks[candidate]).abs().dropna()
        twin = correlation.idxmax() if len(correlation) else None
        value = float(correlation.max()) if len(correlation) else np.nan
        rows.append(
            {
                "feature": candidate,
                "twin": twin,
                "correlation": value,
                "duplicate": bool(value > threshold),
            }
        )
    return pd.DataFrame(rows)
