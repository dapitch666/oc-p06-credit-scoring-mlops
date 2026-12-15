"""Decision threshold search on predicted probabilities."""

import numpy as np

from oc_p06_credit_scoring_mlops.cost import (
    FALSE_NEGATIVE_WEIGHT,
    FALSE_POSITIVE_WEIGHT,
    as_binary,
)


def best_threshold(
    y_true: object,
    proba: object,
    fn_weight: float = FALSE_NEGATIVE_WEIGHT,
    fp_weight: float = FALSE_POSITIVE_WEIGHT,
) -> tuple[float, float]:
    """Return the threshold and cost per application of the cheapest rule 'refuse if proba >= t'."""
    true = as_binary(y_true, "y_true")
    scores = np.asarray(proba, dtype=float)
    if scores.ndim != 1 or len(scores) != len(true):
        raise ValueError("y_true and proba must be one-dimensional and of the same length")
    if len(true) == 0:
        raise ValueError("no application to score")
    if np.isnan(scores).any():
        raise ValueError("proba holds missing values")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_true = true[order]
    refused_defaults = np.cumsum(sorted_true)
    refused_good = np.cumsum(1 - sorted_true)
    # Only cuts between distinct scores are valid: tied applications get the same decision.
    last_of_group = np.append(sorted_scores[1:] != sorted_scores[:-1], True)

    total_defaults = int(true.sum())
    false_negatives = np.concatenate(([total_defaults], total_defaults - refused_defaults))
    false_positives = np.concatenate(([0], refused_good))
    valid = np.concatenate(([True], last_of_group))
    costs = (fn_weight * false_negatives + fp_weight * false_positives) / len(true)
    costs = np.where(valid, costs, np.inf)

    # The first minimum is the cut that refuses the fewest applications.
    cut = int(np.argmin(costs))
    if cut == 0:
        threshold = float(sorted_scores[0]) + 1e-9
    elif cut == len(sorted_scores):
        threshold = float(sorted_scores[-1])
    else:
        threshold = float((sorted_scores[cut - 1] + sorted_scores[cut]) / 2)
    return threshold, float(costs[cut])
