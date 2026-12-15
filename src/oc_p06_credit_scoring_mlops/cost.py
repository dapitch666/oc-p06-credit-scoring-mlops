"""Business cost of credit decisions."""

import numpy as np

FALSE_NEGATIVE_WEIGHT = 10.0
FALSE_POSITIVE_WEIGHT = 1.0


def as_binary(values: object, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must hold only 0 and 1")
    return array.astype(np.int8)


def business_cost(
    y_true: object,
    y_pred: object,
    fn_weight: float = FALSE_NEGATIVE_WEIGHT,
    fp_weight: float = FALSE_POSITIVE_WEIGHT,
) -> float:
    """Return the cost per application, a false negative weighing 10 false positives."""
    true = as_binary(y_true, "y_true")
    pred = as_binary(y_pred, "y_pred")
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(true) == 0:
        raise ValueError("no application to score")
    false_negatives = np.sum((true == 1) & (pred == 0))
    false_positives = np.sum((true == 0) & (pred == 1))
    return float((fn_weight * false_negatives + fp_weight * false_positives) / len(true))
