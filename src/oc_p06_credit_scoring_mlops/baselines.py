"""Reference models: a prior-probability dummy and a credit-analyst rule."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted

from oc_p06_credit_scoring_mlops.threshold import best_threshold

RULE_THRESHOLD = 0.5
SCORE_COLUMN = "EXT_SOURCE_MEAN"


def make_dummy() -> DummyClassifier:
    """Return a classifier that predicts the default rate for every application."""
    return DummyClassifier(strategy="prior")


def _incident(X: pd.DataFrame) -> np.ndarray:
    """Flag a recent late installment, a recent late POS or cash payment, or an active overdue."""
    flags = (
        (X["INSTAL_RECENT_LATE_SHARE"] > 0)
        | (X["POS_RECENT_LATE_SHARE"] > 0)
        | (X["BUREAU_ACTIVE_CREDIT_DAY_OVERDUE_MAX"] > 0)
    )
    # A missing value compares as False: no history in the window means no incident.
    return flags.to_numpy(dtype=bool)


def _score_threshold(score: np.ndarray, y: np.ndarray) -> float:
    """Return the mean score at or below which refusing is cheapest, on rows with a score."""
    known = ~np.isnan(score)
    if not known.any():
        raise ValueError("a group has no row with an external score")
    risk_threshold, _ = best_threshold(y[known], 1 - score[known])
    return 1 - risk_threshold


class BusinessRule(ClassifierMixin, BaseEstimator):
    """Credit-analyst reference rule that refuses on a low mean external score.

    The rule refuses an application when EXT_SOURCE_MEAN is at or below a threshold. A client
    with a recent payment incident (a late installment in INSTAL_RECENT_LATE_SHARE, a late
    POS or cash payment in POS_RECENT_LATE_SHARE, or an active bureau credit with overdue days)
    gets a threshold of its own, which fit expects to be stricter. Both thresholds are the
    only learned values. fit finds each with best_threshold on the training rows of its group,
    so the validation fold never chooses them. An application without any external score is
    never refused.
    """

    def fit(self, X: pd.DataFrame, y: object) -> "BusinessRule":
        """Learn the score thresholds of clients without and with an incident."""
        target = np.asarray(y)
        score = X[SCORE_COLUMN].to_numpy(dtype=float)
        incident = _incident(X)
        self.classes_ = np.array([0, 1])
        self.clean_threshold_ = _score_threshold(score[~incident], target[~incident])
        self.incident_threshold_ = _score_threshold(score[incident], target[incident])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probabilities of 0 or 1, 1 meaning refusal."""
        check_is_fitted(self, ["clean_threshold_", "incident_threshold_"])
        score = X[SCORE_COLUMN].to_numpy(dtype=float)
        threshold = np.where(_incident(X), self.incident_threshold_, self.clean_threshold_)
        # NaN compares as False, so a missing score is never refused.
        refuse = (score <= threshold).astype(float)
        return np.column_stack([1 - refuse, refuse])
