"""LightGBM classifier that stops early on a split of its own training rows."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from oc_p06_credit_scoring_mlops.config import SEED


class EarlyStoppingLGBM(ClassifierMixin, BaseEstimator):
    """LightGBM that picks its number of trees on a stratified split of the rows it is fitted on.

    The inner split comes from the training fold only, so the validation fold never chooses
    the number of trees.
    """

    def __init__(
        self,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        num_leaves: int = 54,
        max_depth: int = 10,
        colsample_bytree: float = 0.5,
        reg_alpha: float = 0.4,
        reg_lambda: float = 0.5,
        min_split_gain: float = 0.02,
        class_weight: str | None = None,
        validation_size: float = 0.1,
        patience: int = 100,
        seed: int = SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_split_gain = min_split_gain
        self.class_weight = class_weight
        self.validation_size = validation_size
        self.patience = patience
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: object) -> "EarlyStoppingLGBM":
        """Fit on most rows and stop when the AUC of the remaining rows stops improving."""
        target = pd.Series(np.asarray(y))
        fit_rows, stop_rows = train_test_split(
            np.arange(len(target)),
            test_size=self.validation_size,
            stratify=target,
            random_state=self.seed,
        )
        self.model_ = LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            min_split_gain=self.min_split_gain,
            class_weight=self.class_weight,
            random_state=self.seed,
            verbose=-1,
        )
        self.model_.fit(
            X.iloc[fit_rows],
            target.iloc[fit_rows],
            eval_X=X.iloc[stop_rows],
            eval_y=target.iloc[stop_rows],
            eval_metric="auc",
            callbacks=[early_stopping(self.patience, verbose=False)],
        )
        self.classes_ = self.model_.classes_
        self.n_trees_ = int(self.model_.best_iteration_ or self.n_estimators)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the class probabilities from the trees kept by early stopping."""
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)
