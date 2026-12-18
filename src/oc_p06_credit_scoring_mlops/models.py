"""Boosted classifiers that stop early on a split of their own training rows."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from oc_p06_credit_scoring_mlops.config import SEED

MISSING_CATEGORY = "missing"


def inner_split(y: object, size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the fit rows and the early-stopping rows, stratified on the target."""
    target = np.asarray(y)
    return train_test_split(
        np.arange(len(target)), test_size=size, stratify=target, random_state=seed
    )


def _take(X: pd.DataFrame | np.ndarray, rows: np.ndarray) -> pd.DataFrame | np.ndarray:
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]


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
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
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
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.class_weight = class_weight
        self.validation_size = validation_size
        self.patience = patience
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: object) -> "EarlyStoppingLGBM":
        """Fit on most rows and stop when the AUC of the remaining rows stops improving."""
        target = pd.Series(np.asarray(y))
        fit_rows, stop_rows = inner_split(target, self.validation_size, self.seed)
        self.model_ = LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            min_split_gain=self.min_split_gain,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            class_weight=self.class_weight,
            metric="auc",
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


class EarlyStoppingXGB(ClassifierMixin, BaseEstimator):
    """XGBoost that picks its number of trees on a stratified split of its training rows."""

    def __init__(
        self,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        colsample_bytree: float = 0.5,
        validation_size: float = 0.1,
        patience: int = 100,
        n_jobs: int = 6,
        seed: int = SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.colsample_bytree = colsample_bytree
        self.validation_size = validation_size
        self.patience = patience
        self.n_jobs = n_jobs
        self.seed = seed

    def fit(self, X: pd.DataFrame | np.ndarray, y: object) -> "EarlyStoppingXGB":
        """Fit on most rows and stop when the AUC of the remaining rows stops improving."""
        target = np.asarray(y)
        fit_rows, stop_rows = inner_split(target, self.validation_size, self.seed)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            colsample_bytree=self.colsample_bytree,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=self.patience,
            n_jobs=self.n_jobs,
            random_state=self.seed,
        )
        self.model_.fit(
            _take(X, fit_rows),
            target[fit_rows],
            eval_set=[(_take(X, stop_rows), target[stop_rows])],
            verbose=False,
        )
        self.classes_ = self.model_.classes_
        self.n_trees_ = int(self.model_.best_iteration) + 1
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return the class probabilities from the trees kept by early stopping."""
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X, iteration_range=(0, self.n_trees_))


class EarlyStoppingCatBoost(ClassifierMixin, BaseEstimator):
    """CatBoost with native categories that picks its trees on a split of its training rows.

    CatBoost refuses a missing value in a category column, so the categories become strings
    and a missing one becomes its own category.
    """

    def __init__(
        self,
        iterations: int = 2000,
        learning_rate: float = 0.05,
        depth: int = 6,
        validation_size: float = 0.1,
        patience: int = 100,
        thread_count: int = 6,
        seed: int = SEED,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.validation_size = validation_size
        self.patience = patience
        self.thread_count = thread_count
        self.seed = seed

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in self.category_columns_:
            values = X[column].astype("object")
            X[column] = values.where(values.notna(), MISSING_CATEGORY).astype(str)
        return X

    def fit(self, X: pd.DataFrame, y: object) -> "EarlyStoppingCatBoost":
        """Fit on most rows and stop when the AUC of the remaining rows stops improving."""
        target = np.asarray(y)
        self.category_columns_ = list(
            X.select_dtypes(include=["category", "object", "string"]).columns
        )
        prepared = self._prepare(X)
        fit_rows, stop_rows = inner_split(target, self.validation_size, self.seed)
        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            eval_metric="AUC",
            od_type="Iter",
            od_wait=self.patience,
            thread_count=self.thread_count,
            random_seed=self.seed,
            cat_features=self.category_columns_,
            verbose=0,
            allow_writing_files=False,
        )
        self.model_.fit(
            prepared.iloc[fit_rows],
            target[fit_rows],
            eval_set=(prepared.iloc[stop_rows], target[stop_rows]),
            use_best_model=True,
        )
        self.classes_ = np.asarray(self.model_.classes_)
        self.n_trees_ = int(self.model_.get_best_iteration()) + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the class probabilities from the trees kept by early stopping."""
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(self._prepare(X))
