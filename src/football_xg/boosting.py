"""Flexible xG models (notebook 05): gradient-boosted trees and an Explainable Boosting Machine.

They get the same information as the logistic regression of notebook 05 (``WITH_VIEW``),
as raw columns: trees find curves and interactions themselves, so no splines or bands.

Gradient boosting adds trees until the model starts to learn noise. When to stop is decided
on held-out *matches* inside each training part (early stopping), so the cross-validation
folds stay untouched by that choice.
"""

from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupShuffleSplit

from football_xg.config import RANDOM_SEED
from football_xg.models import WITH_VIEW

# The logistic regression's inputs, as trees see them. The cone count is a plain number
# (a tree can split it wherever it likes, so it needs no "0/1/2/3+" bands).
TREE_NUMERIC: tuple[str, ...] = (*WITH_VIEW.linear, *WITH_VIEW.curved, "defenders_in_cone")
TREE_CATEGORIES: tuple[str, ...] = tuple(c for c in WITH_VIEW.categorical if c != "cone_band")
TREE_FLAGS: tuple[str, ...] = WITH_VIEW.flags

# Directions the model must respect, from geometry: further away never helps, more open
# goal never hurts. +1 = the goal chance can only rise with the value, -1 = only fall.
# This stops trees from learning bumps that are noise, and makes the model easier to trust.
MONOTONE: dict[str, int] = {"distance": -1, "goal_visible": 1}

# Settings shared by both boosting libraries: small learning steps, each tree sees 80% of
# the shots and of the columns (randomness that reduces overfitting).
LEARNING_RATE: float = 0.02
MAX_TREES: int = 5000
EARLY_STOPPING_ROUNDS: int = 200
EARLY_STOPPING_SHARE: float = 0.15


def tree_inputs(
    features: pd.DataFrame,
    levels: dict[str, list[str]] | None = None,
    extra_numeric: tuple[str, ...] = (),
    extra_flags: tuple[str, ...] = (),
) -> pd.DataFrame:
    """The model table's columns in the form tree models read them.

    Numbers stay numbers (missing values stay missing: the libraries learn where to send
    them), flags become 0/1, categories become pandas categoricals with a fixed level list.

    Args:
        features: The model table with the notebook-05 features.
        levels: The level list of each category. Pass the levels of the training inputs
            (``category_levels``) when preparing new rows, so a level keeps its code.
        extra_numeric: More numeric columns (e.g. the notebook-06 features).
        extra_flags: More True/False columns.

    Returns:
        One column per input, aligned with ``features``.
    """
    inputs = features[[*TREE_NUMERIC, *extra_numeric]].astype(float)
    for flag in (*TREE_FLAGS, *extra_flags):
        inputs[flag] = features[flag].astype(int)
    for category in TREE_CATEGORIES:
        known = levels[category] if levels else sorted(features[category].unique())
        inputs[category] = pd.Categorical(features[category], categories=known)
    return inputs


def category_levels(inputs: pd.DataFrame) -> dict[str, list[str]]:
    """The level list of each category column of ``tree_inputs`` output."""
    return {c: list(inputs[c].cat.categories) for c in TREE_CATEGORIES}


class EarlyStoppedBoosting(ClassifierMixin, BaseEstimator):
    """LightGBM or XGBoost, with the number of trees chosen on held-out matches.

    ``fit`` needs the match of every row (``groups``). It holds out
    ``EARLY_STOPPING_SHARE`` of the matches, adds trees until the log loss on them has not
    improved for ``EARLY_STOPPING_ROUNDS`` trees, then refits on *all* rows with the best
    number of trees.

    Args:
        library: "lightgbm" or "xgboost".
        max_leaves: LightGBM: leaves per tree. XGBoost: used as ``2 ** max_depth``
            (depth = log2 of it), so both libraries are tuned on the same scale.
        min_child_samples: Minimum shots in a leaf (LightGBM) or, for XGBoost, the
            minimum hessian weight, roughly shots × p(1-p) (``min_child_weight``).
        seed: Random seed.
    """

    def __init__(
        self,
        library: Literal["lightgbm", "xgboost"] = "lightgbm",
        max_leaves: int = 8,
        min_child_samples: int = 100,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.library = library
        self.max_leaves = max_leaves
        self.min_child_samples = min_child_samples
        self.seed = seed

    def _make(self, n_trees: int, columns: list[str]):
        constraints = [MONOTONE.get(column, 0) for column in columns]
        if self.library == "lightgbm":
            return lgb.LGBMClassifier(
                n_estimators=n_trees,
                learning_rate=LEARNING_RATE,
                num_leaves=self.max_leaves,
                min_child_samples=self.min_child_samples,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                monotone_constraints=constraints,
                random_state=self.seed,
                verbose=-1,
            )
        return xgb.XGBClassifier(
            n_estimators=n_trees,
            learning_rate=LEARNING_RATE,
            max_depth=int(np.log2(self.max_leaves)),
            # Hessian of a shot is p(1-p), about 0.09 at the 10% goal rate.
            min_child_weight=self.min_child_samples * 0.09,
            subsample=0.8,
            colsample_bytree=0.8,
            monotone_constraints=tuple(constraints),
            enable_categorical=True,
            tree_method="hist",
            eval_metric="logloss",
            random_state=self.seed,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> "EarlyStoppedBoosting":
        """Choose the number of trees on held-out matches, then refit on every row."""
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=EARLY_STOPPING_SHARE, random_state=self.seed
        )
        fit_rows, stop_rows = next(splitter.split(X, y, groups=np.asarray(groups)))
        columns = list(X.columns)
        X_fit, y_fit = X.iloc[fit_rows], y.iloc[fit_rows]
        X_stop, y_stop = X.iloc[stop_rows], y.iloc[stop_rows]
        probe = self._make(MAX_TREES, columns)
        if self.library == "lightgbm":
            probe.fit(
                X_fit,
                y_fit,
                eval_X=X_stop,
                eval_y=y_stop,
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            best = probe.best_iteration_
        else:
            probe.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
            probe.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
            best = probe.best_iteration + 1
        self.n_trees_ = int(best)
        self.model_ = self._make(self.n_trees_, columns).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilities of [no goal, goal] per row."""
        return self.model_.predict_proba(X)


def make_ebm(seed: int = RANDOM_SEED) -> ExplainableBoostingClassifier:
    """An Explainable Boosting Machine: one learned curve per input, plus the strongest pairs.

    A generalised additive model (like the logistic regression with splines) whose curves
    are learned by boosting, plus up to 10 two-variable interaction terms found
    automatically (e.g. open goal × distance). Every term can be plotted, so it stays as
    readable as the logistic regression.
    """
    return ExplainableBoostingClassifier(interactions=10, random_state=seed, n_jobs=-1)
