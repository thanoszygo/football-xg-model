"""Splitting the data and scoring probability predictions.

Every model in the project is judged by the same functions, on the same splits:
- the split keeps all shots of a match together (a match is never in train *and* test);
- scores measure probabilities (log loss, Brier score, calibration), not yes/no accuracy.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from football_xg.config import CV_FOLDS, RANDOM_SEED, TEST_SIZE
from football_xg.eda import wilson_interval

logger = logging.getLogger(__name__)


def split_by_match(
    groups: pd.Series, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED
) -> pd.Series:
    """Mark each row as test (True) or train (False), keeping every match on one side.

    Shots of the same match share players, score and weather. If a match had shots on both
    sides, the test score would flatter the model: it would have "seen" that match.

    Args:
        groups: The match of each row (``match_id``).
        test_size: Share of matches (not rows) that go to the test set.
        seed: Random seed, so the split is the same on every run.

    Returns:
        Boolean Series aligned with ``groups``: True = test set.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    _, test_rows = next(splitter.split(groups, groups=groups))
    is_test = pd.Series(False, index=groups.index)
    is_test.iloc[test_rows] = True
    return is_test


def train_test_frames(
    features: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The project's training and test sets: ``split_by_match`` applied to a model table.

    Every notebook from 05 on starts from this, so all of them use exactly the same split.

    Args:
        features: The model table; needs ``match_id``.
        test_size: Share of matches that go to the test set.
        seed: Random seed of the split.

    Returns:
        (training rows, test rows), each with a fresh 0..n-1 index.
    """
    is_test = split_by_match(features["match_id"], test_size=test_size, seed=seed)
    return features[~is_test].reset_index(drop=True), features[is_test].reset_index(drop=True)


def score_predictions(y: pd.Series, p: pd.Series | np.ndarray) -> dict[str, float]:
    """The scores used for every model.

    - ``log_loss``: average penalty for the probability given to what happened; punishes
      confident mistakes hardest. Lower is better. The main score.
    - ``brier``: average squared gap between probability and outcome (0/1). Lower is better.
    - ``auc``: chance that a random goal got a higher xG than a random non-goal. Measures
      ranking only, not whether the probabilities are right. Higher is better.
    - ``predicted_goals`` / ``actual_goals``: equal for a model that is right on average.

    Args:
        y: True/False outcomes.
        p: Predicted goal probabilities.

    Returns:
        Score name -> value.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p),
        "predicted_goals": float(p.sum()),
        "actual_goals": float(y.sum()),
    }


def grouped_folds(
    y: pd.Series, groups: pd.Series, n_splits: int = CV_FOLDS, seed: int = RANDOM_SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cross-validation folds that keep matches together and have similar goal rates.

    Args:
        y: True/False outcomes (used to balance the goal rate across folds).
        groups: The match of each row.
        n_splits: Number of folds.
        seed: Random seed for the shuffle.

    Returns:
        A list of (train positions, validation positions), one pair per fold.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def cross_validate(
    model: ClassifierMixin,
    features: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    groups: pd.Series | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Fit a fresh copy of the model on each fold's training part and predict the rest.

    Every row gets exactly one "out-of-fold" prediction, made by a model that never saw
    its match. Scoring those predictions estimates performance on new matches.

    Args:
        model: An unfitted scikit-learn classifier or pipeline.
        features: Model inputs, one row per shot.
        y: True/False outcomes.
        folds: Output of ``grouped_folds``.
        groups: The match of each row, passed on to ``fit`` for models that hold out
            matches internally (``boosting.EarlyStoppedBoosting``). Leave out otherwise.

    Returns:
        The out-of-fold goal probabilities (aligned with ``y``), and one row of scores per
        fold (see ``score_predictions``).
    """
    predictions = pd.Series(np.nan, index=y.index, name="xg")
    fold_scores = []
    for fold, (train, valid) in enumerate(folds, start=1):
        fit_params = {} if groups is None else {"groups": groups.iloc[train]}
        fitted = clone(model).fit(features.iloc[train], y.iloc[train], **fit_params)
        p = fitted.predict_proba(features.iloc[valid])[:, 1]
        predictions.iloc[valid] = p
        fold_scores.append({"fold": fold, **score_predictions(y.iloc[valid], p)})
    logger.info("Cross-validated %s on %d folds", type(model).__name__, len(folds))
    return predictions, pd.DataFrame(fold_scores).set_index("fold")


def score_folds(
    y: pd.Series, p: pd.Series | np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
) -> pd.DataFrame:
    """Per-fold scores of predictions that already exist (e.g. StatsBomb's xG, or a blend).

    The same table ``cross_validate`` returns for a model it fits, so both can go into
    ``summarise_folds`` together.

    Args:
        y: Goal (1) or not (0).
        p: Predictions for the same rows.
        folds: The folds of ``grouped_folds``; only the validation rows are used.

    Returns:
        One row per fold (index ``fold``, from 1), one column per score.
    """
    p = pd.Series(np.asarray(p, float), index=y.index)
    return pd.DataFrame(
        [score_predictions(y.iloc[valid], p.iloc[valid]) for _, valid in folds],
        index=pd.Index(range(1, len(folds) + 1), name="fold"),
    )


def summarise_folds(fold_scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and fold-to-fold standard deviation of each score, one row per model.

    Args:
        fold_scores: Model name -> the per-fold table returned by ``cross_validate``.

    Returns:
        Columns ``log_loss``, ``log_loss_sd``, ``brier``, ``brier_sd``, ``auc``, ``auc_sd``.
    """
    rows = {}
    for name, table in fold_scores.items():
        row = {}
        for score in ("log_loss", "brier", "auc"):
            row[score] = table[score].mean()
            row[f"{score}_sd"] = table[score].std()
        rows[name] = row
    return pd.DataFrame(rows).T


def calibration_table(y: pd.Series, p: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs actual goal rate in groups of shots with similar predictions.

    Shots are sorted by predicted xG and cut into ``n_bins`` groups of (almost) equal size.
    A calibrated model has, in every group, an actual goal rate close to its average xG.

    Args:
        y: True/False outcomes.
        p: Predicted goal probabilities.
        n_bins: Number of groups.

    Returns:
        One row per group: ``shots``, ``mean_xg``, ``goal_rate``, ``ci_low``, ``ci_high``
        (95% Wilson interval of the actual goal rate).
    """
    # Rank first, so ties in p (e.g. many identical baseline predictions) cannot make
    # qcut fail on duplicate edges.
    bins = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    frame = pd.DataFrame(
        {"y": np.asarray(y, dtype=int), "p": np.asarray(p), "bin": bins.to_numpy()}
    )
    grouped = frame.groupby("bin")
    table = pd.DataFrame(
        {
            "shots": grouped.size(),
            "mean_xg": grouped["p"].mean(),
            "goals": grouped["y"].sum(),
        }
    )
    table["goal_rate"] = table["goals"] / table["shots"]
    table["ci_low"], table["ci_high"] = wilson_interval(table["goals"], table["shots"])
    return table


def calibration_error(y: pd.Series, p: pd.Series | np.ndarray, n_bins: int = 10) -> float:
    """Average gap between predicted xG and the actual goal rate (expected calibration error).

    The shots are cut into ``n_bins`` groups as in ``calibration_table``; the gap of each
    group is weighted by its number of shots. 0 = perfectly calibrated; 0.01 = predictions
    are off by one percentage point on average.
    """
    table = calibration_table(y, pd.Series(np.asarray(p)), n_bins)
    gaps = (table["mean_xg"] - table["goal_rate"]).abs()
    return float((gaps * table["shots"]).sum() / table["shots"].sum())


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm's correction of p-values for testing several hypotheses at once.

    Comparing 7 models with the benchmark is 7 tests: at the 5% level, one of them could
    look "significant" by luck alone. Holm's method raises the p-values so the chance of
    *any* false alarm stays at 5%: the smallest is multiplied by the number of tests, the
    next by one less, and so on (never decreasing, never above 1).

    Args:
        p_values: One p-value per test.

    Returns:
        The adjusted p-values, in the same order.
    """
    order = p_values.sort_values()
    factors = np.arange(len(order), 0, -1)
    adjusted = np.minimum(1.0, np.maximum.accumulate(order.to_numpy() * factors))
    return pd.Series(adjusted, index=order.index).reindex(p_values.index)


def goals_minus_xg_by_group(
    groups: pd.Series, y: pd.Series, p: pd.Series | np.ndarray, z: float = 1.96
) -> pd.DataFrame:
    """Does a model already know about a feature? Goals minus xG per 100 shots, by group.

    If the model already uses the information a feature carries, every group scores about
    as many goals as its xG says. A group whose interval misses zero is one the model
    mis-rates: the feature has something new to add. The interval comes from the binomial
    variance of the predictions, ±z × √Σp(1−p), per 100 shots.

    Example: 400 shots with xG 0.10 each should give 40 goals; 50 goals is +2.5 per 100 shots.

    Args:
        groups: The group of each shot (e.g. a band of the feature); missing = left out.
        y: Goal (1) or not (0), aligned with ``groups``.
        p: The model's xG for the same shots.
        z: z-value of the interval.

    Returns:
        One row per group, in the groups' own order: ``shots``, ``goals``, ``xg``,
        ``goals_minus_xg_per_100``, ``ci_low``, ``ci_high`` and ``mis_rated``.
    """
    frame = pd.DataFrame(
        {
            "group": groups.reset_index(drop=True),
            "y": np.asarray(y, float),
            "p": np.asarray(p, float),
        }
    )
    frame["v"] = frame["p"] * (1 - frame["p"])
    summary = frame.groupby("group", observed=True).agg(
        shots=("y", "size"), goals=("y", "sum"), xg=("p", "sum"), v=("v", "sum")
    )
    gap = (summary["goals"] - summary["xg"]) / summary["shots"] * 100
    half = z * np.sqrt(summary["v"]) / summary["shots"] * 100
    table = summary[["shots", "goals", "xg"]].assign(
        goals_minus_xg_per_100=gap, ci_low=gap - half, ci_high=gap + half
    )
    table["mis_rated"] = (table["ci_low"] > 0) | (table["ci_high"] < 0)
    return table


def feature_check(
    ideas: dict[str, pd.Series], y: pd.Series, p: pd.Series | np.ndarray
) -> pd.DataFrame:
    """One line per idea: does the model mis-rate any of its groups, and where most?

    Summarises ``goals_minus_xg_by_group`` for several candidate features at once, so the
    decision "worth testing or not" fits in one small table.

    Args:
        ideas: Idea name -> the group of each shot (aligned with ``y``; missing = unknown).
        y: Goal (1) or not (0).
        p: The model's xG for the same shots.

    Returns:
        One row per idea: ``groups_mis_rated`` (e.g. "2 of 4"), ``biggest_gap_group``, its
        ``shots``, ``goals_minus_xg_per_100``, ``ci_low``, ``ci_high``, and ``verdict``.
    """
    p = pd.Series(np.asarray(p, float), index=y.index)
    rows = {}
    for idea, groups in ideas.items():
        known = groups.notna()
        table = goals_minus_xg_by_group(groups[known], y[known], p[known])
        worst = table["goals_minus_xg_per_100"].abs().idxmax()
        mis_rated = int(table["mis_rated"].sum())
        rows[idea] = {
            "groups_mis_rated": f"{mis_rated} of {len(table)}",
            "biggest_gap_group": worst,
            **table.loc[worst, ["shots", "goals_minus_xg_per_100", "ci_low", "ci_high"]],
            "verdict": "mis-rated: test it" if mis_rated else "already rated right",
        }
    numbers = {"goals_minus_xg_per_100": float, "ci_low": float, "ci_high": float}
    return pd.DataFrame(rows).T.astype({"shots": int, **numbers})


def drop_one_scores(
    make_model: Callable[[list[str] | None], ClassifierMixin],
    variables: list[str],
    features: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """How much worse does the model predict without each variable? (cross-validated)

    The prediction-side companion of a significance test: a variable can be "significant"
    with 28,000 shots and still add almost nothing to the predictions, or the reverse.

    Args:
        make_model: Builds an unfitted model; called with ``None`` for the full model and
            with ``[variable]`` for the model without that variable.
        variables: The variables to try removing.
        features: Model inputs.
        y: True/False outcomes.
        folds: Output of ``grouped_folds``.

    Returns:
        One row per variable: ``log_loss_increase`` (mean over folds of log loss without
        the variable minus with it; positive = the variable helps) and ``folds_helped``
        (in how many folds the full model was better).
    """
    _, full = cross_validate(make_model(None), features, y, folds)
    rows = {}
    for variable in variables:
        _, reduced = cross_validate(make_model([variable]), features, y, folds)
        increase = reduced["log_loss"] - full["log_loss"]
        rows[variable] = {
            "log_loss_increase": increase.mean(),
            "folds_helped": int((increase > 0).sum()),
        }
    return pd.DataFrame(rows).T.astype({"folds_helped": int})


def _shot_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Log loss of each single shot (clipped, so a 0 or 1 prediction stays finite)."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_differences(
    y: pd.Series,
    p_a: pd.Series | np.ndarray,
    p_b: pd.Series | np.ndarray,
    groups: pd.Series,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Log loss of model B minus model A, recomputed on ``n_boot`` redraws of whole matches.

    Matches are drawn with replacement (shots of one match are related, so they stay
    together); both models are scored on the same redrawn shots (a paired comparison).

    Returns:
        ``n_boot`` differences (negative = B is better).
    """
    outcome = np.asarray(y, dtype=float)
    gap = _shot_log_loss(outcome, np.asarray(p_b, dtype=float)) - _shot_log_loss(
        outcome, np.asarray(p_a, dtype=float)
    )
    codes, _ = pd.factorize(np.asarray(groups))
    gap_per_match = np.bincount(codes, weights=gap)
    shots_per_match = np.bincount(codes)
    n_matches = len(shots_per_match)
    rng = np.random.default_rng(seed)
    # Each redraw: how many times every match is picked (a multinomial count per match).
    picks = rng.multinomial(n_matches, np.full(n_matches, 1 / n_matches), size=n_boot)
    return (picks @ gap_per_match) / (picks @ shots_per_match)


def paired_bootstrap(
    y: pd.Series,
    p_a: pd.Series | np.ndarray,
    p_b: pd.Series | np.ndarray,
    groups: pd.Series,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Is model B's log loss really lower than model A's, or could it be luck?

    Summarises ``bootstrap_differences``: the observed difference, its 95% interval, and a
    two-sided p-value for "no difference" (twice the share of redraws on the losing side).

    Args:
        y: True/False outcomes.
        p_a, p_b: Goal probabilities of the two models for the same shots.
        groups: The match of each shot.
        n_boot: Number of bootstrap redraws.
        seed: Random seed.

    Returns:
        ``difference`` (log loss of B minus A; negative = B is better), ``ci_low``,
        ``ci_high``, ``p_value`` and ``share_b_better`` (share of redraws B won).
    """
    outcome = np.asarray(y, dtype=float)
    observed = _shot_log_loss(outcome, np.asarray(p_b, dtype=float)) - _shot_log_loss(
        outcome, np.asarray(p_a, dtype=float)
    )
    differences = bootstrap_differences(y, p_a, p_b, groups, n_boot, seed)
    share_b_better = float((differences < 0).mean())
    return {
        "difference": float(observed.mean()),
        "ci_low": float(np.quantile(differences, 0.025)),
        "ci_high": float(np.quantile(differences, 0.975)),
        "p_value": float(min(1.0, 2 * min(share_b_better, 1 - share_b_better))),
        "share_b_better": share_b_better,
    }
