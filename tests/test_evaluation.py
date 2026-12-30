"""Tests for football_xg.evaluation: splits keep matches together, scores are correct."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from football_xg.evaluation import (
    bootstrap_differences,
    calibration_error,
    calibration_table,
    cross_validate,
    drop_one_scores,
    feature_check,
    goals_minus_xg_by_group,
    grouped_folds,
    holm_adjust,
    paired_bootstrap,
    score_folds,
    score_predictions,
    split_by_match,
    summarise_folds,
    train_test_frames,
)


def test_split_by_match_keeps_each_match_on_one_side() -> None:
    groups = pd.Series(np.repeat(np.arange(50), 4))
    is_test = split_by_match(groups, test_size=0.2, seed=1)
    sides_per_match = is_test.groupby(groups).nunique()
    assert (sides_per_match == 1).all()
    assert groups[is_test].nunique() == 10


def test_split_by_match_is_reproducible() -> None:
    groups = pd.Series(np.repeat(np.arange(30), 3))
    pd.testing.assert_series_equal(split_by_match(groups, seed=7), split_by_match(groups, seed=7))


def test_score_predictions_known_values() -> None:
    y = pd.Series([True, False])
    scores = score_predictions(y, np.array([0.8, 0.2]))
    # log loss: -(log 0.8 + log 0.8) / 2; Brier: (0.2² + 0.2²) / 2.
    assert scores["log_loss"] == pytest.approx(-math.log(0.8))
    assert scores["brier"] == pytest.approx(0.04)
    assert scores["auc"] == 1.0
    assert scores["predicted_goals"] == pytest.approx(1.0)
    assert scores["actual_goals"] == 1.0


def test_grouped_folds_never_split_a_match(model_table: pd.DataFrame) -> None:
    folds = grouped_folds(model_table["is_goal"], model_table["match_id"], n_splits=4, seed=0)
    assert len(folds) == 4
    seen = []
    for train, valid in folds:
        train_matches = set(model_table["match_id"].iloc[train])
        valid_matches = set(model_table["match_id"].iloc[valid])
        assert not train_matches & valid_matches
        seen.extend(valid)
    # Every row is predicted exactly once.
    assert sorted(seen) == list(range(len(model_table)))


def test_cross_validate_predicts_every_row_once(model_table: pd.DataFrame) -> None:
    y = model_table["is_goal"]
    folds = grouped_folds(y, model_table["match_id"], n_splits=4, seed=0)
    predictions, scores = cross_validate(DummyClassifier(strategy="prior"), model_table, y, folds)
    assert predictions.notna().all()
    assert list(scores.index) == [1, 2, 3, 4]
    # The "average rate" model predicts each fold's training goal rate.
    train, valid = folds[0]
    assert predictions.iloc[valid].unique() == pytest.approx([y.iloc[train].mean()])


def test_summarise_folds_gives_mean_and_spread() -> None:
    scores = pd.DataFrame({"log_loss": [0.2, 0.4], "brier": [0.1, 0.1], "auc": [0.7, 0.9]})
    summary = summarise_folds({"m": scores})
    assert summary.loc["m", "log_loss"] == pytest.approx(0.3)
    assert summary.loc["m", "brier_sd"] == pytest.approx(0.0)
    assert summary.loc["m", "auc_sd"] == pytest.approx(np.std([0.7, 0.9], ddof=1))


def test_calibration_table_groups_by_predicted_xg() -> None:
    p = pd.Series([0.1] * 4 + [0.9] * 4)
    y = pd.Series([False, False, False, True, True, True, True, False])
    table = calibration_table(y, p, n_bins=2)
    assert table["shots"].tolist() == [4, 4]
    assert table["mean_xg"].tolist() == pytest.approx([0.1, 0.9])
    assert table["goal_rate"].tolist() == pytest.approx([0.25, 0.75])
    assert (table["ci_low"] <= table["goal_rate"]).all()
    assert (table["goal_rate"] <= table["ci_high"]).all()


def test_calibration_table_handles_identical_predictions() -> None:
    # Many equal predictions must not break the equal-size grouping.
    table = calibration_table(pd.Series([True, False] * 10), pd.Series([0.5] * 20), n_bins=4)
    assert table["shots"].tolist() == [5, 5, 5, 5]


def test_drop_one_scores_compares_with_the_full_model(model_table: pd.DataFrame) -> None:
    from football_xg.models import BASELINE, make_logistic_model

    y = model_table["is_goal"]
    folds = grouped_folds(y, model_table["match_id"], n_splits=3, seed=0)

    def build(dropped):
        spec = BASELINE if dropped is None else BASELINE.without(*dropped)
        if not spec.columns:
            return DummyClassifier(strategy="prior")
        return make_logistic_model(spec)

    scores = drop_one_scores(build, ["distance", "angle"], model_table, y, folds)
    assert list(scores.index) == ["distance", "angle"]
    # Distance drives the synthetic goals: removing it must hurt in every fold.
    assert scores.loc["distance", "log_loss_increase"] > 0
    assert scores.loc["distance", "folds_helped"] == 3


def test_paired_bootstrap_detects_a_clearly_better_model() -> None:
    rng = np.random.default_rng(0)
    groups = pd.Series(np.repeat(np.arange(200), 20))
    truth = rng.uniform(0.02, 0.5, len(groups))
    y = pd.Series(rng.uniform(size=len(groups)) < truth)
    flat = np.full(len(groups), y.mean())

    result = paired_bootstrap(y, flat, truth, groups, n_boot=500)

    assert result["difference"] < 0  # the true probabilities beat a flat guess
    assert result["ci_low"] < result["ci_high"] < 0
    assert result["p_value"] < 0.01


def test_paired_bootstrap_of_a_model_with_itself_finds_no_difference() -> None:
    groups = pd.Series(np.repeat(np.arange(50), 10))
    y = pd.Series(np.arange(500) % 7 == 0)
    p = np.full(500, 0.15)

    result = paired_bootstrap(y, p, p, groups, n_boot=200)

    assert result["difference"] == 0
    assert result["ci_low"] == result["ci_high"] == 0


def test_bootstrap_differences_are_reproducible() -> None:
    groups = pd.Series(np.repeat(np.arange(30), 10))
    y = pd.Series(np.arange(300) % 5 == 0)
    p_a, p_b = np.full(300, 0.3), np.full(300, 0.2)

    first = bootstrap_differences(y, p_a, p_b, groups, n_boot=100, seed=1)
    again = bootstrap_differences(y, p_a, p_b, groups, n_boot=100, seed=1)

    assert first.shape == (100,)
    np.testing.assert_array_equal(first, again)
    assert (first < 0).all()  # 0.2 is the true rate, so B is better in every redraw


def test_calibration_error_is_zero_for_matching_rates() -> None:
    y = pd.Series([True] + [False] * 9 + [True] * 5 + [False] * 5)
    p = np.array([0.1] * 10 + [0.5] * 10)

    assert calibration_error(y, p, n_bins=2) == pytest.approx(0.0)
    assert calibration_error(y, p * 0 + 0.3, n_bins=2) == pytest.approx(0.2)


def test_holm_adjust_known_values() -> None:
    p_values = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})

    adjusted = holm_adjust(p_values)

    # Sorted: a 0.01 x 3 = 0.03; c 0.03 x 2 = 0.06; b 0.04 x 1 = 0.04 -> raised to 0.06.
    assert adjusted.to_dict() == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_cross_validate_passes_groups_to_fit(model_table: pd.DataFrame) -> None:
    seen = {}

    class NeedsGroups(DummyClassifier):
        def fit(self, X, y, groups):  # noqa: N803 - scikit-learn naming
            seen["groups"] = len(groups)
            return super().fit(X, y)

    y = model_table["is_goal"]
    folds = grouped_folds(y, model_table["match_id"], n_splits=2, seed=0)

    cross_validate(NeedsGroups(), model_table, y, folds, groups=model_table["match_id"])

    assert seen["groups"] == len(folds[-1][0])


def test_train_test_frames_match_split_by_match() -> None:
    features = pd.DataFrame({"match_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5], "v": range(10)})

    train, test = train_test_frames(features, test_size=0.2, seed=1)

    is_test = split_by_match(features["match_id"], test_size=0.2, seed=1)
    assert test["v"].tolist() == features.loc[is_test, "v"].tolist()
    assert set(train["match_id"]).isdisjoint(test["match_id"])
    assert train.index.tolist() == list(range(len(train)))


def test_score_folds_uses_validation_rows_only() -> None:
    y = pd.Series([0, 1, 0, 1])
    folds = [(np.array([2, 3]), np.array([0, 1])), (np.array([0, 1]), np.array([2, 3]))]

    table = score_folds(y, np.array([0.1, 0.9, 0.5, 0.5]), folds)

    assert table.index.tolist() == [1, 2] and table.index.name == "fold"
    assert table.loc[1, "log_loss"] == pytest.approx(-np.log(0.9))
    assert table.loc[2, "log_loss"] == pytest.approx(np.log(2))


def test_goals_minus_xg_by_group_flags_only_the_mis_rated_group() -> None:
    # Group a: 50% scored with xG 0.10 (clearly mis-rated); group b: 10% (rated right).
    groups = pd.Series(["a"] * 400 + ["b"] * 400)
    y = pd.Series([1] * 200 + [0] * 200 + [1] * 40 + [0] * 360)
    table = goals_minus_xg_by_group(groups, y, np.full(800, 0.1))

    assert table.loc["a", "goals_minus_xg_per_100"] == pytest.approx(40.0)
    assert table.loc["b", "goals_minus_xg_per_100"] == pytest.approx(0.0)
    assert table["mis_rated"].tolist() == [True, False]


def test_feature_check_summarises_each_idea_in_one_line() -> None:
    y = pd.Series([1] * 200 + [0] * 200 + [1] * 40 + [0] * 360)
    ideas = {
        "split": pd.Series(["a"] * 400 + ["b"] * 400),
        "noise": pd.Series(["c", "d"] * 400).where(pd.Series(range(800)) % 7 != 0),
    }
    table = feature_check(ideas, y, np.full(800, 0.15))

    assert table.loc["split", "biggest_gap_group"] == "a"
    assert table.loc["split", "verdict"] == "mis-rated: test it"
    # Missing groups are left out of the count of shots.
    assert table.loc["noise", "shots"] < 400
    assert table["goals_minus_xg_per_100"].dtype == float
