"""Tests for the finishing analysis (notebook 07)."""

import numpy as np
import pandas as pd
import pytest

from football_xg.finishing import (
    finishing_table,
    season_halves,
    second_half_accuracy,
    split_half,
)


@pytest.fixture
def shots() -> pd.DataFrame:
    """Two players, 50 shots each in 10 matches: A scores 20, B scores 5; every xG is 0.2."""
    return pd.DataFrame(
        {
            "player": ["A"] * 50 + ["B"] * 50,
            "team": ["X"] * 50 + ["Y"] * 50,
            "match_id": np.tile(np.repeat(np.arange(10), 5), 2),
            "is_goal": [True] * 20 + [False] * 30 + [True] * 5 + [False] * 45,
        }
    )


def test_finishing_table_gap_and_luck_band(shots: pd.DataFrame) -> None:
    table = finishing_table(shots, np.full(100, 0.2), min_shots=40)
    assert table.index.tolist() == ["B", "A"]  # sorted: worst finisher first
    assert table.loc["A", "goals_minus_xg"] == pytest.approx(10.0)
    assert table.loc["B", "goals_minus_xg"] == pytest.approx(-5.0)
    assert table.loc["A", "luck_band"] == pytest.approx(1.96 * np.sqrt(50 * 0.2 * 0.8))
    assert table.loc["A", "xg_per_shot"] == pytest.approx(0.2)


def test_finishing_table_minimum_shots(shots: pd.DataFrame) -> None:
    assert finishing_table(shots, np.full(100, 0.2), min_shots=51).empty


def test_split_half_splits_by_match(shots: pd.DataFrame) -> None:
    halves = split_half(shots, np.full(100, 0.2), min_shots=40, seed=1)
    assert list(halves.columns) == ["finishing_a", "finishing_b", "xg_per_shot_a", "xg_per_shot_b"]
    assert set(halves.index) == {"A", "B"}
    assert (halves[["xg_per_shot_a", "xg_per_shot_b"]] == 0.2).all().all()
    # Over both halves, A's finishing averages its overall +0.2 per shot.
    assert halves.loc["A", ["finishing_a", "finishing_b"]].between(-0.2, 0.8).all()


def test_finishing_table_per_team(shots: pd.DataFrame) -> None:
    table = finishing_table(shots, np.full(100, 0.2), by="team", min_shots=0)
    assert "team" not in table.columns
    assert table.loc["X", "goals_minus_xg"] == pytest.approx(10.0)


def test_season_halves_splits_each_team_by_date() -> None:
    shots = pd.DataFrame(
        {
            "team": ["A"] * 4 + ["B"] * 2,
            "match_id": [1, 2, 3, 4, 1, 2],
            "is_goal": [True, False, True, True, True, False],
        }
    )
    dates = pd.Series(
        ["2015-08-01", "2015-09-01", "2015-10-01", "2015-11-01", "2015-08-01", "2015-09-01"]
    )
    xg = np.array([0.5, 0.5, 0.2, 0.2, 0.1, 0.3])

    halves = season_halves(shots, {"xg": xg}, dates)

    # Team A: first two matches (1 goal, 1.0 xG over 2 matches), last two (2 goals).
    assert halves.loc["A", "goals_first"] == 0.5
    assert halves.loc["A", "xg_first"] == 0.5
    assert halves.loc["A", "goals_second"] == 1.0
    assert halves.loc["B", "goals_second"] == 0.0
    accuracy = second_half_accuracy(halves)
    assert set(accuracy.index) == {"goals", "xg"}
    assert list(accuracy.columns) == ["correlation", "mean_abs_error"]
