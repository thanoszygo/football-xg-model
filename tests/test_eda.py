"""Tests for football_xg.eda."""

import pandas as pd
import pytest

from football_xg.eda import (
    goal_rate_table,
    goals_vs_expected,
    readable_rate_table,
    wilson_interval,
)


def test_wilson_interval_matches_known_values() -> None:
    # Reference: 1 success in 10 trials gives the 95% Wilson interval (0.0179, 0.4042).
    low, high = wilson_interval(pd.Series([1]), pd.Series([10]))

    assert low.iloc[0] == pytest.approx(0.0179, abs=1e-4)
    assert high.iloc[0] == pytest.approx(0.4042, abs=1e-4)


def test_wilson_interval_stays_within_zero_and_one() -> None:
    low, high = wilson_interval(pd.Series([0, 5]), pd.Series([5, 5]))

    assert low.min() >= 0
    assert high.max() <= 1


def test_goal_rate_table_counts_per_group() -> None:
    shots = pd.DataFrame(
        {
            "shot_body_part": ["Head", "Head", "Left Foot", "Left Foot", "Left Foot"],
            "shot_outcome": ["Goal", "Saved", "Goal", "Goal", "Off T"],
        }
    )

    table = goal_rate_table(shots, "shot_body_part")

    assert table["shots"].to_dict() == {"Head": 2, "Left Foot": 3}
    assert table["goals"].to_dict() == {"Head": 1, "Left Foot": 2}
    assert table.loc["Head", "goal_rate"] == pytest.approx(0.5)
    assert (table["ci_low"] <= table["goal_rate"]).all()
    assert (table["goal_rate"] <= table["ci_high"]).all()


def test_readable_rate_table_formats_counts_and_rates() -> None:
    shots = pd.DataFrame({"group": ["A"] * 4, "shot_outcome": ["Goal", "Off T", "Off T", "Off T"]})
    table = goal_rate_table(shots, "group").assign(median_distance=12.5)

    readable = readable_rate_table(table)

    assert list(readable.columns) == [
        "Shots",
        "Goals",
        "Goal rate",
        "95% interval",
        "median_distance",
    ]
    assert readable.loc["A", "Goal rate"] == "25.0%"
    assert readable.loc["A", "median_distance"] == 12.5


def test_goals_vs_expected_uses_the_pooled_rate_of_each_baseline_group() -> None:
    # Close band: 2 goals in 4 shots (50%). Far band: 0 goals in 2 shots (0%).
    # League A: 2 close shots (1 goal) + 1 far -> expected 2 x 0.5 + 0 = 1.0, scored 1.
    # League B: 2 close shots (1 goal) + 1 far -> expected 1.0, scored 1.
    shots = pd.DataFrame(
        {
            "league": ["A", "A", "A", "B", "B", "B"],
            "band": ["close", "close", "far", "close", "close", "far"],
            "shot_outcome": ["Goal", "Saved", "Off T", "Saved", "Goal", "Off T"],
        }
    )

    table = goals_vs_expected(shots, "league", shots["band"])

    assert table["expected"].tolist() == pytest.approx([1.0, 1.0])
    assert table["ratio"].tolist() == pytest.approx([1.0, 1.0])
    # 1 goal: interval 1 ± 1.96 -> lower bound clipped at 0.
    assert table["ci_low"].tolist() == [0.0, 0.0]
    assert table["ci_high"].iloc[0] == pytest.approx(2.96)


def test_goals_vs_expected_flags_a_group_that_scores_more() -> None:
    # Both leagues shoot from the same band; A scores 3 of 4, B 1 of 4 (pooled 50%).
    shots = pd.DataFrame(
        {
            "league": ["A"] * 4 + ["B"] * 4,
            "shot_outcome": ["Goal", "Goal", "Goal", "Saved"] + ["Goal", "Saved", "Saved", "Saved"],
        }
    )

    table = goals_vs_expected(shots, "league", pd.Series(["same"] * 8))

    assert table.loc["A", "ratio"] == pytest.approx(1.5)
    assert table.loc["B", "ratio"] == pytest.approx(0.5)


def test_goal_rate_table_also_reads_the_model_tables_is_goal_column() -> None:
    model_table = pd.DataFrame({"group": ["A", "A", "B"], "is_goal": [True, False, False]})

    table = goal_rate_table(model_table, "group")

    assert table["goal_rate"].tolist() == [0.5, 0.0]
