"""Tests for football_xg.cleaning."""

import pandas as pd

from football_xg.cleaning import BENCHMARK_COLUMN, LEAKAGE_COLUMNS, clean_shots


def _raw_shots() -> pd.DataFrame:
    """Three shots: open play, penalty, open play; with a leakage and a flag column."""
    return pd.DataFrame(
        {
            "shot_type": ["Open Play", "Penalty", "Open Play"],
            "shot_end_location": [[120, 40], [120, 38], [118, 30]],
            "home_score": [1, 1, 1],
            "type": ["Shot"] * 3,
            "under_pressure": [True, None, None],
            BENCHMARK_COLUMN: [0.1, 0.76, 0.05],
        },
        index=[10, 11, 12],
    )


def test_clean_shots_keeps_only_open_play_with_original_index() -> None:
    cleaned = clean_shots(_raw_shots())

    assert cleaned.index.tolist() == [10, 12]


def test_clean_shots_drops_leakage_and_uninformative_columns_but_keeps_benchmark() -> None:
    cleaned = clean_shots(_raw_shots())

    assert not set(LEAKAGE_COLUMNS) & set(cleaned.columns)
    assert "type" not in cleaned and "shot_type" not in cleaned
    assert BENCHMARK_COLUMN in cleaned


def test_clean_shots_turns_missing_flags_into_false() -> None:
    cleaned = clean_shots(_raw_shots())

    assert cleaned["under_pressure"].tolist() == [True, False]
    assert cleaned["under_pressure"].dtype == bool


def test_clean_shots_does_not_change_its_input() -> None:
    raw = _raw_shots()
    before = raw.copy()

    clean_shots(raw)

    pd.testing.assert_frame_equal(raw, before)
