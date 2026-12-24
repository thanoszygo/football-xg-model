"""Tests for the build-up and match-context features (notebook 06)."""

import numpy as np
import pandas as pd
import pytest

from football_xg.context import (
    EVENT_CONTEXT_COLUMNS,
    context_features,
    dominant_foot,
    pass_foot_counts,
    possession_context,
    team_history,
    team_matches,
    weak_foot,
)


def _event(index: int, clock: str, kind: str, team: str, possession: int, **extra: object) -> dict:
    return {
        "id": f"e{index}",
        "index": index,
        "period": 1,
        "timestamp": clock,
        "minute": int(clock[3:5]),
        "type": kind,
        "team": team,
        "possession": possession,
        "player_id": extra.pop("player_id", 1),
        "shot_key_pass_id": extra.pop("shot_key_pass_id", None),
        **extra,
    }


@pytest.fixture
def match_events() -> pd.DataFrame:
    """A: goal at 10:00; B: possession of 2 passes, a dribble, an outswinging key pass, a shot."""
    return pd.DataFrame(
        [
            _event(1, "00:09:50.000", "Pass", "A", 1, pass_body_part="Right Foot"),
            _event(2, "00:10:00.000", "Shot", "A", 1, shot_outcome="Goal"),
            _event(3, "00:12:00.000", "Pass", "B", 2, pass_body_part="Left Foot", player_id=7),
            _event(4, "00:12:04.000", "Dribble", "B", 2, dribble_outcome="Complete", player_id=9),
            _event(
                5,
                "00:12:06.000",
                "Pass",
                "B",
                2,
                pass_body_part="Left Foot",
                player_id=7,
                pass_outswinging=True,
            ),
            _event(6, "00:12:08.000", "Shot", "B", 2, player_id=9, shot_key_pass_id="e5"),
        ]
    )


def test_possession_context_build_up(match_events: pd.DataFrame) -> None:
    context = possession_context(match_events)
    assert list(context.columns) == list(EVENT_CONTEXT_COLUMNS)
    shot = context.loc["e6"]
    assert shot["possession_seconds"] == pytest.approx(8.0)
    assert shot["possession_passes"] == 2
    assert shot["dribble_before"]
    assert shot["outswinging_pass"] and not shot["inswinging_pass"]
    assert shot["minute"] == 12


def test_possession_context_score_before_the_shot(match_events: pd.DataFrame) -> None:
    context = possession_context(match_events)
    # The goal itself is not "before" its own shot; B is one goal down afterwards.
    assert context.loc["e2", "score_difference"] == 0
    assert context.loc["e6", "score_difference"] == -1


def test_dribble_outside_window_does_not_count(match_events: pd.DataFrame) -> None:
    assert not possession_context(match_events, dribble_window=1.0).loc["e6", "dribble_before"]


def test_dominant_and_weak_foot(match_events: pd.DataFrame) -> None:
    counts = pass_foot_counts(match_events)
    assert counts.loc[7, "Left Foot"] == 2 and counts.loc[1, "Right Foot"] == 1
    dominant = dominant_foot(counts, min_passes=2)
    assert dominant[7] == "Left Foot" and pd.isna(dominant[1])  # 1 pass: unknown
    shots = pd.DataFrame(
        {"player_id": [7, 7, 7, 1], "body_part": ["Right Foot", "Left Foot", "Head", "Right Foot"]}
    )
    assert weak_foot(shots["player_id"], shots["body_part"], dominant).tolist() == [
        True,
        False,
        False,
        False,
    ]


@pytest.fixture
def season() -> pd.DataFrame:
    """Three matches of team A: win, draw, loss; one shot row per shot taken."""
    games = [
        (1, "2015-08-01", "A", "B", 2, 0, {"A": 3, "B": 1}),
        (2, "2015-08-08", "C", "A", 1, 1, {"A": 2, "C": 2}),
        (3, "2015-08-15", "A", "B", 0, 1, {"A": 5, "B": 4}),
    ]
    rows = []
    for match_id, date, home, away, hs, as_, shots in games:
        for team, n in shots.items():
            rows += [
                {
                    "match_id": match_id,
                    "competition": "X",
                    "match_date": date,
                    "home_team": home,
                    "away_team": away,
                    "home_score": hs,
                    "away_score": as_,
                    "team": team,
                }
            ] * n
    return pd.DataFrame(rows)


def test_team_matches_points_and_shots(season: pd.DataFrame) -> None:
    table = team_matches(season).set_index(["match_id", "team"])
    assert table.loc[(1, "A"), "points"] == 3 and table.loc[(1, "B"), "points"] == 0
    assert table.loc[(2, "A"), "points"] == 1
    assert table.loc[(3, "A"), "shots_for"] == 5 and table.loc[(3, "A"), "shots_against"] == 4


def test_team_history_uses_only_earlier_matches(season: pd.DataFrame) -> None:
    history = team_history(team_matches(season), form_matches=5)
    assert np.isnan(history.loc[(1, "A"), "form"])  # no earlier match
    assert history.loc[(2, "A"), "form"] == 3.0
    assert history.loc[(3, "A"), "form"] == 2.0  # (3 + 1) / 2: its own loss is not used
    assert history.loc[(3, "A"), "shots_per_match"] == 2.5
    assert history.loc[(3, "B"), "shots_conceded_per_match"] == 3.0


def test_context_features_joins_team_and_opponent(season: pd.DataFrame) -> None:
    history = team_history(team_matches(season))
    shots = pd.DataFrame(
        {
            "id": ["s1"],
            "match_id": [3],
            "team": ["A"],
            "home_team": ["A"],
            "away_team": ["B"],
            "player_id": [7],
            "shot_body_part": ["Right Foot"],
        }
    )
    event_context = pd.DataFrame(
        {c: [0] for c in EVENT_CONTEXT_COLUMNS}, index=pd.Index(["s1"], name="id")
    )
    table = context_features(shots, event_context, pd.Series({7: "Left Foot"}), history)
    row = table.iloc[0]
    assert row["home"] and row["weak_foot"]
    assert row["team_form"] == 2.0 and row["opponent_form"] == 0.0
    assert row["team_shots_per_match"] == 2.5 and row["opponent_shots_conceded_per_match"] == 3.0
