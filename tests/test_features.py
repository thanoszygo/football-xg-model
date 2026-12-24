"""Tests for football_xg.features, on locations with known answers."""

import math

import numpy as np
import pandas as pd
import pytest

from football_xg.features import (
    after_ball_win,
    assist_type,
    body_part_group,
    build_feature_table,
    extra_features,
    freeze_frame_features,
    goal_mouth_visibility,
    is_goal,
    is_rebound,
    key_pass_features,
    play_pattern_group,
    seconds_in_period,
    shooter_view_features,
    shot_angle,
    shot_distance,
    technique_group,
    visible_goal_share,
)

PENALTY_SPOT = (108.0, 40.0)


def _xy(*points: tuple[float, float]) -> tuple[pd.Series, pd.Series]:
    """Split (x, y) points into the two Series the feature functions take."""
    return pd.Series([p[0] for p in points]), pd.Series([p[1] for p in points])


def test_is_goal_only_counts_goals() -> None:
    shots = pd.DataFrame({"shot_outcome": ["Goal", "Saved", "Post", "Off T"]})

    assert is_goal(shots).tolist() == [True, False, False, False]


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        (PENALTY_SPOT, 12.0),
        ((120.0, 40.0), 0.0),  # on the goal line, centre of the goal
        ((117.0, 44.0), 5.0),  # 3-4-5 triangle
    ],
)
def test_shot_distance(point: tuple[float, float], expected: float) -> None:
    x, y = _xy(point)

    assert shot_distance(x, y).iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        # From the penalty spot each post is 4 yards wide of centre and 12 yards out.
        (PENALTY_SPOT, math.degrees(2 * math.atan(4 / 12))),
        ((120.0, 40.0), 180.0),  # on the goal line between the posts: the whole goal
        ((120.0, 20.0), 0.0),  # on the goal line outside the posts: no goal visible
    ],
)
def test_shot_angle(point: tuple[float, float], expected: float) -> None:
    x, y = _xy(point)

    assert shot_angle(x, y).iloc[0] == pytest.approx(expected)


def test_shot_angle_is_symmetric_around_the_goal_centre() -> None:
    x, y = _xy((105.0, 30.0), (105.0, 50.0))

    left, right = shot_angle(x, y)

    assert left == pytest.approx(right)


def test_shot_angle_shrinks_with_distance() -> None:
    x, y = _xy((114.0, 40.0), (108.0, 40.0), (90.0, 40.0))

    angles = shot_angle(x, y)

    assert angles.is_monotonic_decreasing


# ---------------------------------------------------------------- categories


def test_category_groups_merge_only_the_agreed_values() -> None:
    body = pd.Series(["Right Foot", "Left Foot", "Head", "Other"])
    technique = pd.Series(["Normal", "Backheel", "Overhead Kick", "Diving Header", "Lob"])
    pattern = pd.Series(["Other", "From Counter"])

    assert body_part_group(body).tolist() == ["Foot", "Foot", "Head", "Other"]
    assert technique_group(technique).tolist() == ["Normal", "Other", "Other", "Other", "Lob"]
    assert play_pattern_group(pattern).tolist() == ["Regular Play", "From Counter"]


def _key_passes() -> pd.DataFrame:
    """One key pass of each kind; the corner is also a cross (set piece must win)."""
    return pd.DataFrame(
        {
            "id": ["corner", "cutback", "through", "cross", "ground", "lofted"],
            "pass_type": ["Corner", None, None, None, None, None],
            "pass_cut_back": [None, True, None, None, None, None],
            "pass_through_ball": [None, None, True, None, None, None],
            "pass_cross": [True, None, None, True, None, None],
            "pass_height": ["High Pass", "Ground Pass", "Ground Pass", "High Pass"]
            + ["Ground Pass", "Low Pass"],
        }
    )


def test_assist_type_labels_each_kind_of_key_pass() -> None:
    ids = pd.Series(["corner", "cutback", "through", "cross", "ground", "lofted", None])

    labels = assist_type(ids, _key_passes())

    assert labels.tolist() == [
        "Set piece",
        "Cut-back",
        "Through ball",
        "Cross",
        "Ground pass",
        "Lofted pass",
        "None",
    ]


# ---------------------------------------------------------------- game situation


def test_seconds_in_period_parses_the_statsbomb_clock() -> None:
    assert seconds_in_period(pd.Series(["00:01:30.500"])).iloc[0] == pytest.approx(90.5)


def test_is_rebound_needs_same_team_same_period_and_a_short_gap() -> None:
    shots = pd.DataFrame(
        {
            "match_id": [1, 1, 1, 1, 1],
            "period": [1, 1, 1, 1, 2],
            "timestamp": ["00:10:00", "00:10:02", "00:10:04", "00:20:00", "00:20:01"],
            "team": ["A", "A", "B", "A", "A"],
        },
        index=[5, 6, 7, 8, 9],
    )

    rebound = is_rebound(shots, window=3)

    # 6: A again after 2 s. 7: other team. 8: 10 minutes later. 9: other period.
    assert rebound.tolist() == [False, True, False, False, False]
    assert rebound.index.tolist() == [5, 6, 7, 8, 9]


def test_after_ball_win_compares_possession_team_and_shooting_team() -> None:
    shots = pd.DataFrame({"possession_team": ["A", "B"], "team": ["A", "A"]})

    assert after_ball_win(shots).tolist() == [False, True]


# ---------------------------------------------------------------- freeze frame


def _player(x: float, y: float, teammate: bool, position: str = "Center Back") -> dict:
    """One freeze-frame entry, shaped like StatsBomb's."""
    return {"location": [x, y], "teammate": teammate, "position": {"name": position}}


def test_freeze_frame_features_on_a_known_frame() -> None:
    # Shot from the penalty spot (108, 40). The cone is the triangle to the posts at y 36-44.
    frame = [
        _player(119.0, 40.0, teammate=False, position="Goalkeeper"),  # 1 yard off the line
        _player(112.0, 40.0, teammate=False),  # in the cone, 4 yards away
        _player(110.0, 30.0, teammate=False),  # outside the cone
        _player(111.0, 41.0, teammate=True),  # a teammate: ignored
    ]
    shots = pd.DataFrame({"location": [[108.0, 40.0]], "shot_freeze_frame": [frame]})

    features = freeze_frame_features(shots).iloc[0]

    assert features["defenders_in_cone"] == 1
    assert features["nearest_defender_distance"] == pytest.approx(4.0)
    assert features["gk_distance_to_goal"] == pytest.approx(1.0)


def test_freeze_frame_features_missing_players_give_missing_values() -> None:
    shots = pd.DataFrame(
        {"location": [[108.0, 40.0]], "shot_freeze_frame": [[_player(111.0, 41.0, True)]]}
    )

    features = freeze_frame_features(shots).iloc[0]

    assert features["defenders_in_cone"] == 0
    assert np.isnan(features["nearest_defender_distance"])
    assert np.isnan(features["gk_distance_to_goal"])


# ---------------------------------------------------------------- the shooter's view


def test_goal_mouth_is_fully_visible_without_opponents() -> None:
    open_view = goal_mouth_visibility(108.0, 40.0, [_player(111.0, 41.0, teammate=True)])

    assert open_view.all()


def test_goalkeeper_on_the_line_hides_a_quarter_of_the_goal() -> None:
    # From straight in front, a keeper in the middle of the goal line with a 1-yard reach
    # covers y 39-41: 2 of the 8 yards.
    frame = [_player(120.0, 40.0, teammate=False, position="Goalkeeper")]

    view = goal_mouth_visibility(108.0, 40.0, frame, n_points=801)

    assert view.mean() == pytest.approx(0.75, abs=0.01)
    assert not view[400]  # the centre of the goal is blocked


def test_opponents_behind_the_ball_or_beside_the_cone_do_not_block() -> None:
    frame = [
        _player(105.0, 40.0, teammate=False),  # behind the shooter
        _player(112.0, 30.0, teammate=False),  # far outside the cone
    ]

    assert goal_mouth_visibility(108.0, 40.0, frame).all()


def test_a_defender_close_to_the_ball_hides_more_goal_than_one_far_away() -> None:
    near = goal_mouth_visibility(108.0, 40.0, [_player(109.0, 40.0, teammate=False)])
    far = goal_mouth_visibility(108.0, 40.0, [_player(118.0, 40.0, teammate=False)])

    assert near.mean() < far.mean() < 1


def test_shooter_view_features_on_a_known_frame() -> None:
    frame = [
        _player(116.0, 43.0, teammate=False, position="Goalkeeper"),
        _player(109.0, 41.0, teammate=False),  # 1.4 yards away: close pressure
        _player(108.0, 44.0, teammate=False),  # 4 yards away
    ]
    shots = pd.DataFrame({"location": [[108.0, 40.0]], "shot_freeze_frame": [frame]})

    view = shooter_view_features(shots).iloc[0]

    assert view["close_opponents"] == 1
    assert view["gk_distance_to_shooter"] == pytest.approx(math.hypot(8, 3))
    assert view["gk_angle_off_line"] == pytest.approx(math.degrees(math.atan2(3, 8)))
    assert 0 < view["goal_visible"] < 1


def test_shooter_view_features_without_a_goalkeeper() -> None:
    shots = pd.DataFrame({"location": [[108.0, 40.0]], "shot_freeze_frame": [[]]})

    view = shooter_view_features(shots).iloc[0]

    assert view["goal_visible"] == 1
    assert view["close_opponents"] == 0
    assert np.isnan(view["gk_distance_to_shooter"])
    assert np.isnan(view["gk_angle_off_line"])


def test_key_pass_features() -> None:
    key_passes = pd.DataFrame(
        {
            "id": ["p1"],
            "pass_height": ["High Pass"],
            "pass_length": [25.0],
            "pass_end_location": [[110.0, 36.0]],
        }
    )
    shots = pd.DataFrame(
        {"shot_key_pass_id": ["p1", None], "location": [[113.0, 40.0], [100.0, 40.0]]},
        index=[10, 11],
    )

    features = key_pass_features(shots["shot_key_pass_id"], shots["location"], key_passes)

    assert features.index.tolist() == [10, 11]
    assert features.loc[10, "key_pass_height"] == "High"
    assert features.loc[10, "key_pass_length"] == 25.0
    assert features.loc[10, "carry_after_pass"] == pytest.approx(5.0)
    assert features.loc[11, "key_pass_height"] == "None"
    assert np.isnan(features.loc[11, "key_pass_length"])
    assert np.isnan(features.loc[11, "carry_after_pass"])


def test_extra_features_are_keyed_by_shot_id() -> None:
    shots = pd.DataFrame(
        {
            "id": ["s1"],
            "location": [[108.0, 40.0]],
            "shot_freeze_frame": [[]],
            "shot_key_pass_id": [None],
        }
    )
    key_passes = pd.DataFrame(columns=["id", "pass_height", "pass_length", "pass_end_location"])

    extra = extra_features(shots, key_passes)

    assert extra.columns[0] == "id"
    assert extra.loc[0, "goal_visible"] == 1


# ---------------------------------------------------------------- the model table


def test_build_feature_table_on_two_raw_shots() -> None:
    # A saved free kick, then an open-play rebound by the same team 2 seconds later.
    frame = [_player(119.0, 40.0, teammate=False, position="Goalkeeper")]
    shots = pd.DataFrame(
        {
            "id": ["fk", "rebound"],
            "match_id": [1, 1],
            "competition": ["L", "L"],
            "team": ["A", "A"],
            "possession_team": ["A", "A"],
            "player": ["P1", "P2"],
            "position": ["Center Forward", "Left Wing"],
            "period": [1, 1],
            "timestamp": ["00:10:00", "00:10:02"],
            "shot_type": ["Free Kick", "Open Play"],
            "shot_outcome": ["Saved", "Goal"],
            "shot_statsbomb_xg": [0.05, 0.4],
            "location": [[95.0, 40.0], [114.0, 40.0]],
            "shot_body_part": ["Right Foot", "Left Foot"],
            "shot_technique": ["Normal", "Volley"],
            "play_pattern": ["From Free Kick", "From Free Kick"],
            "shot_key_pass_id": [None, None],
            "shot_freeze_frame": [frame, frame],
            "under_pressure": [None, True],
            "shot_first_time": [None, True],
            "shot_one_on_one": [None, None],
            "shot_aerial_won": [None, None],
            "shot_open_goal": [None, None],
            "shot_redirect": [None, None],
        }
    )

    table = build_feature_table(shots, _key_passes())

    assert len(table) == 1  # only the open-play shot
    row = table.iloc[0]
    assert row["id"] == "rebound" and bool(row["is_goal"])
    assert bool(row["rebound"])  # the free kick before it counts
    assert row["distance"] == pytest.approx(6.0)
    assert row["body_part"] == "Foot" and row["assist_type"] == "None"
    assert bool(row["under_pressure"]) and not bool(row["one_on_one"])


def test_teammates_block_only_when_asked() -> None:
    frame = [_player(112.0, 40.0, teammate=True)]
    shots = pd.DataFrame({"location": [[108.0, 40.0]], "shot_freeze_frame": [frame]})

    assert visible_goal_share(shots).iloc[0] == 1
    assert visible_goal_share(shots, include_teammates=True).iloc[0] < 1
