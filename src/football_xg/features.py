"""Shot features and the target.

Every function is pure: it only reads its inputs, never files or global state, so the same
input always gives the same output. ``build_feature_table`` combines them into the model table.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from football_xg.cleaning import BENCHMARK_COLUMN, clean_shots
from football_xg.config import (
    CLOSE_PRESSURE_YARDS,
    GOAL_SAMPLE_POINTS,
    GOALKEEPER_REACH_YARDS,
    PITCH,
    PLAYER_RADIUS_YARDS,
    REBOUND_WINDOW_SECONDS,
    PitchConfig,
)
from football_xg.data import location_xy


def is_goal(shots: pd.DataFrame) -> pd.Series:
    """The target: True if the shot was scored.

    Own goals are not shots in StatsBomb data, so they never appear here.
    """
    return shots["shot_outcome"].eq("Goal")


def shot_distance(x: pd.Series, y: pd.Series, pitch: PitchConfig = PITCH) -> pd.Series:
    """Distance in yards from the shot location to the centre of the goal.

    Args:
        x: Shot x-coordinates (towards the attacked goal at ``pitch.goal_x``).
        y: Shot y-coordinates.
        pitch: Pitch geometry.

    Returns:
        Distance per shot; 12 for a penalty (taken from (108, 40)).
    """
    return np.hypot(pitch.goal_x - x, pitch.goal_centre_y - y)


def shot_angle(x: pd.Series, y: pd.Series, pitch: PitchConfig = PITCH) -> pd.Series:
    """Angle in degrees between the lines from the shot location to the two posts.

    This is how much of the goal mouth the shooter "sees": large in front of goal and
    close in, small from wide or far away. It is 180 on the goal line between the posts
    and 0 on the goal line outside them.

    Computed as the angle between the two vectors shot -> post, via ``atan2(cross, dot)``,
    which is numerically stable in every position (unlike the textbook ``arctan`` formula,
    whose denominator can be zero or negative close to goal).

    Args:
        x: Shot x-coordinates.
        y: Shot y-coordinates.
        pitch: Pitch geometry.

    Returns:
        Angle per shot, in degrees, between 0 and 180.
    """
    # Vectors from the shot to the low-y post (a) and the high-y post (b).
    a_x, a_y = pitch.goal_x - x, pitch.goal_post_low_y - y
    b_x, b_y = pitch.goal_x - x, pitch.goal_post_high_y - y
    cross = a_x * b_y - a_y * b_x
    dot = a_x * b_x + a_y * b_y
    return np.degrees(np.abs(np.arctan2(cross, dot)))


# ---------------------------------------------------------------- categories (decisions 8-10)


def body_part_group(body_part: pd.Series) -> pd.Series:
    """Foot / Head / Other: left and right foot behave alike (notebook 02 §3)."""
    return body_part.replace({"Right Foot": "Foot", "Left Foot": "Foot"})


def technique_group(technique: pd.Series) -> pd.Series:
    """Group the rare techniques (backheel, overhead kick, diving header) as "Other"."""
    rare = {"Backheel": "Other", "Overhead Kick": "Other", "Diving Header": "Other"}
    return technique.replace(rare)


def play_pattern_group(play_pattern: pd.Series) -> pd.Series:
    """Fold the rare "Other" play pattern (48 open-play shots) into "Regular Play"."""
    return play_pattern.replace({"Other": "Regular Play"})


def assist_type(key_pass_id: pd.Series, key_passes: pd.DataFrame) -> pd.Series:
    """How the chance was created, from the pass that set up the shot (the key pass).

    One label per shot, checked in this order (the first that applies wins):
    "None" (no key pass), "Set piece" (corner, free kick or throw-in delivery), "Cut-back",
    "Through ball", "Cross", then by pass height: "Ground pass" or "Lofted pass".

    Args:
        key_pass_id: ``shot_key_pass_id`` per shot (missing = no key pass).
        key_passes: Output of ``data.build_key_pass_table``.

    Returns:
        The label per shot, aligned with ``key_pass_id``.
    """
    passes = key_passes.set_index("id")
    set_piece = passes["pass_type"].isin(["Corner", "Free Kick", "Throw-in"])
    label = pd.Series(
        np.select(
            [
                set_piece,
                passes["pass_cut_back"].eq(True),
                passes["pass_through_ball"].eq(True),
                passes["pass_cross"].eq(True),
                passes["pass_height"].eq("Ground Pass"),
            ],
            ["Set piece", "Cut-back", "Through ball", "Cross", "Ground pass"],
            default="Lofted pass",
        ),
        index=passes.index,
    )
    return key_pass_id.map(label).fillna("None")


# ---------------------------------------------------------------- game situation


def seconds_in_period(timestamp: pd.Series) -> pd.Series:
    """Convert StatsBomb's "hh:mm:ss.mmm" clock (restarting each period) into seconds."""
    return pd.to_timedelta(timestamp).dt.total_seconds()


def is_rebound(shots: pd.DataFrame, window: float = REBOUND_WINDOW_SECONDS) -> pd.Series:
    """True if the same team took another shot at most ``window`` seconds earlier.

    Compute this on *all* shots before filtering: a rebound after a saved penalty or free
    kick is still a rebound.

    Args:
        shots: Needs ``match_id``, ``period``, ``timestamp`` and ``team``.
        window: Maximum gap in seconds.

    Returns:
        True/False per shot, aligned with ``shots``.
    """
    ordered = shots.assign(_t=seconds_in_period(shots["timestamp"])).sort_values(
        ["match_id", "period", "_t"]
    )
    previous = ordered.groupby(["match_id", "period"])[["_t", "team"]].shift()
    rebound = ordered["team"].eq(previous["team"]) & (ordered["_t"] - previous["_t"]).le(window)
    return rebound.reindex(shots.index)


def after_ball_win(shots: pd.DataFrame) -> pd.Series:
    """True if the shot came straight after winning the ball (notebook 02 §7).

    StatsBomb still credits the possession to the opponent, because the shooting team
    never had time to take clear control: ``possession_team`` differs from ``team``.
    """
    return shots["possession_team"].ne(shots["team"])


# ---------------------------------------------------------------- freeze frame


def _in_triangle(points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """True for each point inside (or on the edge of) the triangle a-b-c.

    A point is inside if it lies on the same side of all three edges: the three cross
    products then share a sign.
    """

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[0] - p[0]) * (r[:, 1] - p[1]) - (q[1] - p[1]) * (r[:, 0] - p[0])

    d1, d2, d3 = side(a, b, points), side(b, c, points), side(c, a, points)
    has_negative = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_positive = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_negative & has_positive)


def _frame_features(
    x: float, y: float, frame: Iterable[Mapping[str, Any]], pitch: PitchConfig
) -> dict[str, float]:
    """Defender and goalkeeper features of one shot's freeze frame."""
    shooter = np.array([x, y])
    defenders, goalkeeper = [], None
    for player in frame:
        if player["teammate"]:
            continue
        if player["position"]["name"] == "Goalkeeper":
            goalkeeper = np.asarray(player["location"], dtype=float)
        else:
            defenders.append(np.asarray(player["location"], dtype=float))
    defenders_xy = np.array(defenders).reshape(-1, 2)

    post_low = np.array([pitch.goal_x, pitch.goal_post_low_y])
    post_high = np.array([pitch.goal_x, pitch.goal_post_high_y])
    goal_centre = np.array([pitch.goal_x, pitch.goal_centre_y])
    in_cone = _in_triangle(defenders_xy, shooter, post_low, post_high)
    return {
        "defenders_in_cone": float(in_cone.sum()),
        "nearest_defender_distance": (
            float(np.hypot(*(defenders_xy - shooter).T).min()) if len(defenders_xy) else np.nan
        ),
        "gk_distance_to_goal": (
            float(np.hypot(*(goalkeeper - goal_centre))) if goalkeeper is not None else np.nan
        ),
    }


def freeze_frame_features(shots: pd.DataFrame, pitch: PitchConfig = PITCH) -> pd.DataFrame:
    """Where the defenders and the goalkeeper stood at the moment of the shot.

    - ``defenders_in_cone``: outfield opponents inside the triangle between the ball and the
      two posts (the "shooting cone"): players who can block the shot;
    - ``nearest_defender_distance``: yards from the shooter to the closest outfield opponent;
    - ``gk_distance_to_goal``: yards from the goalkeeper to the centre of the goal: large
      when the keeper has come out or is out of position.

    A value is missing if the freeze frame has no such player (e.g. no goalkeeper visible).

    Args:
        shots: Needs ``location`` and ``shot_freeze_frame``.
        pitch: Pitch geometry.

    Returns:
        The three features per shot, aligned with ``shots``.
    """
    xy = location_xy(shots["location"])
    rows = [
        _frame_features(x, y, frame, pitch)
        for x, y, frame in zip(xy["x"], xy["y"], shots["shot_freeze_frame"], strict=True)
    ]
    return pd.DataFrame(rows, index=shots.index)


# ---------------------------------------------------------------- the shooter's view (notebook 05)


def _opponents(frame: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray | None]:
    """Outfield opponents (n x 2) and the goalkeeper (or None) of one freeze frame."""
    outfield, goalkeeper = [], None
    for player in frame:
        if player["teammate"]:
            continue
        location = np.asarray(player["location"][:2], dtype=float)
        if player["position"]["name"] == "Goalkeeper":
            goalkeeper = location
        else:
            outfield.append(location)
    return np.array(outfield).reshape(-1, 2), goalkeeper


def goal_mouth_targets(
    pitch: PitchConfig = PITCH, n_points: int = GOAL_SAMPLE_POINTS
) -> np.ndarray:
    """Evenly spaced points (n x 2) on the goal line, from one post to the other."""
    ys = np.linspace(pitch.goal_post_low_y, pitch.goal_post_high_y, n_points)
    return np.column_stack([np.full(n_points, pitch.goal_x), ys])


def goal_mouth_visibility(
    x: float,
    y: float,
    frame: Iterable[Mapping[str, Any]],
    pitch: PitchConfig = PITCH,
    n_points: int = GOAL_SAMPLE_POINTS,
    player_radius: float = PLAYER_RADIUS_YARDS,
    goalkeeper_reach: float = GOALKEEPER_REACH_YARDS,
    include_teammates: bool = False,
) -> np.ndarray:
    """Which points of the goal mouth the shooter can hit in a straight line.

    Each opponent is a disk (``player_radius``; ``goalkeeper_reach`` for the goalkeeper).
    The straight path from the ball to a point of the goal mouth is blocked if it passes
    through a disk of an opponent who stands *between* the ball and the goal. Teammates
    do not block unless ``include_teammates``. Curl and height are ignored: this is a
    flat, straight-line view.

    Args:
        x, y: Shot location.
        frame: The shot's freeze frame.
        pitch: Pitch geometry.
        n_points: Points sampled along the goal mouth (see ``goal_mouth_targets``).
        player_radius: Yards an outfield opponent covers on each side.
        goalkeeper_reach: Yards the goalkeeper covers on each side.
        include_teammates: Let teammates block too (they would stop the ball as well).

    Returns:
        One True (open) / False (blocked) per point of ``goal_mouth_targets``.
    """
    outfield, goalkeeper = _opponents(frame)
    if include_teammates:
        mates = [np.asarray(p["location"][:2], dtype=float) for p in frame if p["teammate"]]
        outfield = np.vstack([outfield, np.array(mates).reshape(-1, 2)])
    players = outfield if goalkeeper is None else np.vstack([outfield, goalkeeper])
    radius = np.full(len(players), player_radius)
    if goalkeeper is not None:
        radius[-1] = goalkeeper_reach
    ball = np.array([x, y], dtype=float)
    paths = goal_mouth_targets(pitch, n_points) - ball  # (points, 2)
    to_players = players - ball  # (players, 2)
    # Position of each player along each path: 0 at the ball, 1 at the goal line.
    # A shot from the goal line itself has a zero-length path: nothing can block it (NaN).
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (paths @ to_players.T) / (paths**2).sum(axis=1, keepdims=True)  # (points, players)
    closest = ball + t[..., None] * paths[:, None, :]
    gap = np.hypot(*(closest - players).transpose(2, 0, 1))
    blocked = (t > 0) & (t <= 1) & (gap < radius)
    return ~blocked.any(axis=1)


def visible_goal_share(
    shots: pd.DataFrame,
    player_radius: float = PLAYER_RADIUS_YARDS,
    goalkeeper_reach: float = GOALKEEPER_REACH_YARDS,
    include_teammates: bool = False,
    pitch: PitchConfig = PITCH,
) -> pd.Series:
    """Share (0-1) of the goal mouth open to each shot (``goal_mouth_visibility``).

    The radii are assumptions, so this function exists to vary them (notebook 05 checks
    the results do not depend on the exact values).
    """
    xy = location_xy(shots["location"])
    shares = [
        goal_mouth_visibility(
            x,
            y,
            frame,
            pitch,
            player_radius=player_radius,
            goalkeeper_reach=goalkeeper_reach,
            include_teammates=include_teammates,
        ).mean()
        for x, y, frame in zip(xy["x"], xy["y"], shots["shot_freeze_frame"], strict=True)
    ]
    return pd.Series(shares, index=shots.index, name="goal_visible")


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in degrees between two 2-D vectors."""
    cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _view_features(
    x: float, y: float, frame: Iterable[Mapping[str, Any]], pitch: PitchConfig
) -> dict[str, float]:
    """The shooter's-view features of one shot."""
    ball = np.array([x, y], dtype=float)
    outfield, goalkeeper = _opponents(frame)
    goal_centre = np.array([pitch.goal_x, pitch.goal_centre_y])
    close = np.hypot(*(outfield - ball).T) < CLOSE_PRESSURE_YARDS if len(outfield) else []
    return {
        "goal_visible": float(goal_mouth_visibility(x, y, frame, pitch).mean()),
        "close_opponents": float(np.sum(close)),
        "gk_distance_to_shooter": (
            float(np.hypot(*(goalkeeper - ball))) if goalkeeper is not None else np.nan
        ),
        "gk_angle_off_line": (
            _angle_between(goalkeeper - ball, goal_centre - ball)
            if goalkeeper is not None and not np.allclose(goalkeeper, ball)
            else np.nan
        ),
    }


def shooter_view_features(shots: pd.DataFrame, pitch: PitchConfig = PITCH) -> pd.DataFrame:
    """What the shooter sees: how much goal is open, and where the goalkeeper stands.

    - ``goal_visible``: share (0-1) of the goal mouth the ball can reach in a straight line
      without passing an opponent (``goal_mouth_visibility``);
    - ``close_opponents``: outfield opponents within ``CLOSE_PRESSURE_YARDS`` of the shooter;
    - ``gk_distance_to_shooter``: yards between goalkeeper and shooter (small = the keeper
      has come out to close the angle);
    - ``gk_angle_off_line``: degrees between the keeper and the line from the ball to the
      centre of the goal (0 = perfectly positioned in the middle of the angle).

    Goalkeeper values are missing when the freeze frame has no goalkeeper.

    Args:
        shots: Needs ``location`` and ``shot_freeze_frame``.
        pitch: Pitch geometry.

    Returns:
        The four features per shot, aligned with ``shots``.
    """
    xy = location_xy(shots["location"])
    rows = [
        _view_features(x, y, frame, pitch)
        for x, y, frame in zip(xy["x"], xy["y"], shots["shot_freeze_frame"], strict=True)
    ]
    return pd.DataFrame(rows, index=shots.index)


def key_pass_features(
    key_pass_id: pd.Series, shot_location: pd.Series, key_passes: pd.DataFrame
) -> pd.DataFrame:
    """More detail on the pass that set up the shot (``assist_type`` gives its kind).

    - ``key_pass_height``: "Ground", "Low" or "High", or "None" without a key pass;
    - ``key_pass_length``: yards the pass travelled;
    - ``carry_after_pass``: yards between where the pass arrived and where the shot was
      taken: 0 for a first-time finish, large when the shooter ran with the ball first.

    The two numbers are missing for shots without a key pass.

    Args:
        key_pass_id: ``shot_key_pass_id`` per shot (missing = no key pass).
        shot_location: ``location`` per shot.
        key_passes: Output of ``data.build_key_pass_table``.

    Returns:
        The three features per shot, aligned with ``key_pass_id``.
    """
    passes = key_passes.set_index("id")
    matched = passes.reindex(key_pass_id.to_numpy()).set_axis(key_pass_id.index)
    height = matched["pass_height"].str.replace(" Pass", "", regex=False).fillna("None")
    has_pass = matched["pass_end_location"].notna()
    ends = matched.loc[has_pass, "pass_end_location"]
    pass_end = location_xy(ends).reindex(matched.index).astype(float)
    shot_xy = location_xy(shot_location)
    carry = np.hypot(shot_xy["x"] - pass_end["x"], shot_xy["y"] - pass_end["y"])
    return pd.DataFrame(
        {
            "key_pass_height": height,
            "key_pass_length": matched["pass_length"].astype(float),
            "carry_after_pass": carry,
        }
    )


def extra_features(shots: pd.DataFrame, key_passes: pd.DataFrame) -> pd.DataFrame:
    """All notebook-05 features, keyed by shot ``id`` for joining onto the model table.

    Args:
        shots: Cleaned open-play shots (``cleaning.clean_shots``): every one has a freeze
            frame (penalties, which have none, are already removed).
        key_passes: Output of ``data.build_key_pass_table``.

    Returns:
        ``id`` plus the features of ``shooter_view_features`` and ``key_pass_features``.
    """
    return pd.concat(
        [
            shots[["id"]],
            shooter_view_features(shots),
            key_pass_features(shots["shot_key_pass_id"], shots["location"], key_passes),
        ],
        axis=1,
    )


# ---------------------------------------------------------------- the model table

# Readable names for the columns that go into the model table.
FLAG_FEATURES: dict[str, str] = {
    "under_pressure": "under_pressure",
    "shot_first_time": "first_time",
    "shot_one_on_one": "one_on_one",
    "shot_aerial_won": "aerial_won",
    "shot_open_goal": "open_goal",
    "shot_redirect": "redirect",
}
ID_COLUMNS: tuple[str, ...] = ("id", "match_id", "competition", "team", "player", "position")


def build_feature_table(shots: pd.DataFrame, key_passes: pd.DataFrame) -> pd.DataFrame:
    """Build the model table: one row per open-play shot with the target and all features.

    Args:
        shots: The raw shot table from ``data.load_shot_table``.
        key_passes: The key-pass table from ``data.load_key_pass_table``.

    Returns:
        Identifiers (``ID_COLUMNS``), the target ``is_goal``, the benchmark
        ``statsbomb_xg``, and the features: location, geometry, categories, flags,
        game situation and freeze frame.
    """
    # Computed on all shots first: the shot before a rebound can be a free kick or penalty.
    situation = pd.DataFrame(
        {"rebound": is_rebound(shots), "after_ball_win": after_ball_win(shots)}
    )
    cleaned = clean_shots(shots)
    xy = location_xy(cleaned["location"])
    table = pd.DataFrame(
        {
            **{column: cleaned[column] for column in ID_COLUMNS},
            "is_goal": is_goal(cleaned),
            "statsbomb_xg": cleaned[BENCHMARK_COLUMN],
            "x": xy["x"],
            "y": xy["y"],
            "distance": shot_distance(xy["x"], xy["y"]),
            "angle": shot_angle(xy["x"], xy["y"]),
            "body_part": body_part_group(cleaned["shot_body_part"]),
            "technique": technique_group(cleaned["shot_technique"]),
            "play_pattern": play_pattern_group(cleaned["play_pattern"]),
            "assist_type": assist_type(cleaned["shot_key_pass_id"], key_passes),
            **{name: cleaned[column] for column, name in FLAG_FEATURES.items()},
            "rebound": situation.loc[cleaned.index, "rebound"],
            "after_ball_win": situation.loc[cleaned.index, "after_ball_win"],
        },
        index=cleaned.index,
    )
    return table.join(freeze_frame_features(cleaned)).reset_index(drop=True)
