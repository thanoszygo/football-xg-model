"""Build-up and match-context features (notebook 06).

Four families of candidate features, each one a football idea that the shot table alone
does not contain:

- **build-up**: how long the attack took, how many passes it had, whether the shooter had
  just beaten a defender, whether the key pass swung in or away;
- **game state**: the score and the minute when the shot was taken, home or away;
- **weak foot**: the shot was taken with the foot the player uses less often;
- **team form and strength**: points in recent matches, shots taken by the shooting team
  and shots conceded by the opponent, **from earlier matches only**, so nothing from the
  match itself (or later) leaks into its own prediction.

Every function is pure except ``collect_event_context``, which reads the cached match events.
"""

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from football_xg.config import (
    COMPETITIONS,
    DRIBBLE_WINDOW_SECONDS,
    FORM_MATCHES,
    MIN_PASSES_FOR_FOOT,
    PATHS,
    Competition,
    PathsConfig,
)
from football_xg.data import load_events, load_matches
from football_xg.features import seconds_in_period

logger = logging.getLogger(__name__)

FEET: tuple[str, str] = ("Left Foot", "Right Foot")
EVENT_CONTEXT_COLUMNS: tuple[str, ...] = (
    "possession_seconds",
    "possession_passes",
    "dribble_before",
    "inswinging_pass",
    "outswinging_pass",
    "score_difference",
    "minute",
)


# ---------------------------------------------------------------- build-up and game state


def _column(events: pd.DataFrame, column: str) -> pd.Series:
    """A column that StatsBomb only includes when some event uses it (else all missing)."""
    return events[column] if column in events else pd.Series(None, index=events.index, dtype=object)


def _flag(events: pd.DataFrame, column: str) -> pd.Series:
    """A True/False column that StatsBomb only includes when some event uses it."""
    if column not in events:
        return pd.Series(False, index=events.index)
    return events[column].eq(True)


def possession_context(
    events: pd.DataFrame, dribble_window: float = DRIBBLE_WINDOW_SECONDS
) -> pd.DataFrame:
    """Build-up and game-state features of every shot in one match.

    Event order comes from StatsBomb's ``index`` (chronological within the match), so
    "before the shot" never depends on clock rounding.

    Args:
        events: All events of one match (``data.load_events``).
        dribble_window: Seconds before the shot in which a completed dribble counts.

    Returns:
        One row per shot, indexed by shot ``id``, with the columns in
        ``EVENT_CONTEXT_COLUMNS``:
        ``possession_seconds`` (time from the first event of the possession to the shot),
        ``possession_passes`` (passes by the shooting team in that possession before the
        shot), ``dribble_before`` (the shooter completed a dribble within the window),
        ``inswinging_pass`` / ``outswinging_pass`` (how the key pass curved),
        ``score_difference`` (shooting team's goals minus the opponent's, before the shot)
        and ``minute``.
    """
    events = events.sort_values("index").assign(clock=seconds_in_period(events["timestamp"]))
    shots = events[events["type"].eq("Shot")]
    starts = events.groupby(["period", "possession"])["clock"].min()

    passes = events[events["type"].eq("Pass")]
    dribbles = events[
        events["type"].eq("Dribble") & _column(events, "dribble_outcome").eq("Complete")
    ]
    scored = events["type"].eq("Shot") & _column(events, "shot_outcome").eq("Goal")
    goals = events[scored | events["type"].eq("Own Goal For")]
    by_id = events.set_index("id")
    inswing, outswing = _flag(by_id, "pass_inswinging"), _flag(by_id, "pass_outswinging")

    rows = []
    for shot in shots.itertuples():
        same_possession = (passes["period"] == shot.period) & (
            passes["possession"] == shot.possession
        )
        earlier = passes["index"] < shot.index
        recent_dribble = (
            (dribbles["player_id"] == shot.player_id)
            & (dribbles["period"] == shot.period)
            & (dribbles["index"] < shot.index)
            & (dribbles["clock"] >= shot.clock - dribble_window)
        )
        before = goals[goals["index"] < shot.index]
        key_pass = shot.shot_key_pass_id if isinstance(shot.shot_key_pass_id, str) else None
        rows.append(
            {
                "id": shot.id,
                "possession_seconds": max(shot.clock - starts[(shot.period, shot.possession)], 0.0),
                "possession_passes": int(
                    (same_possession & earlier & passes["team"].eq(shot.team)).sum()
                ),
                "dribble_before": bool(recent_dribble.any()),
                "inswinging_pass": bool(key_pass is not None and inswing.get(key_pass, False)),
                "outswinging_pass": bool(key_pass is not None and outswing.get(key_pass, False)),
                "score_difference": int(
                    before["team"].eq(shot.team).sum() - before["team"].ne(shot.team).sum()
                ),
                "minute": int(shot.minute),
            }
        )
    return pd.DataFrame(rows, columns=["id", *EVENT_CONTEXT_COLUMNS]).set_index("id")


# ---------------------------------------------------------------- weak foot


def pass_foot_counts(events: pd.DataFrame) -> pd.DataFrame:
    """Passes per player with each foot, in one match (or any set of events).

    Returns:
        Indexed by ``player_id``, one column per foot in ``FEET`` (0 if never used).
    """
    feet = events[events["type"].eq("Pass") & _column(events, "pass_body_part").isin(FEET)]
    counts = pd.crosstab(feet["player_id"], feet["pass_body_part"])
    return counts.reindex(columns=list(FEET), fill_value=0)


def dominant_foot(counts: pd.DataFrame, min_passes: int = MIN_PASSES_FOR_FOOT) -> pd.Series:
    """Each player's stronger foot: the one used for most passes.

    Passes say nothing about whether a shot was scored, so using all of a player's passes
    does not leak the target.

    Args:
        counts: ``pass_foot_counts`` summed over the season.
        min_passes: Below this many foot passes, the foot stays unknown (missing).

    Returns:
        "Left Foot" / "Right Foot" per ``player_id``; missing if too few passes or a tie.
    """
    left, right = counts[FEET[0]], counts[FEET[1]]
    foot = pd.Series(np.select([left > right, right > left], list(FEET), default=""), counts.index)
    return foot.where((left + right >= min_passes) & foot.ne("")).replace("", np.nan)


def weak_foot(player_id: pd.Series, body_part: pd.Series, dominant: pd.Series) -> pd.Series:
    """True if a foot shot was taken with the player's weaker foot.

    Headers, other body parts and players with an unknown stronger foot are False.
    """
    stronger = player_id.map(dominant)
    return body_part.isin(FEET) & stronger.notna() & body_part.ne(stronger)


# ---------------------------------------------------------------- team form and strength


def team_matches(shots: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match: date, opponent, points and shots for and against.

    Args:
        shots: The raw shot table (all shots, with the match metadata columns).

    Returns:
        Columns ``match_id``, ``competition``, ``match_date``, ``team``, ``opponent``,
        ``points``, ``shots_for``, ``shots_against``.
    """
    matches = shots.drop_duplicates("match_id")[
        [
            "match_id",
            "competition",
            "match_date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
        ]
    ]
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        own, against = matches[f"{side}_score"], matches[f"{other}_score"]
        sides.append(
            pd.DataFrame(
                {
                    "match_id": matches["match_id"],
                    "competition": matches["competition"],
                    "match_date": pd.to_datetime(matches["match_date"]),
                    "team": matches[f"{side}_team"],
                    "opponent": matches[f"{other}_team"],
                    "points": np.select([own > against, own == against], [3, 1], default=0),
                }
            )
        )
    table = pd.concat(sides, ignore_index=True)
    shot_counts = shots.groupby(["match_id", "team"]).size().rename("shots_for")
    table = table.join(shot_counts, on=["match_id", "team"]).fillna({"shots_for": 0})
    against = table.set_index(["match_id", "team"])["shots_for"].rename("shots_against")
    table = table.join(against, on=["match_id", "opponent"])
    return table


def team_history(table: pd.DataFrame, form_matches: int = FORM_MATCHES) -> pd.DataFrame:
    """Each team's form and strength **before** each match.

    Every value uses only the team's earlier matches of the season (``shift(1)``), so a
    match never sees its own result. A team's first match has no history: missing.

    Args:
        table: Output of ``team_matches``.
        form_matches: How many previous matches the form averages.

    Returns:
        Indexed by (``match_id``, ``team``): ``form`` (points per match over the last
        ``form_matches``), ``shots_per_match`` and ``shots_conceded_per_match`` (season so
        far).
    """
    ordered = table.sort_values(["team", "match_date"])
    by_team = ordered.groupby("team")
    history = pd.DataFrame(
        {
            "form": by_team["points"].transform(
                lambda s: s.shift(1).rolling(form_matches, min_periods=1).mean()
            ),
            "shots_per_match": by_team["shots_for"].transform(
                lambda s: s.shift(1).expanding().mean()
            ),
            "shots_conceded_per_match": by_team["shots_against"].transform(
                lambda s: s.shift(1).expanding().mean()
            ),
        }
    )
    return history.set_index(pd.MultiIndex.from_frame(ordered[["match_id", "team"]]))


# ---------------------------------------------------------------- everything together


def context_features(
    shots: pd.DataFrame,
    event_context: pd.DataFrame,
    dominant: pd.Series,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """All notebook-06 candidate features, keyed by shot ``id``.

    Args:
        shots: Cleaned open-play shots (``cleaning.clean_shots``).
        event_context: ``possession_context`` of every match, concatenated.
        dominant: ``dominant_foot`` per ``player_id``.
        history: ``team_history`` of every team.

    Returns:
        ``id``, the columns in ``EVENT_CONTEXT_COLUMNS``, ``home``, ``weak_foot``,
        ``team_form``, ``opponent_form``, ``team_shots_per_match`` and
        ``opponent_shots_conceded_per_match``.
    """
    opponent = shots["home_team"].where(shots["team"].ne(shots["home_team"]), shots["away_team"])
    own = history.reindex(pd.MultiIndex.from_arrays([shots["match_id"], shots["team"]]))
    other = history.reindex(pd.MultiIndex.from_arrays([shots["match_id"], opponent]))
    return pd.DataFrame(
        {
            "id": shots["id"].to_numpy(),
            **{c: event_context[c].reindex(shots["id"]).to_numpy() for c in EVENT_CONTEXT_COLUMNS},
            "home": shots["team"].eq(shots["home_team"]).to_numpy(),
            "weak_foot": weak_foot(
                shots["player_id"], shots["shot_body_part"], dominant
            ).to_numpy(),
            "team_form": own["form"].to_numpy(),
            "opponent_form": other["form"].to_numpy(),
            "team_shots_per_match": own["shots_per_match"].to_numpy(),
            "opponent_shots_conceded_per_match": other["shots_conceded_per_match"].to_numpy(),
        }
    )


def collect_event_context(
    competitions: Iterable[Competition] = COMPETITIONS, paths: PathsConfig = PATHS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every cached match once: the shots' build-up context and the passes per foot.

    Returns:
        ``possession_context`` of all shots (indexed by shot ``id``), and the season's
        ``pass_foot_counts`` summed per ``player_id``.
    """
    contexts, feet = [], []
    for competition in competitions:
        for match_id in load_matches(competition, paths)["match_id"]:
            events = load_events(int(match_id), paths)
            contexts.append(possession_context(events))
            feet.append(pass_foot_counts(events))
        logger.info("%s: build-up context collected", competition.name)
    counts = pd.concat(feet).groupby(level=0).sum()
    return pd.concat(contexts), counts
