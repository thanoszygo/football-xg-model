"""Finishing: do some players score more than their chances are worth (notebook 07)?

xG rates the chance for an average player. A player's goals minus their xG is therefore
their finishing above average, plus luck. These functions measure both parts: the
uncertainty of the gap, and whether the gap repeats (a skill) or not (mostly luck).
"""

import numpy as np
import pandas as pd

# A player needs this many shots to be listed: with fewer, the luck band is wider than
# almost any real finishing difference (notebook 07 §1).
MIN_PLAYER_SHOTS: int = 40


def finishing_table(
    shots: pd.DataFrame,
    xg: pd.Series | np.ndarray,
    by: str = "player",
    min_shots: int = MIN_PLAYER_SHOTS,
) -> pd.DataFrame:
    """Goals, xG and their gap per player (or per team), with a 95% luck band.

    If a player were exactly average, their goal count would vary around their xG with
    variance Σp(1−p) (each shot a coin with its own probability). The band is
    ±1.96 × √Σp(1−p): a gap outside it is unlikely to be luck alone.

    Args:
        shots: Needs the ``by`` column, ``team`` and ``is_goal``.
        xg: The model's xG for the same shots.
        by: The column to group by: "player" or "team".
        min_shots: Groups with fewer shots are left out.

    Returns:
        One row per group (index = ``by``): ``team`` (only per player: the team they shot
        most for), ``shots``, ``goals``, ``xg``, ``goals_minus_xg``, ``luck_band`` and
        ``xg_per_shot``, sorted by ``goals_minus_xg``.
    """
    frame = shots[list(dict.fromkeys([by, "team"]))].assign(
        goal=shots["is_goal"].astype(float).to_numpy(), xg=np.asarray(xg, float)
    )
    frame["variance"] = frame["xg"] * (1 - frame["xg"])
    grouped = frame.groupby(by)
    table = pd.DataFrame(
        {
            "shots": grouped.size(),
            "goals": grouped["goal"].sum().astype(int),
            "xg": grouped["xg"].sum(),
            "luck_band": 1.96 * np.sqrt(grouped["variance"].sum()),
        }
    )
    table["goals_minus_xg"] = table["goals"] - table["xg"]
    table["xg_per_shot"] = table["xg"] / table["shots"]
    columns = ["shots", "goals", "xg", "goals_minus_xg", "luck_band", "xg_per_shot"]
    if by != "team":
        table["team"] = grouped["team"].agg(lambda t: t.value_counts().index[0])
        columns = ["team", *columns]
    return table.loc[table["shots"] >= min_shots, columns].sort_values("goals_minus_xg")


def split_half(
    shots: pd.DataFrame,
    xg: pd.Series | np.ndarray,
    min_shots: int = MIN_PLAYER_SHOTS,
    seed: int = 0,
) -> pd.DataFrame:
    """Each player's numbers in two random halves of their matches.

    If a number reflects a skill, a player who is high in one half is high in the other
    too (the two halves correlate). If it is mostly luck, the halves are unrelated.

    Matches, not shots, are split: shots of one match share conditions (opponent, keeper),
    so splitting shots would make the halves look more alike than they are.

    Args:
        shots: Needs ``player``, ``match_id`` and ``is_goal``.
        xg: The model's xG for the same shots.
        min_shots: Players with fewer shots in total are left out.
        seed: Seed of the random split.

    Returns:
        One row per player: ``finishing_a`` / ``finishing_b`` (goals minus xG per shot) and
        ``xg_per_shot_a`` / ``xg_per_shot_b`` (chance quality) in each half.
    """
    rng = np.random.default_rng(seed)
    match_ids = np.sort(shots["match_id"].unique())
    half_of = pd.Series(rng.integers(0, 2, len(match_ids)), index=match_ids)
    frame = pd.DataFrame(
        {
            "player": shots["player"].to_numpy(),
            "half": shots["match_id"].map(half_of).map({0: "a", 1: "b"}).to_numpy(),
            "gap": shots["is_goal"].astype(float).to_numpy() - np.asarray(xg, float),
            "xg": np.asarray(xg, float),
        }
    )
    counts = frame.groupby("player").size()
    frame = frame[frame["player"].isin(counts.index[counts >= min_shots])]
    means = frame.pivot_table(index="player", columns="half", values=["gap", "xg"], aggfunc="mean")
    means.columns = [
        f"{'finishing' if value == 'gap' else 'xg_per_shot'}_{half}"
        for value, half in means.columns
    ]
    return means.dropna()[["finishing_a", "finishing_b", "xg_per_shot_a", "xg_per_shot_b"]]


def season_halves(
    shots: pd.DataFrame,
    predictors: dict[str, pd.Series | np.ndarray],
    dates: pd.Series,
) -> pd.DataFrame:
    """Each team's numbers per match in the first and the second half of its season.

    The test of a team-level number: does what a team did *before* predict the goals it
    scores *afterwards*? Goals are noisy; if xG is the better measure of a team's attack,
    first-half xG predicts second-half goals better than first-half goals do.

    Args:
        shots: Needs ``team``, ``match_id`` and ``is_goal``.
        predictors: Name → per-shot values to sum per match (e.g. our xG, StatsBomb's xG).
        dates: The match date of each shot, aligned with ``shots``.

    Returns:
        One row per team: ``goals_first`` and ``goals_second`` (goals per match in each
        half of its matches, by date) and ``<name>_first`` per predictor (per match).
        Only matches in which the team took a shot count.
    """
    values = {"goals": shots["is_goal"].astype(float).to_numpy()}
    values |= {name: np.asarray(p, float) for name, p in predictors.items()}
    frame = pd.DataFrame(
        {"team": shots["team"].to_numpy(), "match_id": shots["match_id"].to_numpy()}
        | {"date": pd.to_datetime(np.asarray(dates))}
        | values
    )
    per_match = frame.groupby(["team", "match_id"]).agg(
        {"date": "first", **{name: "sum" for name in values}}
    )
    per_match = per_match.sort_values("date").reset_index()
    order = per_match.groupby("team").cumcount()
    size = per_match.groupby("team")["match_id"].transform("size")
    per_match["half"] = np.where(order < size // 2, "first", "second")
    means = per_match.pivot_table(index="team", columns="half", values=list(values))
    table = pd.DataFrame({f"{name}_first": means[(name, "first")] for name in values})
    table["goals_second"] = means[("goals", "second")]
    return table


def second_half_accuracy(halves: pd.DataFrame) -> pd.DataFrame:
    """How well each first-half number predicts a team's second-half goals per match.

    Args:
        halves: Output of ``season_halves``.

    Returns:
        One row per predictor (``goals`` first, then the others): ``correlation`` with
        second-half goals (higher = better) and ``mean_abs_error`` in goals per match
        (lower = better), sorted best first.
    """
    target = halves["goals_second"]
    rows = {
        column.removesuffix("_first"): {
            "correlation": float(np.corrcoef(halves[column], target)[0, 1]),
            "mean_abs_error": float((halves[column] - target).abs().mean()),
        }
        for column in halves.columns
        if column.endswith("_first")
    }
    return pd.DataFrame(rows).T.sort_values("correlation", ascending=False)
