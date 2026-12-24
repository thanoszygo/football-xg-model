"""Descriptive statistics for the exploratory data analysis."""

import numpy as np
import pandas as pd

from football_xg.features import is_goal

# z-value for a 95% confidence interval.
_Z_95 = 1.96


def wilson_interval(
    successes: pd.Series, trials: pd.Series, z: float = _Z_95
) -> tuple[pd.Series, pd.Series]:
    """Wilson score confidence interval for a proportion (e.g. a goal rate).

    Preferred over the textbook ``p ± z·sqrt(p(1-p)/n)``, which misbehaves for small
    samples and rates close to 0 or 1 (it can even go below 0). Wilson stays within [0, 1].

    Returns:
        Lower and upper bound of the interval, per group.
    """
    p = successes / trials
    centre = (p + z**2 / (2 * trials)) / (1 + z**2 / trials)
    half_width = (z / (1 + z**2 / trials)) * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
    # Clip: with 0 or all successes, rounding can leave the bound a hair outside [0, 1].
    return (centre - half_width).clip(0, 1), (centre + half_width).clip(0, 1)


def _target(shots: pd.DataFrame) -> pd.Series:
    """The target as True/False: the model table's ``is_goal``, or derived from the raw table."""
    return shots["is_goal"] if "is_goal" in shots else is_goal(shots)


def goal_rate_table(shots: pd.DataFrame, by: str | list[str] | pd.Series) -> pd.DataFrame:
    """Shots, goals and goal rate (with a 95% Wilson interval) per group.

    Args:
        shots: Rows of the raw shot table (needs ``shot_outcome``) or of the model table
            (needs ``is_goal``).
        by: Column name(s) or a Series aligned with ``shots`` to group by.

    Returns:
        One row per group: ``shots``, ``goals``, ``goal_rate``, ``ci_low``, ``ci_high``.
        Groups keep their order if ``by`` is an ordered categorical.
    """
    # Group the frame (not the target Series), so `by` can name columns of `shots`.
    grouped = shots.assign(_goal=_target(shots)).groupby(by, observed=True)["_goal"]
    table = pd.DataFrame({"shots": grouped.size(), "goals": grouped.sum()})
    table["goal_rate"] = table["goals"] / table["shots"]
    table["ci_low"], table["ci_high"] = wilson_interval(table["goals"], table["shots"])
    return table


def readable_rate_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format a ``goal_rate_table`` for reading: plain column names, rates as percentages.

    Example row: Shots "4,272", Goals "568", Goal rate "13.3%", 95% interval "12.3% - 14.3%".
    Any extra columns (e.g. a median distance) are kept as they are.
    """
    readable = pd.DataFrame(
        {
            "Shots": table["shots"].map("{:,}".format),
            "Goals": table["goals"].map("{:,}".format),
            "Goal rate": table["goal_rate"].map("{:.1%}".format),
            "95% interval": [
                f"{low:.1%} - {high:.1%}"
                for low, high in zip(table["ci_low"], table["ci_high"], strict=True)
            ],
        },
        index=table.index,
    )
    extra = table.drop(columns=["shots", "goals", "goal_rate", "ci_low", "ci_high"])
    return readable.join(extra)


def goals_vs_expected(
    shots: pd.DataFrame, by: str | pd.Series, baseline: pd.Series, z: float = _Z_95
) -> pd.DataFrame:
    """Compare each group's goals with the goals it would score at the pooled goal rate.

    "Expected" means: give every shot the goal rate of *all* shots in its baseline group
    (e.g. its distance band), then add these up per group. A group whose shots are just as
    likely to be scored as everyone's from the same distance gets a ratio of 1 (100%).

    Example: a league takes 10 shots from 6-9 yards, where all leagues together score 22%.
    Those shots add 10 x 0.22 = 2.2 expected goals.

    Args:
        shots: Rows of the raw shot table (``shot_outcome``) or the model table (``is_goal``).
        by: Column name or a Series aligned with ``shots`` to compare (e.g. league).
        baseline: Series aligned with ``shots`` defining like-for-like shots (e.g. distance band).
        z: z-value of the interval.

    Returns:
        One row per group: ``goals``, ``expected``, ``ratio`` (= goals / expected),
        ``ci_low``, ``ci_high``. The interval treats the number of goals as a Poisson
        count (± z·√goals), a good approximation from a few dozen goals upwards.
    """
    goal = _target(shots).astype(float)
    expected = goal.groupby(baseline, observed=True).transform("mean")
    keys = shots[by] if isinstance(by, str) else by
    table = pd.DataFrame(
        {"goals": goal.groupby(keys).sum(), "expected": expected.groupby(keys).sum()}
    )
    table["ratio"] = table["goals"] / table["expected"]
    margin = z * np.sqrt(table["goals"])
    table["ci_low"] = ((table["goals"] - margin) / table["expected"]).clip(lower=0)
    table["ci_high"] = (table["goals"] + margin) / table["expected"]
    return table
