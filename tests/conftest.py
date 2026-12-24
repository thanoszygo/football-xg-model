"""Shared pytest setup, loaded by pytest before any test module."""

import matplotlib

# Draw figures in memory only. The default backend on Windows opens Tk windows, which is
# slow, unnecessary in tests, and fails intermittently when Tk files cannot be read.
matplotlib.use("Agg")


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def model_table() -> pd.DataFrame:
    """A small synthetic model table: 800 shots in 40 matches, goals more likely when close.

    Every column a model reads is present, each category level appears, and the goal
    probability depends on distance, so a fitted model has something real to find.
    """
    rng = np.random.default_rng(0)
    n = 800
    x = rng.uniform(85, 118, n)
    y = rng.uniform(20, 60, n)
    distance = np.hypot(120 - x, 40 - y)
    angle = np.degrees(np.arctan2(8 * (120 - x), (120 - x) ** 2 + (40 - y) ** 2 - 16)) % 180
    goal_probability = 1 / (1 + np.exp(-(1.5 - 0.2 * distance)))

    def levels(*values: str) -> np.ndarray:
        # Every level at least once, the rest at random.
        return rng.permutation(np.resize(np.array(values), n))

    table = pd.DataFrame(
        {
            "id": [f"shot{i}" for i in range(n)],
            "match_id": np.repeat(np.arange(40), n // 40),
            "is_goal": rng.uniform(size=n) < goal_probability,
            "statsbomb_xg": goal_probability,
            "x": x,
            "y": y,
            "distance": distance,
            "angle": angle,
            "body_part": levels("Foot", "Foot", "Head", "Other"),
            "technique": levels("Normal", "Normal", "Volley", "Half Volley", "Lob", "Other"),
            "play_pattern": levels("Regular Play", "From Corner", "From Counter"),
            "assist_type": levels("None", "Cross", "Through ball", "Ground pass"),
            "defenders_in_cone": rng.integers(0, 5, n).astype(float),
            "nearest_defender_distance": rng.uniform(0.3, 8, n),
            "gk_distance_to_goal": rng.uniform(0.5, 12, n),
            # The notebook-05 features.
            "goal_visible": rng.uniform(0, 1, n),
            "gk_angle_off_line": rng.exponential(4, n),
            "carry_after_pass": rng.exponential(5, n),
        }
    )
    for flag in (
        "under_pressure",
        "first_time",
        "one_on_one",
        "aerial_won",
        "open_goal",
        "redirect",
        "rebound",
        "after_ball_win",
    ):
        table[flag] = rng.uniform(size=n) < 0.2
    table.loc[[3, 7], "gk_distance_to_goal"] = np.nan
    return table
