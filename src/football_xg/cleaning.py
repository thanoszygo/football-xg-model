"""Cleaning: turn the raw shot table into the rows and columns the model may use.

Each step implements a decision from notebook 02 §8 (the number in brackets). Cleaning only
fixes *data* facts (which rows, which columns, what a missing value means). Turning columns
into model features (grouping categories, geometry, freeze frames) lives in ``features.py``.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Known only after the shot: a model using them would "see the future" (decision 1).
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "shot_end_location",
    "duration",
    "shot_deflected",
    "shot_saved_off_target",
    "shot_saved_to_post",
    "out",
    "related_events",
    "home_score",
    "away_score",
)

# No information about the shot (decision 3); `shot_type` is constant after step 1, and
# `shot_follows_dribble` has 15 "yes" values in open play, too few to learn from (decision 9).
UNINFORMATIVE_COLUMNS: tuple[str, ...] = (
    "type",
    "off_camera",
    "shot_type",
    "shot_follows_dribble",
)

# Yes/no flags stored as True-or-missing: missing means "no" (decision 4).
FLAG_COLUMNS: tuple[str, ...] = (
    "under_pressure",
    "shot_first_time",
    "shot_one_on_one",
    "shot_aerial_won",
    "shot_open_goal",
    "shot_redirect",
)

# StatsBomb's own xG: kept as the benchmark, never a feature (decision 2).
BENCHMARK_COLUMN = "shot_statsbomb_xg"


def clean_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Keep open-play shots and only the columns a model may use; make flags True/False.

    Steps (each logged with its row or column count):
    1. keep open-play shots: penalties, direct free kicks and direct corners are different
       situations, handled outside the model (decisions 6, 7);
    2. drop leakage and uninformative columns (decisions 1, 3, 9);
    3. turn the yes/no flags into True/False (decision 4).

    Args:
        shots: The raw shot table from ``data.load_shot_table``.

    Returns:
        A new frame: one row per open-play shot, original index kept. The benchmark column
        ``shot_statsbomb_xg`` is kept (decision 2).
    """
    open_play = shots[shots["shot_type"] == "Open Play"]
    logger.info(
        "Step 1: kept %d open-play shots of %d (dropped %d penalties, free kicks, corners)",
        len(open_play),
        len(shots),
        len(shots) - len(open_play),
    )

    # errors="ignore": a column absent from this table (e.g. a small test frame) is fine.
    to_drop = [*LEAKAGE_COLUMNS, *UNINFORMATIVE_COLUMNS]
    cleaned = open_play.drop(columns=to_drop, errors="ignore")
    logger.info("Step 2: dropped %d columns", open_play.shape[1] - cleaned.shape[1])

    flags = {flag: cleaned[flag].eq(True) for flag in FLAG_COLUMNS if flag in cleaned}
    cleaned = cleaned.assign(**flags)
    logger.info("Step 3: %d flags turned into True/False", len(flags))
    return cleaned
