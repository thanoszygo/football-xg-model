"""Download StatsBomb Open Data and cache it locally as parquet.

Raw data is cached exactly as received, one file per competition-season (matches)
and one file per match (events), so nothing is ever downloaded twice and an
interrupted download resumes where it stopped. No cleaning happens here, apart from one
fix: club names are made the same in events and match lists (``standardise_team_names``).
"""

import logging
import time
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from statsbombpy import public as statsbomb_public
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

from football_xg.config import COMPETITIONS, PATHS, TEAM_NAME_FIXES, Competition, PathsConfig

logger = logging.getLogger(__name__)

# statsbombpy warns on every call that no API credentials were given. We only use the
# free open data, so the warning carries no information and would flood the logs.
warnings.filterwarnings("ignore", category=NoAuthWarning)

_HTTP_TIMEOUT_SECONDS = 30
_HTTP_ATTEMPTS = 3


def _get_json(url: str) -> Any:
    """Download and parse a JSON file, with a timeout and retries.

    Replaces statsbombpy's own ``get_response``, which calls ``requests.get`` without a
    timeout: a single stalled connection then blocks the whole build forever.
    """
    for attempt in range(1, _HTTP_ATTEMPTS + 1):
        try:
            response = requests.get(url, timeout=_HTTP_TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            if attempt == _HTTP_ATTEMPTS:
                raise
            logger.warning("Request failed (%s); retry %d/%d", error, attempt, _HTTP_ATTEMPTS - 1)
            time.sleep(2**attempt)  # back off: 2 s, then 4 s


# statsbombpy looks this function up at call time, so replacing it here routes every
# open-data download (matches, events) through _get_json.
statsbomb_public.get_response = _get_json

# zstd gave ~30% smaller files than the default (snappy) on a sample match.
_PARQUET_COMPRESSION = "zstd"

# Match metadata attached to every shot (the rest of the match table stays in the raw cache).
MATCH_COLUMNS: tuple[str, ...] = (
    "match_id",
    "match_date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
)

# Columns later steps depend on. Checked on the combined shot table, because StatsBomb
# only includes a column in a match's events if at least one event in that match uses it.
REQUIRED_SHOT_COLUMNS: frozenset[str] = frozenset(
    {
        "id",
        "match_id",
        "period",
        "minute",
        "second",
        "team",
        "player",
        "location",
        "play_pattern",
        "under_pressure",
        "shot_outcome",
        "shot_type",
        "shot_body_part",
        "shot_technique",
        "shot_first_time",
        "shot_key_pass_id",
        "shot_end_location",
        "shot_freeze_frame",
        "shot_statsbomb_xg",
    }
)


def _make_parquet_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Store columns that mix value types (e.g. int and str) as text; keep missing values.

    Parquet allows one type per column. StatsBomb sometimes breaks this: a match with
    two managers (caretaker + new manager) has manager_id "4711, 3626" instead of 4711.
    Converting such a column to text keeps every value, only its representation changes.
    """
    mixed = [
        column
        for column in frame.columns
        if frame[column].dtype == object and len(set(map(type, frame[column].dropna()))) > 1
    ]
    if mixed:
        logger.debug("Storing mixed-type columns as text: %s", mixed)
    return frame.assign(
        **{
            column: frame[column].where(frame[column].isna(), frame[column].astype(str))
            for column in mixed
        }
    )


def _read_or_fetch(path: Path, fetch: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Return the parquet file at ``path``, downloading it with ``fetch`` if missing.

    The file is written to a temporary name first and then renamed. A rename is atomic,
    so an interrupted download never leaves a half-written file that would later be
    mistaken for a valid cache entry.

    The result is always read back from disk, so a first (downloaded) and a second
    (cached) call return identical frames, including dtypes.
    """
    if not path.exists():
        frame = _make_parquet_safe(fetch())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        frame.to_parquet(tmp_path, compression=_PARQUET_COMPRESSION, index=False)
        tmp_path.replace(path)
    return pd.read_parquet(path)


def load_matches(competition: Competition, paths: PathsConfig = PATHS) -> pd.DataFrame:
    """Load the match list of one competition-season, from cache or StatsBomb.

    Args:
        competition: The competition-season to load.
        paths: Filesystem layout; tests pass one rooted in a temporary folder.

    Returns:
        One row per match, with StatsBomb's match metadata columns.
    """
    path = paths.matches_dir / f"{competition.competition_id}_{competition.season_id}.parquet"
    return _read_or_fetch(
        path,
        lambda: sb.matches(
            competition_id=competition.competition_id, season_id=competition.season_id
        ),
    )


def load_events(match_id: int, paths: PathsConfig = PATHS) -> pd.DataFrame:
    """Load every event of one match, from cache or StatsBomb.

    Args:
        match_id: StatsBomb match ID.
        paths: Filesystem layout; tests pass one rooted in a temporary folder.

    Returns:
        One row per event (passes, shots, duels, ...), as returned by statsbombpy.
    """
    path = paths.events_dir / f"{match_id}.parquet"
    return standardise_team_names(_read_or_fetch(path, lambda: sb.events(match_id=match_id)))


def standardise_team_names(events: pd.DataFrame) -> pd.DataFrame:
    """Give each club the name the match list uses (``config.TEAM_NAME_FIXES``).

    Without it, a club named "Caen" in some events and "Stade Malherbe Caen" in the match
    list counts as two teams, and its shots do not match its home or away side.
    """
    columns = [column for column in ("team", "possession_team") if column in events]
    return events.assign(**{column: events[column].replace(TEAM_NAME_FIXES) for column in columns})


def _check_required_columns(frame: pd.DataFrame, required: Iterable[str]) -> None:
    """Raise a clear error if any required column is missing."""
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Shot table is missing required columns: {missing}")


def _competition_shots(competition: Competition, paths: PathsConfig) -> pd.DataFrame:
    """Return all shots of one competition-season, with match metadata attached."""
    matches = load_matches(competition, paths)
    logger.info("%s: %d matches", competition.name, len(matches))

    shot_frames: list[pd.DataFrame] = []
    for i, match_id in enumerate(matches["match_id"], start=1):
        events = load_events(int(match_id), paths)
        shot_frames.append(events[events["type"] == "Shot"])
        if i % 50 == 0 or i == len(matches):
            logger.info("%s: %d/%d matches loaded", competition.name, i, len(matches))
    shots = pd.concat(shot_frames, ignore_index=True)

    # validate="many_to_one": many shots per match, exactly one metadata row per match.
    match_info = matches[list(MATCH_COLUMNS)].assign(competition=competition.name)
    shots = shots.merge(match_info, on="match_id", how="left", validate="many_to_one")
    # Every shot must belong to one of the two teams of its match; a new name variant
    # would break home/away and team features silently, so say so loudly.
    stranger = ~(shots["team"].eq(shots["home_team"]) | shots["team"].eq(shots["away_team"]))
    if stranger.any():
        logger.warning(
            "%s: %d shots by a team named neither home nor away: %s (add to TEAM_NAME_FIXES)",
            competition.name,
            stranger.sum(),
            sorted(shots.loc[stranger, "team"].unique()),
        )
    return shots


def build_shot_table(
    competitions: Iterable[Competition] = COMPETITIONS, paths: PathsConfig = PATHS
) -> pd.DataFrame:
    """Collect every shot of the given competitions into one table and save it.

    All shots are kept (penalties, free kicks, own-goal edge cases): deciding what to
    exclude belongs after the EDA. Raw events are downloaded only if not cached.

    Args:
        competitions: Competition-seasons to include.
        paths: Filesystem layout; the table is written to ``paths.shots_path``.

    Returns:
        One row per shot: all StatsBomb event columns, plus ``competition`` (our label)
        and the columns in ``MATCH_COLUMNS``.
    """
    shots = pd.concat(
        [_competition_shots(competition, paths) for competition in competitions],
        ignore_index=True,
    )
    # Events of every type share one column set, so columns that only other event types
    # use (e.g. pass_length) are empty for every shot. They carry no information here.
    shots = shots.dropna(axis="columns", how="all")
    _check_required_columns(shots, REQUIRED_SHOT_COLUMNS)

    paths.shots_path.parent.mkdir(parents=True, exist_ok=True)
    _make_parquet_safe(shots).to_parquet(
        paths.shots_path, compression=_PARQUET_COMPRESSION, index=False
    )
    logger.info("Saved %d shots (%d columns) to %s", len(shots), shots.shape[1], paths.shots_path)
    return load_shot_table(paths)


def load_shot_table(paths: PathsConfig = PATHS) -> pd.DataFrame:
    """Load the shot table built by ``build_shot_table``.

    Raises:
        FileNotFoundError: If the table has not been built yet.
    """
    if not paths.shots_path.exists():
        raise FileNotFoundError(
            f"{paths.shots_path} not found. Build it first: uv run python scripts/build_dataset.py"
        )
    return pd.read_parquet(paths.shots_path)


# Pass attributes kept for key passes. StatsBomb only includes a column in a match's events
# if some event in that match uses it, so missing columns are added as empty.
KEY_PASS_COLUMNS: tuple[str, ...] = (
    "id",
    "match_id",
    "location",
    "pass_end_location",
    "pass_length",
    "pass_height",
    "pass_type",
    "pass_technique",
    "pass_cross",
    "pass_cut_back",
    "pass_through_ball",
    "pass_switch",
)


def _competition_key_passes(competition: Competition, paths: PathsConfig) -> pd.DataFrame:
    """Return every key pass (a pass followed directly by a shot) of one competition-season."""
    frames: list[pd.DataFrame] = []
    for match_id in load_matches(competition, paths)["match_id"]:
        events = load_events(int(match_id), paths)
        # pass_shot_assist: the pass led to a shot that missed; pass_goal_assist: to a goal.
        is_key_pass = events["type"].eq("Pass") & (
            events.get("pass_shot_assist", pd.Series(False, index=events.index)).eq(True)
            | events.get("pass_goal_assist", pd.Series(False, index=events.index)).eq(True)
        )
        frames.append(events.loc[is_key_pass].reindex(columns=list(KEY_PASS_COLUMNS)))
    logger.info("%s: key passes collected", competition.name)
    return pd.concat(frames, ignore_index=True)


def build_key_pass_table(
    competitions: Iterable[Competition] = COMPETITIONS, paths: PathsConfig = PATHS
) -> pd.DataFrame:
    """Collect every key pass of the given competitions into one table and save it.

    A shot's ``shot_key_pass_id`` points to one of these rows; joining them tells *how*
    the chance was created (cross, through ball, ...).

    Returns:
        One row per key pass, with the columns in ``KEY_PASS_COLUMNS``.
    """
    key_passes = pd.concat(
        [_competition_key_passes(competition, paths) for competition in competitions],
        ignore_index=True,
    )
    paths.key_passes_path.parent.mkdir(parents=True, exist_ok=True)
    _make_parquet_safe(key_passes).to_parquet(
        paths.key_passes_path, compression=_PARQUET_COMPRESSION, index=False
    )
    logger.info("Saved %d key passes to %s", len(key_passes), paths.key_passes_path)
    return load_key_pass_table(paths)


def load_key_pass_table(paths: PathsConfig = PATHS) -> pd.DataFrame:
    """Load the table built by ``build_key_pass_table``.

    Raises:
        FileNotFoundError: If the table has not been built yet.
    """
    if not paths.key_passes_path.exists():
        raise FileNotFoundError(
            f"{paths.key_passes_path} not found. "
            "Build it first: uv run python scripts/build_features.py"
        )
    return pd.read_parquet(paths.key_passes_path)


def save_feature_table(table: pd.DataFrame, paths: PathsConfig = PATHS) -> None:
    """Save the model table built by ``features.build_feature_table``."""
    paths.features_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.features_path, compression=_PARQUET_COMPRESSION, index=False)
    logger.info("Saved %d rows x %d columns to %s", *table.shape, paths.features_path)


def load_feature_table(paths: PathsConfig = PATHS) -> pd.DataFrame:
    """Load the model table saved by ``save_feature_table``.

    Raises:
        FileNotFoundError: If the table has not been built yet.
    """
    if not paths.features_path.exists():
        raise FileNotFoundError(
            f"{paths.features_path} not found. "
            "Build it first: uv run python scripts/build_features.py"
        )
    return pd.read_parquet(paths.features_path)


def save_extra_features(table: pd.DataFrame, paths: PathsConfig = PATHS) -> None:
    """Save the table built by ``features.extra_features``."""
    paths.extra_features_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.extra_features_path, compression=_PARQUET_COMPRESSION, index=False)
    logger.info("Saved %d rows x %d columns to %s", *table.shape, paths.extra_features_path)


def load_feature_table_with_extras(paths: PathsConfig = PATHS) -> pd.DataFrame:
    """The model table with the notebook-05 features joined on by shot ``id``.

    Raises:
        FileNotFoundError: If either table has not been built yet.
    """
    if not paths.extra_features_path.exists():
        raise FileNotFoundError(
            f"{paths.extra_features_path} not found. "
            "Build it first: uv run python scripts/build_features.py"
        )
    extra = pd.read_parquet(paths.extra_features_path)
    return load_feature_table(paths).merge(extra, on="id", how="left", validate="1:1")


def save_context_features(table: pd.DataFrame, paths: PathsConfig = PATHS) -> None:
    """Save the table built by ``context.context_features``."""
    paths.context_features_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.context_features_path, compression=_PARQUET_COMPRESSION, index=False)
    logger.info("Saved %d rows x %d columns to %s", *table.shape, paths.context_features_path)


def load_model_table(paths: PathsConfig = PATHS) -> pd.DataFrame:
    """The model table with the notebook-05 and notebook-06 features joined on by shot ``id``.

    Raises:
        FileNotFoundError: If any of the tables has not been built yet.
    """
    if not paths.context_features_path.exists():
        raise FileNotFoundError(
            f"{paths.context_features_path} not found. "
            "Build it first: uv run python scripts/build_features.py"
        )
    context = pd.read_parquet(paths.context_features_path)
    return load_feature_table_with_extras(paths).merge(context, on="id", how="left", validate="1:1")


def location_xy(locations: pd.Series) -> pd.DataFrame:
    """Split a column of StatsBomb ``[x, y(, z)]`` locations into ``x`` and ``y`` columns.

    Any third value (height, present in ``shot_end_location``) is ignored. The index is
    kept, so the result aligns with the frame the locations came from.
    """
    return pd.DataFrame(
        [location[:2] for location in locations], index=locations.index, columns=["x", "y"]
    )


def describe_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise every column: dtype, share missing, distinct values and an example.

    Values such as lists and dicts cannot be counted directly, so distinct values are
    counted on their text representation.

    Returns:
        One row per column, indexed by column name, in the frame's column order.
    """
    rows = []
    for column in frame.columns:
        values = frame[column].dropna()
        rows.append(
            {
                "column": column,
                "dtype": str(frame[column].dtype),
                "missing_pct": round(100 * (1 - len(values) / len(frame)), 1),
                "n_unique": values.astype(str).nunique(),
                "example": str(values.iloc[0])[:60] if len(values) else None,
            }
        )
    return pd.DataFrame(rows).set_index("column")
