"""Project-wide configuration: the single source of truth for constants and paths.

Every other module imports constants from here; none defines its own copy.
"""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator


class _FrozenModel(BaseModel):
    """Base for config objects: immutable and strict about unknown fields."""

    # frozen: assigning to a field raises, so constants cannot drift at runtime.
    # extra="forbid": a misspelled field name raises instead of being silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")


class PitchConfig(_FrozenModel):
    """StatsBomb pitch geometry, in StatsBomb units (yards).

    Origin (0, 0) is the top-left corner; x runs towards the goal being attacked,
    y runs downwards. StatsBomb orients every event so the acting team attacks
    towards x = length, so all shots target the goal at x = goal_x.
    """

    length: float = 120.0
    width: float = 80.0
    goal_x: float = 120.0
    # Posts are named by their y value, not left/right: "left" depends on viewpoint.
    goal_post_low_y: float = 36.0
    goal_post_high_y: float = 44.0
    # Box markings, measured from the goal line (depth) and centred on the goal (width).
    penalty_area_depth: float = 18.0
    penalty_area_width: float = 44.0
    six_yard_box_depth: float = 6.0
    six_yard_box_width: float = 20.0

    @property
    def goal_centre_y(self) -> float:
        """y-coordinate of the centre of the goal mouth."""
        return (self.goal_post_low_y + self.goal_post_high_y) / 2

    @property
    def goal_width(self) -> float:
        """Distance between the posts (8 yards = 7.32 m)."""
        return self.goal_post_high_y - self.goal_post_low_y

    @model_validator(mode="after")
    def _check_geometry(self) -> Self:
        """Reject geometry that would silently corrupt distance and angle features."""
        if self.goal_x != self.length:
            raise ValueError("goal_x must lie on the goal line (goal_x == length).")
        if not 0 <= self.goal_post_low_y < self.goal_post_high_y <= self.width:
            raise ValueError("Goal posts must be ordered and lie within the pitch width.")
        return self


class PathsConfig(_FrozenModel):
    """Filesystem layout, derived from the repository root.

    Directories are not created here: importing config must have no side effects.
    The code that writes to a directory creates it.
    """

    root: Path
    # None = the 2015/16 leagues the model learns from; a name gives another dataset its own
    # processed folder (data/processed/<name>), while the raw download cache stays shared.
    dataset: str | None = None

    @property
    def raw_dir(self) -> Path:
        """Cached raw StatsBomb downloads (parquet), exactly as received."""
        return self.root / "data" / "raw"

    @property
    def matches_dir(self) -> Path:
        """One parquet file of match metadata per competition-season."""
        return self.raw_dir / "matches"

    @property
    def events_dir(self) -> Path:
        """One parquet file of all events per match."""
        return self.raw_dir / "events"

    @property
    def processed_dir(self) -> Path:
        """Tables derived from the raw data, one folder per dataset."""
        base = self.root / "data" / "processed"
        return base if self.dataset is None else base / self.dataset

    @property
    def shots_path(self) -> Path:
        """All shots from all configured competitions, with match metadata."""
        return self.processed_dir / "shots.parquet"

    @property
    def key_passes_path(self) -> Path:
        """Every pass that set up a shot (a "key pass"), with its pass attributes."""
        return self.processed_dir / "key_passes.parquet"

    @property
    def features_path(self) -> Path:
        """The model table: one row per open-play shot, cleaned, with all features."""
        return self.processed_dir / "features.parquet"

    @property
    def extra_features_path(self) -> Path:
        """The notebook-05 features (shooter's view, key-pass detail), keyed by shot id."""
        return self.processed_dir / "extra_features.parquet"

    @property
    def context_features_path(self) -> Path:
        """The notebook-06 features (build-up, game state, weak foot, team form), by shot id."""
        return self.processed_dir / "context_features.parquet"

    @property
    def figures_dir(self) -> Path:
        """README figures, made by scripts/make_figures.py (committed, unlike data/)."""
        return self.root / "docs" / "figures"


class Competition(_FrozenModel):
    """One StatsBomb competition-season, identified by its IDs in competitions.json."""

    name: str
    competition_id: int
    season_id: int


# src/football_xg/config.py -> parents[2] is the repository root.
# Valid because the package is installed in editable mode (`uv sync`).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

PITCH = PitchConfig()
PATHS = PathsConfig(root=PROJECT_ROOT)

# Full men's 2015/16 seasons (all 20 teams, ~380 matches each). IDs verified against
# competitions.json and the match files. Excluded: PL 2003/04 and Bundesliga 2015/16,
# which contain only one team's matches (Arsenal / Leverkusen) and would bias the sample.
COMPETITIONS: tuple[Competition, ...] = (
    Competition(name="Premier League 2015/16", competition_id=2, season_id=27),
    Competition(name="La Liga 2015/16", competition_id=11, season_id=27),
    Competition(name="Serie A 2015/16", competition_id=12, season_id=27),
    Competition(name="Ligue 1 2015/16", competition_id=7, season_id=27),
)

# Men's international tournaments, used only as an outside test (notebook 06 §8): other
# players, other years (2018-2024) and a different competition. Full tournaments only.
TOURNAMENTS: tuple[Competition, ...] = (
    Competition(name="World Cup 2018", competition_id=43, season_id=3),
    Competition(name="Euro 2020", competition_id=55, season_id=43),
    Competition(name="World Cup 2022", competition_id=43, season_id=106),
    Competition(name="Euro 2024", competition_id=55, season_id=282),
)
TOURNAMENT_PATHS = PathsConfig(root=PROJECT_ROOT, dataset="tournaments")

# The datasets the build scripts can build, by the name given on the command line.
DATASETS: dict[str, tuple[tuple[Competition, ...], PathsConfig]] = {
    "leagues": (COMPETITIONS, PATHS),
    "tournaments": (TOURNAMENTS, TOURNAMENT_PATHS),
}

# In some Ligue 1 matches the events use a club's short name while the match list uses the
# full one, so one club looked like two teams. Events are renamed to the match-list name.
TEAM_NAME_FIXES: dict[str, str] = {
    "Caen": "Stade Malherbe Caen",
    "Marseille": "Olympique de Marseille",
}

# StatsBomb's 23 line-up positions grouped into roles. Wide midfielders (Left/Right
# Midfield, typical of a 4-4-2) play the same wide attacking role as wingers.
POSITION_GROUPS: dict[str, str] = {
    "Goalkeeper": "Goalkeeper",
    "Center Back": "Centre back",
    "Left Center Back": "Centre back",
    "Right Center Back": "Centre back",
    "Left Back": "Full back",
    "Right Back": "Full back",
    "Left Wing Back": "Full back",
    "Right Wing Back": "Full back",
    "Center Defensive Midfield": "Defensive midfielder",
    "Left Defensive Midfield": "Defensive midfielder",
    "Right Defensive Midfield": "Defensive midfielder",
    "Left Center Midfield": "Central midfielder",
    "Right Center Midfield": "Central midfielder",
    "Center Attacking Midfield": "Attacking midfielder",
    "Left Attacking Midfield": "Attacking midfielder",
    "Right Attacking Midfield": "Attacking midfielder",
    "Left Midfield": "Winger",
    "Right Midfield": "Winger",
    "Left Wing": "Winger",
    "Right Wing": "Winger",
    "Center Forward": "Striker",
    "Left Center Forward": "Striker",
    "Right Center Forward": "Striker",
}

# A shot within this many seconds of the same team's previous shot counts as a rebound
# (notebook 03 §4: the goal rate stays far above average up to about 3 seconds).
REBOUND_WINDOW_SECONDS: float = 3.0

# How much of the goal mouth a player hides from the shooter (notebook 05): a body seen as
# a disk of this radius, in yards. Assumptions, not measured: about half a shoulder width
# for an outfield player, about an arm's reach for the goalkeeper (a goalkeeper can dive
# and use the hands, so covers more).
PLAYER_RADIUS_YARDS: float = 0.5
GOALKEEPER_REACH_YARDS: float = 1.0
# Points sampled along the goal mouth to measure how much of it the shooter can see.
GOAL_SAMPLE_POINTS: int = 81
# Opponents closer than this to the shooter count as "close pressure" (notebook 05).
CLOSE_PRESSURE_YARDS: float = 2.0

# Build-up and match-context features (notebook 06).
# A completed dribble by the shooter at most this many seconds before the shot counts as
# "beat a defender just before shooting".
DRIBBLE_WINDOW_SECONDS: float = 5.0
# A player's stronger foot is the one used for most of their passes; with fewer passes
# than this in the season, it is left unknown (assumption: 30 passes is enough to tell).
MIN_PASSES_FOR_FOOT: int = 30
# Team form = average points over this many previous league matches.
FORM_MATCHES: int = 5

# One seed for every source of randomness (CV splits, bootstrap, models).
RANDOM_SEED: int = 42

# Share of matches held out as the final test set (all shots of a match on the same side),
# and the number of cross-validation folds used for every modelling choice on the rest.
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
