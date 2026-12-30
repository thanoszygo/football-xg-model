"""Tests for the project configuration in football_xg.config."""

from typing import Any

import pytest
from pydantic import ValidationError

from football_xg.config import PATHS, PITCH, PROJECT_ROOT, TOURNAMENT_PATHS, PitchConfig


def test_goal_is_centred_on_pitch_width() -> None:
    assert PITCH.goal_centre_y == PITCH.width / 2


def test_goal_is_eight_yards_wide() -> None:
    assert PITCH.goal_width == 8.0


def test_project_root_is_repository_root() -> None:
    # Guards the parents[2] assumption: fails if the package is moved or not editable-installed.
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_paths_live_under_project_root() -> None:
    for path in (PATHS.raw_dir, PATHS.processed_dir, PATHS.figures_dir):
        assert path.is_relative_to(PROJECT_ROOT)


def test_each_dataset_has_its_own_processed_folder_but_shares_raw() -> None:
    assert TOURNAMENT_PATHS.processed_dir == PATHS.processed_dir / "tournaments"
    assert TOURNAMENT_PATHS.raw_dir == PATHS.raw_dir


@pytest.mark.parametrize(
    "overrides",
    [
        {"goal_x": 110.0},  # goal not on the goal line
        {"goal_post_low_y": 44.0, "goal_post_high_y": 36.0},  # posts reversed
        {"goal_post_high_y": 81.0},  # post outside the pitch
    ],
)
def test_invalid_geometry_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PitchConfig(**overrides)


def test_config_is_immutable() -> None:
    with pytest.raises(ValidationError):
        PITCH.length = 105.0  # type: ignore[misc]


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PitchConfig(lenght=105.0)  # type: ignore[call-arg]
