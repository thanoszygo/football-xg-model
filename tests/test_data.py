"""Tests for football_xg.data. No network: statsbombpy calls are replaced by fakes."""

from pathlib import Path

import pandas as pd
import pytest
import requests
from statsbombpy import public as statsbomb_public

from football_xg import data
from football_xg.config import Competition, PathsConfig

COMPETITION = Competition(name="Test League", competition_id=1, season_id=1)


def _fake_matches(**_: object) -> pd.DataFrame:
    """Two matches with the metadata columns build_shot_table attaches to shots."""
    return pd.DataFrame(
        {
            "match_id": [101, 102],
            "match_date": ["2015-08-08", "2015-08-09"],
            "home_team": ["A", "C"],
            "away_team": ["B", "D"],
            "home_score": [1, 0],
            "away_score": [0, 0],
        }
    )


def _fake_events(match_id: int, **_: object) -> pd.DataFrame:
    """One shot and one pass, with every required column present and filled."""
    events = pd.DataFrame({"type": ["Shot", "Pass"], "match_id": [match_id, match_id]})
    for column in data.REQUIRED_SHOT_COLUMNS - set(events.columns):
        events[column] = "value"
    events["pass_length"] = [None, 12.5]  # a column only passes use
    events["id"] = [f"{match_id}-shot", f"{match_id}-pass"]
    return events


@pytest.fixture
def paths(tmp_path: Path) -> PathsConfig:
    """A filesystem layout inside pytest's temporary folder, never the real data/."""
    return PathsConfig(root=tmp_path)


@pytest.fixture
def fake_statsbomb(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Replace statsbombpy downloads with fakes and count how often each is called."""
    calls = {"matches": 0, "events": 0}

    def matches(**kwargs: object) -> pd.DataFrame:
        calls["matches"] += 1
        return _fake_matches(**kwargs)

    def events(match_id: int, **kwargs: object) -> pd.DataFrame:
        calls["events"] += 1
        return _fake_events(match_id, **kwargs)

    monkeypatch.setattr(data.sb, "matches", matches)
    monkeypatch.setattr(data.sb, "events", events)
    return calls


class _FakeResponse:
    """Minimal stand-in for requests.Response."""

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, str]:
        return {"ok": "yes"}


def test_get_json_retries_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[float] = []

    def flaky_get(url: str, timeout: float) -> _FakeResponse:
        attempts.append(timeout)
        if len(attempts) == 1:
            raise requests.Timeout("stalled")
        return _FakeResponse()

    monkeypatch.setattr(data.requests, "get", flaky_get)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)  # don't actually wait

    assert data._get_json("https://example.com/x.json") == {"ok": "yes"}
    assert len(attempts) == 2  # failed once, succeeded on retry
    assert all(t is not None for t in attempts)  # a timeout was always set


def test_statsbombpy_downloads_go_through_get_json() -> None:
    assert statsbomb_public.get_response is data._get_json


def test_events_are_downloaded_once_then_cached(
    paths: PathsConfig, fake_statsbomb: dict[str, int]
) -> None:
    first = data.load_events(101, paths)
    second = data.load_events(101, paths)

    assert fake_statsbomb["events"] == 1  # second call came from the parquet cache
    pd.testing.assert_frame_equal(first, second)  # and returned an identical frame


def test_no_temporary_files_left_after_caching(
    paths: PathsConfig, fake_statsbomb: dict[str, int]
) -> None:
    data.load_events(101, paths)

    assert [p.name for p in paths.events_dir.iterdir()] == ["101.parquet"]


def test_mixed_type_column_is_cached_as_text(
    paths: PathsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real case: a match with two managers has manager_id "4711, 3626"; others have an int.
    raw = pd.DataFrame({"match_id": [1, 2, 3], "home_manager_id": [4711, "4711, 3626", None]})
    monkeypatch.setattr(data.sb, "matches", lambda **kw: raw)

    cached = data.load_matches(COMPETITION, paths)

    assert cached["home_manager_id"].iloc[:2].tolist() == ["4711", "4711, 3626"]
    assert pd.isna(cached["home_manager_id"].iloc[2])  # missing stays missing


def test_shot_table_keeps_only_shots_with_match_info(
    paths: PathsConfig, fake_statsbomb: dict[str, int]
) -> None:
    shots = data.build_shot_table([COMPETITION], paths)

    assert len(shots) == 2  # one shot per fake match; passes dropped
    assert set(shots["type"]) == {"Shot"}
    assert set(shots["competition"]) == {"Test League"}
    assert shots.set_index("match_id")["home_team"].to_dict() == {101: "A", 102: "C"}
    assert "pass_length" not in shots  # empty for every shot, so dropped
    pd.testing.assert_frame_equal(shots, data.load_shot_table(paths))


def test_load_shot_table_explains_how_to_build_it(paths: PathsConfig) -> None:
    with pytest.raises(FileNotFoundError, match="build_dataset.py"):
        data.load_shot_table(paths)


def test_location_xy_splits_coordinates_and_keeps_index() -> None:
    locations = pd.Series([[108.0, 40.0], [100.5, 30.2, 1.8]], index=[7, 9])

    xy = data.location_xy(locations)

    assert xy.to_dict("index") == {7: {"x": 108.0, "y": 40.0}, 9: {"x": 100.5, "y": 30.2}}


def test_describe_columns_handles_lists_and_missing_values() -> None:
    frame = pd.DataFrame({"location": [[1, 2], [1, 2], None], "minute": [1, 5, 9]})

    summary = data.describe_columns(frame)

    assert summary.loc["location", "missing_pct"] == 33.3
    assert summary.loc["location", "n_unique"] == 1  # two equal lists
    assert summary.loc["minute", "n_unique"] == 3


def test_rebuilding_shot_table_uses_cache(
    paths: PathsConfig, fake_statsbomb: dict[str, int]
) -> None:
    data.build_shot_table([COMPETITION], paths)
    data.build_shot_table([COMPETITION], paths)

    assert fake_statsbomb == {"matches": 1, "events": 2}  # 2 matches, each fetched once


def test_missing_required_column_raises(
    paths: PathsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data.sb, "matches", _fake_matches)
    monkeypatch.setattr(
        data.sb,
        "events",
        lambda match_id, **kw: _fake_events(match_id).drop(columns="shot_statsbomb_xg"),
    )

    with pytest.raises(ValueError, match="shot_statsbomb_xg"):
        data.build_shot_table([COMPETITION], paths)


def test_key_pass_table_keeps_only_passes_that_set_up_a_shot(
    paths: PathsConfig, fake_statsbomb: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    def events(match_id: int, **_: object) -> pd.DataFrame:
        frame = _fake_events(match_id)
        # The fake pass assisted a shot; a second, ordinary pass did not.
        ordinary = frame.iloc[[1]].assign(id=f"{match_id}-ordinary")
        frame = pd.concat([frame, ordinary], ignore_index=True)
        frame["pass_shot_assist"] = [None, True, None]
        return frame

    monkeypatch.setattr(data.sb, "events", events)

    key_passes = data.build_key_pass_table([COMPETITION], paths)

    assert key_passes["id"].tolist() == ["101-pass", "102-pass"]
    assert list(key_passes.columns) == list(data.KEY_PASS_COLUMNS)  # absent columns added
    assert key_passes["pass_cross"].isna().all()


def test_load_key_pass_table_explains_how_to_build_it(paths: PathsConfig) -> None:
    with pytest.raises(FileNotFoundError, match="build_features.py"):
        data.load_key_pass_table(paths)


def test_feature_table_round_trip(paths: PathsConfig) -> None:
    table = pd.DataFrame({"id": ["a", "b"], "distance": [10.0, 20.0], "is_goal": [True, False]})

    data.save_feature_table(table, paths)

    pd.testing.assert_frame_equal(data.load_feature_table(paths), table)


def test_load_feature_table_explains_how_to_build_it(paths: PathsConfig) -> None:
    with pytest.raises(FileNotFoundError, match="build_features.py"):
        data.load_feature_table(paths)


def test_extra_features_join_onto_the_model_table(paths: PathsConfig) -> None:
    data.save_feature_table(pd.DataFrame({"id": ["a", "b"], "is_goal": [True, False]}), paths)
    data.save_extra_features(pd.DataFrame({"id": ["b", "a"], "goal_visible": [0.2, 0.9]}), paths)

    table = data.load_feature_table_with_extras(paths)

    assert table["id"].tolist() == ["a", "b"]
    assert table["goal_visible"].tolist() == [0.9, 0.2]


def test_load_feature_table_with_extras_explains_how_to_build_it(paths: PathsConfig) -> None:
    with pytest.raises(FileNotFoundError, match="build_features.py"):
        data.load_feature_table_with_extras(paths)


def test_load_model_table_explains_how_to_build_it(paths: PathsConfig) -> None:
    with pytest.raises(FileNotFoundError, match="build_features.py"):
        data.load_model_table(paths)


def test_standardise_team_names_uses_the_match_list_name() -> None:
    events = pd.DataFrame(
        {"team": ["Caen", "Nantes"], "possession_team": ["Nantes", "Marseille"], "x": [1, 2]}
    )

    fixed = data.standardise_team_names(events)

    assert fixed["team"].tolist() == ["Stade Malherbe Caen", "Nantes"]
    assert fixed["possession_team"].tolist() == ["Nantes", "Olympique de Marseille"]
    assert data.standardise_team_names(events[["x"]]).equals(events[["x"]])  # no team column
