"""Smoke tests for football_xg.plots: each figure is drawn with the expected content."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from football_xg.eda import goal_rate_table, goals_vs_expected
from football_xg.plots import (
    plot_bootstrap_differences,
    plot_dumbbell,
    plot_form_comparison,
    plot_freeze_frame,
    plot_goal_rate,
    plot_goal_rate_dots,
    plot_goal_rate_lines,
    plot_goals_minus_xg,
    plot_goals_vs_expected,
    plot_interaction_curves,
    plot_player_finishing,
    plot_rate_grid,
    plot_rate_matrix,
    plot_rate_vs_distance,
    plot_shares,
    plot_shooter_view,
    plot_shot_density,
    plot_shots,
    plot_slope,
    plot_split_half,
    plot_volume_and_rate,
    plot_zone_heatmap,
    zone_edges,
)


@pytest.fixture
def rate_table() -> pd.DataFrame:
    """Goal-rate table for two groups: A (1 goal in 2 shots) and B (0 in 1)."""
    shots = pd.DataFrame({"group": ["A", "A", "B"], "shot_outcome": ["Goal", "Saved", "Off T"]})
    return goal_rate_table(shots, "group")


def test_plot_shots_draws_goals_and_misses_with_counts() -> None:
    shots = pd.DataFrame(
        {
            "location": [[108.0, 40.0], [95.0, 30.0], [100.0, 50.0]],
            "shot_outcome": ["Goal", "Saved", "Off T"],
        }
    )

    ax = plot_shots(shots, title="Test")

    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["No goal (n=2)", "Goal (n=1)"]
    assert ax.get_title() == "Test"
    plt.close(ax.figure)


def test_plot_shot_density_adds_labelled_colour_bar() -> None:
    shots = pd.DataFrame({"location": [[108.0, 40.0], [108.5, 40.5], [95.0, 30.0]]})

    ax = plot_shot_density(shots, label="Goals")

    colour_bar_axes = ax.figure.axes[-1]
    assert colour_bar_axes is not ax
    assert colour_bar_axes.get_ylabel() == "Goals"
    assert [tick.get_text() for tick in colour_bar_axes.get_yticklabels()] == ["fewer", "more"]
    plt.close(ax.figure)


def test_zone_edges_follow_the_pitch_markings() -> None:
    x_edges, y_edges = zone_edges()

    assert x_edges == [84.0, 96.0, 102.0, 108.0, 114.0, 120.0]  # 36, 24, 18, 12, 6, 0 yards out
    assert y_edges == [0.0, 18.0, 30.0, 36.0, 44.0, 50.0, 62.0, 80.0]


def test_plot_zone_heatmap_writes_goal_rate_in_zone() -> None:
    # 40 shots between the posts, 6-12 yards out: 10 goals = 25%.
    shots = pd.DataFrame(
        {"location": [[110.0, 40.0]] * 40, "shot_outcome": ["Goal"] * 10 + ["Saved"] * 30}
    )

    ax = plot_zone_heatmap(shots, statistic="goal_rate", min_shots=30)

    assert [text.get_text() for text in ax.texts] == ["25%"]
    plt.close(ax.figure)


def test_plot_zone_heatmap_hides_zones_with_too_few_shots() -> None:
    shots = pd.DataFrame({"location": [[110.0, 40.0]] * 5, "shot_outcome": ["Goal"] * 5})

    ax = plot_zone_heatmap(shots, statistic="goal_rate", min_shots=30)

    assert len(ax.texts) == 0
    plt.close(ax.figure)


def test_plot_zone_heatmap_rejects_unknown_statistic() -> None:
    shots = pd.DataFrame({"location": [[110.0, 40.0]], "shot_outcome": ["Goal"]})

    with pytest.raises(ValueError, match="statistic"):
        plot_zone_heatmap(shots, statistic="median")
    plt.close("all")


def test_plot_goal_rate_labels_groups_values_and_average(rate_table: pd.DataFrame) -> None:
    ax = plot_goal_rate(rate_table, title="Rates", reference=0.25)

    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["A  (n=2)", "B  (n=1)"]
    assert ax.get_yticks()[0] > ax.get_yticks()[1]  # first group drawn at the top
    texts = [text.get_text() for text in ax.texts]
    assert "50.0%" in texts and "0.0%" in texts  # value labels
    assert "average 25.0%" in texts
    plt.close(ax.figure)


def test_plot_goal_rate_sorts_highest_first(rate_table: pd.DataFrame) -> None:
    ax = plot_goal_rate(rate_table.iloc[::-1], sort=True)

    assert ax.get_yticklabels()[0].get_text() == "A  (n=2)"
    plt.close(ax.figure)


def test_plot_volume_and_rate_has_counts_and_rates() -> None:
    bands = pd.cut(pd.Series([3.0, 4.0, 7.0]), bins=[0, 6, 9], right=False)
    shots = pd.DataFrame({"band": bands, "shot_outcome": ["Goal", "Off T", "Saved"]})

    fig = plot_volume_and_rate(goal_rate_table(shots, "band"), xlabel="Distance", title="T")

    top, bottom = fig.axes
    assert [text.get_text() for text in top.texts] == ["2", "1"]  # shots per band
    assert [tick.get_text() for tick in bottom.get_xticklabels()] == ["0-6", "6-9"]
    plt.close(fig)


def test_plot_goal_rate_lines_one_line_per_group(rate_table: pd.DataFrame) -> None:
    ax = plot_goal_rate_lines({"League A": rate_table, "League B": rate_table}, xlabel="Group")

    assert [line.get_label() for line in ax.get_lines()] == ["League A", "League B"]
    assert len(ax.collections) == 2  # one shaded interval per line
    plt.close(ax.figure)


def test_plot_shares_largest_first_with_labels() -> None:
    shares = pd.Series({"Corner": 0.15, "Regular Play": 0.36, "Counter": 0.08})

    ax = plot_shares(shares)

    assert ax.get_yticklabels()[0].get_text() == "Regular Play"
    assert [text.get_text() for text in ax.texts] == ["36.0%", "15.0%", "8.0%"]
    assert np.isclose(ax.get_xlim()[1], 0.36 * 1.15)
    plt.close(ax.figure)


def test_plot_zone_heatmap_uses_white_text_on_dark_zones() -> None:
    # 100 shots in one zone, 60 goals: above the darkest-colour cap of 40%.
    shots = pd.DataFrame(
        {"location": [[117.0, 40.0]] * 100, "shot_outcome": ["Goal"] * 60 + ["Saved"] * 40}
    )

    ax = plot_zone_heatmap(shots)

    (label,) = ax.texts
    assert label.get_text() == "60%"
    assert label.get_color() == "white"
    plt.close(ax.figure)


def test_plot_goals_vs_expected_sorts_labels_and_marks_100_percent() -> None:
    shots = pd.DataFrame(
        {
            "league": ["A"] * 4 + ["B"] * 4,
            "shot_outcome": ["Goal", "Goal", "Goal", "Saved"] + ["Goal", "Saved", "Saved", "Saved"],
        }
    )

    ax = plot_goals_vs_expected(goals_vs_expected(shots, "league", pd.Series(["same"] * 8)))

    ticks = [tick.get_text() for tick in ax.get_yticklabels()]
    assert ticks == ["A  (3 goals vs 2 expected)", "B  (1 goals vs 2 expected)"]
    texts = [text.get_text() for text in ax.texts]
    assert "150%" in texts and "50%" in texts and "as expected (100%)" in texts
    plt.close(ax.figure)


def test_plot_freeze_frame_draws_every_group_and_the_shooter() -> None:
    frame = [
        {"location": [118.0, 40.0], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [112.0, 40.0], "teammate": False, "position": {"name": "Center Back"}},
        {"location": [110.0, 30.0], "teammate": True, "position": {"name": "Left Wing"}},
    ]
    shot = pd.Series({"location": [108.0, 40.0], "shot_freeze_frame": frame})

    ax = plot_freeze_frame(shot)

    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == [
        "Teammate",
        "Defender",
        "Goalkeeper",
        "Shooter",
        "Shooting cone (ball to posts)",
    ]
    plt.close(ax.figure)


def test_plot_rate_vs_distance_labels_each_bubble() -> None:
    table = pd.DataFrame(
        {"shots": [100, 50], "goal_rate": [0.3, 0.1], "median_distance": [15.0, 25.0]},
        index=["Through ball", "Ground pass"],
    )

    ax = plot_rate_vs_distance(table, reference=0.1, label_positions={"Ground pass": "left"})

    texts = [text.get_text() for text in ax.texts]
    assert "Through ball\n30.0% (n=100)" in texts and "Ground pass\n10.0% (n=50)" in texts
    plt.close(ax.figure)


def test_plot_rate_grid_adds_overall_column_and_hides_small_cells() -> None:
    # Group "a": 40 close shots (20 goals) and 5 far shots (0 goals, too few to show).
    shots = pd.DataFrame(
        {
            "group": ["a"] * 45,
            "band": ["close"] * 40 + ["far"] * 5,
            "is_goal": [True] * 20 + [False] * 25,
        }
    )

    ax = plot_rate_grid(shots, shots["group"], shots["band"], min_shots=30)

    texts = [text.get_text() for text in ax.texts]
    assert texts == ["50.0%\n(n=40)", "44.4%\n(n=45)"]  # close cell + overall; far hidden
    assert ax.get_xticklabels()[-1].get_text() == "All\ndistances"
    plt.close(ax.figure)


def test_plot_dumbbell_needs_two_groups_and_labels_both(rate_table: pd.DataFrame) -> None:
    ax = plot_dumbbell({"rebound": rate_table, "not a rebound": rate_table})

    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["rebound", "not a rebound"]
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="two groups"):
        plot_dumbbell({"only one": rate_table})


def test_plot_goal_rate_dots_labels_groups_with_counts(rate_table: pd.DataFrame) -> None:
    ax = plot_goal_rate_dots(rate_table, reference=0.25)

    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["A\n(n=2)", "B\n(n=1)"]
    assert "50.0%" in [text.get_text() for text in ax.texts]
    plt.close(ax.figure)


def test_plot_rate_grid_accepts_distance_bands_from_pd_cut() -> None:
    shots = pd.DataFrame({"distance": [3.0, 8.0] * 20, "is_goal": [True, False] * 20})
    bands = pd.cut(shots["distance"], bins=[0, 6, 12], right=False)

    ax = plot_rate_grid(shots, pd.Series(["all"] * 40), bands, min_shots=10)

    assert [t.get_text() for t in ax.get_xticklabels()] == ["0-6", "6-12", "All\ndistances"]
    plt.close(ax.figure)


def test_model_charts_draw_without_overlapping_series() -> None:
    from football_xg.plots import (
        plot_calibration,
        plot_empirical_logit,
        plot_odds_ratios,
    )

    logit = pd.DataFrame(
        {"value": [5.0, 10, 20], "shots": [100, 100, 100], "logit": [-1, -2, -3.5]}
    )
    assert len(plot_empirical_logit(logit).collections) == 1

    table = pd.DataFrame(
        {
            "mean_xg": [0.05, 0.2],
            "goal_rate": [0.06, 0.18],
            "ci_low": [0.04, 0.15],
            "ci_high": [0.08, 0.22],
        }
    )
    ax = plot_calibration({"m1": table, "m2": table * 1.1}, highlight="m1")
    assert [t.get_text() for t in ax.get_legend().get_texts()][0] == "this model"

    odds = pd.DataFrame(
        {"odds_ratio": [2.0, 0.5, 1.1], "ci_low": [1.5, 0.4, 0.8], "ci_high": [2.6, 0.6, 1.5]},
        index=["up", "down", "unclear"],
    )
    ax = plot_odds_ratios(odds)
    # The first row is drawn at the top.
    labels = {t.get_text(): t.get_position()[1] for t in ax.get_yticklabels()}
    assert labels["up"] > labels["down"] > labels["unclear"]

    plt.close("all")


def test_penalty_and_importance_charts() -> None:
    from football_xg.plots import plot_log_loss_penalty, plot_variable_importance

    assert len(plot_log_loss_penalty().lines) == 2  # goal and miss
    table = pd.DataFrame(
        {"log_loss_increase": [0.002, -0.0001], "robust_p_value": [0.0001, 0.6]},
        index=["angle", "noise"],
    )
    ax = plot_variable_importance(table)
    labels = [t.get_text() for t in ax.texts]
    assert labels == ["p = 0.600", "p < 0.001"]  # sorted: smallest bar first (bottom)
    plt.close("all")


def test_plot_shooter_view_reports_the_open_share() -> None:
    frame = [{"location": [120.0, 40.0], "teammate": False, "position": {"name": "Goalkeeper"}}]
    shot = pd.Series({"location": [108.0, 40.0], "shot_freeze_frame": frame})

    ax = plot_shooter_view(shot, title="Penalty spot")

    assert ax.get_title().startswith("Penalty spot · ")
    assert ax.get_title().endswith("of the goal open")
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels[-2:] == ["Open path", "Blocked path"]
    plt.close(ax.figure)


def test_plot_rate_matrix_blanks_small_cells() -> None:
    shots = pd.DataFrame(
        {
            "row": ["a"] * 40 + ["b"] * 40 + ["b"] * 5,
            "col": ["x"] * 40 + ["x"] * 40 + ["y"] * 5,
            "is_goal": [True] * 10 + [False] * 75,
        }
    )
    table = goal_rate_table(shots, ["row", "col"])

    ax = plot_rate_matrix(table, min_shots=30)

    texts = [text.get_text() for text in ax.texts]
    assert "25%" in texts and "0%" in texts
    assert "n=5" not in texts  # the 5-shot cell is too small to show
    plt.close(ax.figure)


def test_plot_bootstrap_differences_one_row_per_comparison() -> None:
    table = pd.DataFrame(
        {"difference": [-0.002, 0.0], "ci_low": [-0.003, -0.001], "ci_high": [-0.001, 0.001]},
        index=["A vs B", "A vs C"],
    )

    ax = plot_bootstrap_differences(table.assign(holm_p=[0.01, 1.0]), reference="A")

    # The first row is drawn at the top, and its label shows the difference and Holm p.
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A vs C", "A vs B"]
    assert ax.texts[-1].get_text().startswith("-2.00")
    assert ax.texts[-1].get_text().endswith("Holm p = 0.01")
    assert ax.get_legend() is not None
    plt.close(ax.figure)


def test_plot_interaction_curves_one_panel_per_model() -> None:
    table = pd.DataFrame({6.0: [0.2, 0.5], 20.0: [0.05, 0.08]}, index=[0.0, 1.0])

    fig = plot_interaction_curves({"A": table, "B": table / 2})

    assert [ax.get_title(loc="left") for ax in fig.axes] == ["A", "B"]
    assert "6 yd" in [t.get_text() for t in fig.axes[0].texts]
    plt.close(fig)


def test_plot_form_comparison_names_the_best_form() -> None:
    table = pd.DataFrame(
        {"straight": [0.250, 0.248], "log": [0.247, 0.249], "spline": [0.2475, 0.2481]},
        index=["distance", "angle"],
    )

    ax = plot_form_comparison(table)

    texts = [t.get_text() for t in ax.texts]
    assert "best: log" in texts and "best: straight" in texts
    plt.close(ax.figure)


def test_plot_goals_minus_xg_highlights_a_mis_rated_group() -> None:
    groups = pd.Series(["a"] * 400 + ["b"] * 400)
    y = pd.Series([1] * 200 + [0] * 200 + [1] * 40 + [0] * 360)
    p = np.full(800, 0.1)

    ax = plot_goals_minus_xg(groups, y, p)

    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["a  (n=400)", "b  (n=400)"]
    # Group a (50% scored, xG 10%) is clearly mis-rated: blue; group b (10%) is not: grey.
    dots = [c for c in ax.collections if len(c.get_facecolor())]
    blue = [tuple(d.get_offsets()[0]) for d in dots if d.get_facecolor()[0][2] > 0.8]
    assert blue == [(pytest.approx(40.0), 1.0)]
    plt.close(ax.figure)


def test_plot_slope_labels_every_model() -> None:
    before = pd.Series({"A": 0.25, "B": 0.26})
    after = pd.Series({"A": 0.24, "B": 0.27})

    ax = plot_slope(before, after, highlight="A")

    assert "0.2400  A" in [t.get_text() for t in ax.texts]
    plt.close(ax.figure)


def test_plot_player_finishing_names_extremes() -> None:
    table = pd.DataFrame(
        {
            "goals": [20, 5, 10],
            "xg": [10.0, 10.0, 10.0],
            "goals_minus_xg": [10.0, -5.0, 0.0],
            "luck_band": [5.0, 5.0, 5.0],
            "xg_per_shot": [0.2, 0.2, 0.2],
        },
        index=["A", "B", "C"],
    )

    ax = plot_player_finishing(table, label=1)

    assert {t.get_text() for t in ax.texts} == {"A (20 vs 10.0)", "B (5 vs 10.0)"}
    plt.close(ax.figure)


def test_plot_split_half_prints_correlations() -> None:
    rng = np.random.default_rng(0)
    halves = pd.DataFrame(
        rng.normal(size=(30, 4)),
        columns=["finishing_a", "finishing_b", "xg_per_shot_a", "xg_per_shot_b"],
    )

    fig = plot_split_half(halves)

    assert all("30 players" in ax.texts[0].get_text() for ax in fig.axes)
    plt.close(fig)
