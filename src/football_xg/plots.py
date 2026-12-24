"""Plotting functions shared by notebooks and scripts.

Conventions used by every chart, so a reader learns them once:
- goal rates are blue; a black whisker is the 95% interval;
- a dashed grey line is the average goal rate, so above/below average is visible at a glance;
- every group label shows its number of shots (n), because the interval width depends on it.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter, PercentFormatter
from mplsoccer import VerticalPitch
from scipy.ndimage import gaussian_filter

from football_xg.config import PITCH, PitchConfig
from football_xg.data import location_xy
from football_xg.eda import goal_rate_table
from football_xg.features import goal_mouth_targets, goal_mouth_visibility, is_goal

# Goals are the focus (blue); other shots are context (neutral grey, hollow).
# Marker fill differs too, so the two are distinguishable without colour.
GOAL_COLOUR = "#257de0"
MISS_COLOUR = "#9c9c9c"
PITCH_LINE_COLOUR = "#c7c7c7"
INK = "#3d3d3d"  # text and whiskers
GRASS_COLOUR = "#7fa05e"  # the pitch under the smooth shot heatmaps
GRASS_STRIPE_COLOUR = "#8aab68"

# Magnitude (counts, rates): one hue from light (few) to dark (many), never a rainbow.
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)

# Pitch heatmaps: one green hue (the colour of the field), light = low, dark = high.
# Not red-to-green: about 1 in 12 men cannot tell red from green.
ZONE_CMAP = LinearSegmentedColormap.from_list(
    "greens", ["#eaf5e4", "#b5dca0", "#6fbf63", "#2f9447", "#146b33", "#0b4a22"]
)

# Smooth shot heatmaps on a grass pitch: transparent (grass shows) -> yellow -> red -> dark red.
# Lightness falls steadily, so "more" reads correctly in grey scale too; a rainbow would not.
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "heat",
    [
        (1.0, 1.0, 0.6, 0.0),
        (1.0, 0.93, 0.3, 0.75),
        (1.0, 0.6, 0.1, 0.9),
        (0.9, 0.15, 0.05, 0.95),
        (0.5, 0.0, 0.0, 1.0),
    ],
)

# Value labels next to bars: a white box lets the dashed average line pass *behind* the text.
_VALUE_LABEL = {
    "fontsize": 9,
    "color": INK,
    "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 1.0},
    "zorder": 3,
}

# Identity (e.g. one line per league): fixed order, validated for colour-blind readers.
CATEGORICAL_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")


def _draw_half_pitch(ax: Axes | None) -> tuple[VerticalPitch, Axes]:
    """Draw the attacking half of a StatsBomb pitch, vertically, goal at the top.

    ``pitch_type="statsbomb"`` uses the same 120 x 80 coordinates as ``config.PITCH``.
    """
    pitch = VerticalPitch(
        pitch_type="statsbomb", half=True, line_color=PITCH_LINE_COLOUR, line_zorder=2
    )
    if ax is None:
        _, ax = pitch.draw(figsize=(6, 5))
    else:
        pitch.draw(ax=ax)
    return pitch, ax


def _band_label(group: object) -> str:
    """Readable label for a group: an interval [6, 9) becomes "6-9"."""
    if isinstance(group, pd.Interval):
        return f"{group.left:g}-{group.right:g}"
    return str(group)


def _rate_label(rate: float) -> str:
    """Percentage with one decimal, so chart labels match the numbers quoted in the text."""
    return f"{rate:.1%}"


def _draw_reference(ax: Axes, reference: float, vertical: bool, label: str | None = None) -> None:
    """Dashed line at the average goal rate (or another reference), labelled at its end."""
    label = label or f"average {reference:.1%}"
    style = {"color": MISS_COLOUR, "linestyle": "--", "linewidth": 1.2, "zorder": 1}
    if vertical:
        ax.axvline(reference, **style)
        ax.text(
            reference,
            1.0,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=MISS_COLOUR,
        )
    else:
        ax.axhline(reference, **style)
        # Just outside the right edge, so it never covers a data label.
        ax.text(
            1.005,
            reference,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8,
            color=MISS_COLOUR,
        )


def _tidy(ax: Axes, grid_axis: str) -> None:
    """Light grid behind the data, no top/right frame."""
    ax.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_shots(
    shots: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    miss_alpha: float = 0.6,
) -> Axes:
    """Draw shots on the attacking half of a StatsBomb pitch, goals highlighted.

    StatsBomb orients every event so the shooting team attacks the same goal, so all
    shots share one end. Shots from the defending half (x < 60) fall outside the drawn area.

    Args:
        shots: Rows of the shot table; needs ``location`` and ``shot_outcome``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        miss_alpha: Opacity of non-goal markers; lower it when plotting many shots.

    Returns:
        The axes the shots were drawn on.
    """
    pitch, ax = _draw_half_pitch(ax)
    xy = location_xy(shots["location"])
    goal = is_goal(shots)
    pitch.scatter(
        xy.loc[~goal, "x"],
        xy.loc[~goal, "y"],
        ax=ax,
        s=30,
        facecolors="none",
        edgecolors=MISS_COLOUR,
        linewidths=1,
        alpha=miss_alpha,
        label=f"No goal (n={(~goal).sum():,})",
    )
    pitch.scatter(
        xy.loc[goal, "x"],
        xy.loc[goal, "y"],
        ax=ax,
        s=45,
        color=GOAL_COLOUR,
        edgecolors="white",
        linewidths=1,
        label=f"Goal (n={goal.sum():,})",
    )
    # Below the pitch, so the legend never covers pitch markings or shots.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    if title:
        ax.set_title(title)
    return ax


def plot_shot_density(
    shots: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    label: str = "Shots",
    smoothing: float = 4.0,
) -> Axes:
    """Smooth heatmap of where shots are taken, on a grass pitch (the "TV" heatmap).

    The pitch is cut into half-yard squares, shots are counted per square, and the counts
    are blurred (each shot spread over its neighbourhood), so the map shows *areas* rather
    than single dots. Grass = no shots, yellow = some, red = many. Only the last 48 yards
    are drawn, where nearly all shots are.

    Args:
        shots: Rows of the shot table; needs ``location``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        label: Colour-bar label, e.g. "Goals" when passing only goals.
        smoothing: Width of the blur in half-yard squares (4 = about 2 yards).

    Returns:
        The axes the heatmap was drawn on.
    """
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pad_bottom=-12,  # cut the half pitch (x 60-120) down to x 72-120
        # Flat stripes, not mplsoccer's "grass" texture: the texture is random noise, which
        # PNG cannot compress (a 4-panel figure weighed 3 MB).
        pitch_color=GRASS_COLOUR,
        stripe=True,
        stripe_color=GRASS_STRIPE_COLOUR,
        line_color="white",
        line_zorder=2,
        linewidth=2,
    )
    if ax is None:
        _, ax = pitch.draw(figsize=(9, 7))
    else:
        pitch.draw(ax=ax)
    xy = location_xy(shots["location"])
    # 240 x 160 squares over the 120 x 80 pitch = half a yard each.
    stats = pitch.bin_statistic(xy["x"], xy["y"], statistic="count", bins=(240, 160))
    stats["statistic"] = gaussian_filter(stats["statistic"], smoothing)
    top = float(stats["statistic"].max()) or 1.0  # avoid a zero range with no shots
    mesh = pitch.heatmap(stats, ax=ax, cmap=HEAT_CMAP, vmin=0, vmax=top)
    colour_bar = ax.figure.colorbar(mesh, ax=ax, label=label, shrink=0.6, ticks=[0, top])
    colour_bar.ax.set_yticklabels(["fewer", "more"])
    if title:
        ax.set_title(title, fontsize=14)
    return ax


def zone_edges(pitch: PitchConfig = PITCH) -> tuple[list[float], list[float]]:
    """Edges of football zones in front of goal, following the pitch markings.

    Depth (x): 0-6 yards (six-yard box), 6-12 (up to the penalty spot), 12-18 (up to the
    edge of the box), 18-24 and 24-36 yards from the goal line.
    Width (y): wide of the box | box | six-yard box | between the posts | ... mirrored.

    Returns:
        The x edges and the y edges, both ascending.
    """
    gx, cy = pitch.goal_x, pitch.goal_centre_y
    x_edges = [
        gx - 36,
        gx - 24,
        gx - pitch.penalty_area_depth,
        gx - 12,
        gx - pitch.six_yard_box_depth,
        gx,
    ]
    y_edges = [
        0.0,
        cy - pitch.penalty_area_width / 2,
        cy - pitch.six_yard_box_width / 2,
        pitch.goal_post_low_y,
        pitch.goal_post_high_y,
        cy + pitch.six_yard_box_width / 2,
        cy + pitch.penalty_area_width / 2,
        pitch.width,
    ]
    return x_edges, y_edges


def plot_zone_heatmap(
    shots: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    statistic: str = "goal_rate",
    min_shots: int = 50,
    fontsize: int = 12,
) -> Axes:
    """Divide the area in front of goal into zones and write a number in each.

    Only the last 36 yards are drawn (where nearly all shots are), so the zones are large
    enough to read. Labels are white on dark zones and black on light ones.

    Args:
        shots: Rows of the shot table; needs ``location`` (and ``shot_outcome`` for rates).
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        statistic: ``"goal_rate"``: share of shots in the zone that were scored.
            ``"share"``: share of all the given shots that were taken from the zone.
        min_shots: For goal rates, zones with fewer shots are left blank: a rate
            from a handful of shots is mostly luck.
        fontsize: Size of the zone labels; lower it for small panels.

    Returns:
        The axes the heatmap was drawn on.
    """
    x_edges, y_edges = zone_edges()
    # pad_bottom is negative to cut the half pitch (x 60-120) down to the zones (x 84-120).
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pad_bottom=-(x_edges[0] - PITCH.length / 2) + 2,
        line_color=MISS_COLOUR,
        line_zorder=2,
        linewidth=1.5,
    )
    if ax is None:
        _, ax = pitch.draw(figsize=(7, 5))
    else:
        pitch.draw(ax=ax)
    xy = location_xy(shots["location"])
    bins = (x_edges, y_edges)
    counts = pitch.bin_statistic(xy["x"], xy["y"], statistic="count", bins=bins)
    if statistic == "goal_rate":
        stats = pitch.bin_statistic(
            xy["x"], xy["y"], values=is_goal(shots).astype(float), statistic="mean", bins=bins
        )
        stats["statistic"] = np.where(counts["statistic"] >= min_shots, stats["statistic"], np.nan)
        vmax = 0.4  # higher rates (only right in front of goal) share the darkest colour
    elif statistic == "share":
        stats = counts
        share = counts["statistic"] / len(shots)
        stats["statistic"] = np.where(share >= 0.005, share, np.nan)  # hide < 0.5%
        vmax = float(np.nanmax(stats["statistic"]))
    else:
        raise ValueError(f"statistic must be 'goal_rate' or 'share', not {statistic!r}")

    norm = Normalize(vmin=0, vmax=vmax)
    pitch.heatmap(stats, ax=ax, cmap=ZONE_CMAP, norm=norm, edgecolors="white", linewidth=2)
    values = stats["statistic"].ravel()
    for value, cx, cy in zip(values, stats["cx"].ravel(), stats["cy"].ravel(), strict=True):
        if np.isnan(value):
            continue
        pitch.annotate(
            f"{value:.0%}",
            (cx, cy),
            ax=ax,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color="white" if norm(value) > 0.5 else INK,  # readable on dark and light
        )
    if title:
        ax.set_title(title)
    return ax


def plot_goal_rate(
    table: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    reference: float | None = None,
    sort: bool = False,
) -> Axes:
    """Horizontal bars: the goal rate per group, its 95% interval and number of shots.

    Args:
        table: Output of ``eda.goal_rate_table``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        ylabel: Optional label of the grouping variable.
        reference: Optional average goal rate, drawn as a dashed line.
        sort: Order the bars from highest to lowest goal rate (for unordered groups).

    Returns:
        The axes the bars were drawn on.
    """
    if sort:
        table = table.sort_values("goal_rate", ascending=False)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.5 * len(table) + 1.3), layout="constrained")
    positions = np.arange(len(table))[::-1]  # first group at the top
    ax.barh(positions, table["goal_rate"], height=0.6, color=GOAL_COLOUR)
    ax.errorbar(
        table["goal_rate"],
        positions,
        xerr=[table["goal_rate"] - table["ci_low"], table["ci_high"] - table["goal_rate"]],
        fmt="none",
        ecolor=INK,
        elinewidth=1.2,
        capsize=3,
    )
    # The value sits just right of the whisker, so it never overlaps it.
    offset = 0.01 * table["ci_high"].max()
    for position, rate, high in zip(positions, table["goal_rate"], table["ci_high"], strict=True):
        ax.text(high + offset, position, _rate_label(rate), va="center", **_VALUE_LABEL)
    labels = [
        f"{_band_label(g)}  (n={n:,})" for g, n in zip(table.index, table["shots"], strict=True)
    ]
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, table["ci_high"].max() * 1.15)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Goal rate (bar) and 95% interval (whisker)")
    if reference is not None:
        _draw_reference(ax, reference, vertical=True)
    _tidy(ax, "x")
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=14 if reference is not None else 6)
    return ax


def plot_volume_and_rate(
    table: pd.DataFrame,
    xlabel: str,
    title: str,
    reference: float | None = None,
) -> Figure:
    """Two stacked panels for ordered groups: how many shots (top), how often scored (bottom).

    Separate panels instead of one chart with two y-axes: two scales on one chart invite
    the reader to compare heights that are not comparable.

    Args:
        table: Output of ``eda.goal_rate_table`` for ordered groups (distance bands, ...).
        xlabel: Label of the grouping variable.
        title: Figure title.
        reference: Optional average goal rate, drawn as a dashed line.

    Returns:
        The figure.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 6.5), height_ratios=[1, 2], layout="constrained"
    )
    x = np.arange(len(table))

    bars = top.bar(x, table["shots"], color=MISS_COLOUR, width=0.7)
    top.bar_label(bars, labels=[f"{n:,}" for n in table["shots"]], fontsize=8, color=INK)
    top.set_ylabel("Shots")
    top.set_ylim(0, table["shots"].max() * 1.2)
    _tidy(top, "y")

    bottom.fill_between(
        x,
        table["ci_low"],
        table["ci_high"],
        color=GOAL_COLOUR,
        alpha=0.18,
        linewidth=0,
        label="95% interval",
    )
    bottom.plot(
        x, table["goal_rate"], color=GOAL_COLOUR, marker="o", linewidth=2, label="goal rate"
    )
    for xi, rate, high in zip(x, table["goal_rate"], table["ci_high"], strict=True):
        bottom.annotate(
            _rate_label(rate),
            (xi, high),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            **_VALUE_LABEL,
        )
    bottom.set_ylim(0, table["ci_high"].max() * 1.15)
    bottom.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    bottom.set_ylabel("Goal rate")
    if reference is not None:
        _draw_reference(bottom, reference, vertical=False)
    bottom.set_xticks(x, [_band_label(g) for g in table.index])
    bottom.set_xlabel(xlabel)
    # Outside the plot, at the top right: never on top of a line or a label.
    bottom.legend(loc="upper left", frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    _tidy(bottom, "y")
    fig.suptitle(title)
    return fig


def plot_goal_rate_lines(
    tables: dict[str, pd.DataFrame],
    xlabel: str,
    ax: Axes | None = None,
    title: str | None = None,
    show_intervals: bool = True,
) -> Axes:
    """One goal-rate line per group (e.g. per league) over the same ordered bands.

    Args:
        tables: Group name -> output of ``eda.goal_rate_table`` over the same bands.
            At most four groups (one colour each).
        xlabel: Label of the bands.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        show_intervals: Shade each line's 95% interval. Where two shaded bands overlap,
            the difference between the groups may be noise.

    Returns:
        The axes the lines were drawn on.
    """
    if len(tables) > len(CATEGORICAL_COLOURS):
        raise ValueError(f"At most {len(CATEGORICAL_COLOURS)} groups can be told apart.")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for (name, table), colour in zip(tables.items(), CATEGORICAL_COLOURS, strict=False):
        x = np.arange(len(table))
        ax.plot(x, table["goal_rate"], marker="o", linewidth=2, color=colour, label=name)
        if show_intervals:
            ax.fill_between(
                x, table["ci_low"], table["ci_high"], color=colour, alpha=0.12, linewidth=0
            )
    first = next(iter(tables.values()))
    ax.set_xticks(np.arange(len(first)), [_band_label(g) for g in first.index])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Goal rate")
    ax.legend(frameon=False)
    _tidy(ax, "y")
    if title:
        ax.set_title(title)
    return ax


def plot_shares(
    shares: pd.Series,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Horizontal bars of shares (e.g. % of all goals per play pattern), largest first.

    Args:
        shares: Values between 0 and 1, indexed by group.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the bars were drawn on.
    """
    shares = shares.sort_values(ascending=False)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.5 * len(shares) + 1.3), layout="constrained")
    positions = np.arange(len(shares))[::-1]
    bars = ax.barh(positions, shares, height=0.6, color=GOAL_COLOUR)
    ax.bar_label(
        bars, labels=[f"{share:.1%}" for share in shares], padding=3, fontsize=9, color=INK
    )
    ax.set_yticks(positions, [str(group) for group in shares.index])
    ax.set_xlim(0, shares.max() * 1.15)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def plot_goals_vs_expected(
    table: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Horizontal bars: goals scored as a % of the goals expected, with a 95% interval.

    100% means "scores exactly as many goals as expected"; the dashed line marks it.

    Args:
        table: Output of ``eda.goals_vs_expected``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the bars were drawn on.
    """
    table = table.sort_values("ratio", ascending=False)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.6 * len(table) + 1.5), layout="constrained")
    positions = np.arange(len(table))[::-1]
    ax.barh(positions, table["ratio"], height=0.6, color=GOAL_COLOUR)
    ax.errorbar(
        table["ratio"],
        positions,
        xerr=[table["ratio"] - table["ci_low"], table["ci_high"] - table["ratio"]],
        fmt="none",
        ecolor=INK,
        elinewidth=1.2,
        capsize=3,
    )
    offset = 0.01 * table["ci_high"].max()
    for position, ratio, high in zip(positions, table["ratio"], table["ci_high"], strict=True):
        ax.text(high + offset, position, f"{ratio:.0%}", va="center", **_VALUE_LABEL)
    labels = [
        f"{group}  ({goals:,.0f} goals vs {expected:,.0f} expected)"
        for group, goals, expected in zip(
            table.index, table["goals"], table["expected"], strict=True
        )
    ]
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, table["ci_high"].max() * 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Goals scored ÷ goals expected (bar) and 95% interval (whisker)")
    _draw_reference(ax, 1.0, vertical=True, label="as expected (100%)")
    _tidy(ax, "x")
    if title:
        ax.set_title(title, pad=14)
    return ax


def plot_freeze_frame(
    shot: pd.Series,
    ax: Axes | None = None,
    title: str | None = None,
    pitch_config: PitchConfig = PITCH,
) -> Axes:
    """Draw one shot's freeze frame: who stood where at the moment of the shot.

    The shaded triangle is the *shooting cone*: from the ball to the two posts. Defenders
    inside it can block the shot. Attackers are blue, defenders orange, the goalkeeper an
    orange square, the shooter a large blue star.

    Args:
        shot: One row of the raw shot table; needs ``location`` and ``shot_freeze_frame``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        pitch_config: Pitch geometry (for the posts).

    Returns:
        The axes the freeze frame was drawn on.
    """
    x, y = shot["location"][:2]
    # Show only the part of the half where the players are (plus a margin), so they look big.
    furthest = min([x, *(player["location"][0] for player in shot["shot_freeze_frame"])])
    start = float(np.clip(furthest - 4, pitch_config.length / 2, pitch_config.length - 30))
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pad_bottom=-(start - pitch_config.length / 2),
        line_color=PITCH_LINE_COLOUR,
        line_zorder=2,
    )
    if ax is None:
        _, ax = pitch.draw(figsize=(8, 6))
    else:
        pitch.draw(ax=ax)
    cone = [
        (x, y),
        (pitch_config.goal_x, pitch_config.goal_post_low_y),
        (pitch_config.goal_x, pitch_config.goal_post_high_y),
    ]
    pitch.polygon([cone], ax=ax, color=GOAL_COLOUR, alpha=0.15, zorder=1)

    defender_colour = CATEGORICAL_COLOURS[1]
    groups: dict[str, list[tuple[float, float]]] = {"team": [], "def": [], "gk": []}
    for player in shot["shot_freeze_frame"]:
        location = tuple(player["location"][:2])
        if player["teammate"]:
            groups["team"].append(location)
        elif player["position"]["name"] == "Goalkeeper":
            groups["gk"].append(location)
        else:
            groups["def"].append(location)
    styles = {
        "team": {"color": GOAL_COLOUR, "marker": "o", "s": 220, "label": "Teammate"},
        "def": {"color": defender_colour, "marker": "o", "s": 220, "label": "Defender"},
        "gk": {"color": defender_colour, "marker": "s", "s": 260, "label": "Goalkeeper"},
    }
    for key, points in groups.items():
        if points:
            xs, ys = zip(*points, strict=True)
            pitch.scatter(
                xs, ys, ax=ax, edgecolors="white", linewidths=1.2, zorder=3, **styles[key]
            )
    pitch.scatter(
        x, y, ax=ax, marker="*", s=800, color=GOAL_COLOUR, edgecolors=INK, zorder=4, label="Shooter"
    )
    handles, _ = ax.get_legend_handles_labels()
    cone_key = Patch(color=GOAL_COLOUR, alpha=0.15, label="Shooting cone (ball to posts)")
    ax.legend(
        handles=[*handles, cone_key],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=5,
        frameon=False,
    )
    if title:
        ax.set_title(title)
    return ax


def plot_rate_vs_distance(
    table: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    reference: float | None = None,
    label_positions: dict[str, str] | None = None,
) -> Axes:
    """Bubble chart: each group's goal rate (up) against how far out its shots are (across).

    Shows at a glance whether a group scores often *because* it shoots from close by
    (bottom-left to top-left) or despite its distance. Bubble area = number of shots.

    Args:
        table: ``eda.goal_rate_table`` output plus a ``median_distance`` column.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        reference: Optional average goal rate, drawn as a dashed line.
        label_positions: Group -> "right" (default), "left", "above" or "below", to move
            a label away from a neighbouring bubble.

    Returns:
        The axes the bubbles were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 7.5), layout="constrained")
    positions = label_positions or {}
    sizes = 60 + 2400 * table["shots"] / table["shots"].max()
    ax.scatter(
        table["median_distance"],
        table["goal_rate"],
        s=sizes,
        color=GOAL_COLOUR,
        alpha=0.75,
        edgecolors="white",
        linewidths=1.5,
        zorder=3,
    )
    directions = {"right": (1, 0, "left"), "left": (-1, 0, "right")}
    directions |= {"above": (0, 1, "center"), "below": (0, -1, "center")}
    for (group, row), size in zip(table.iterrows(), sizes, strict=True):
        # Start the label just outside the bubble: its radius in points is sqrt(area / pi).
        gap = np.sqrt(size / np.pi) + 6
        sx, sy, ha = directions[positions.get(str(group), "right")]
        dx, dy = sx * gap, sy * (gap + 6)
        ax.annotate(
            f"{group}\n{row['goal_rate']:.1%} (n={row['shots']:,.0f})",
            (row["median_distance"], row["goal_rate"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=9,
            color=INK,
        )
    if reference is not None:
        _draw_reference(ax, reference, vertical=False)
    ax.set_xlim(0, table["median_distance"].max() * 1.25)
    ax.set_ylim(0, table["goal_rate"].max() * 1.2)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Median distance of the shots (yards): further right = further from goal")
    ax.set_ylabel("Goal rate")
    _tidy(ax, "both")
    if title:
        ax.set_title(title)
    return ax


def plot_rate_grid(
    shots: pd.DataFrame,
    rows: pd.Series,
    columns: pd.Series,
    ax: Axes | None = None,
    title: str | None = None,
    row_label: str | None = None,
    column_label: str | None = None,
    min_shots: int = 30,
    total_label: str = "All\ndistances",
) -> Axes:
    """Grid of goal rates: one row per group, one column per band, plus an overall column.

    Reading a row left to right shows the effect of the column variable (e.g. distance);
    reading a column top to bottom shows the effect of the row variable *at the same
    distance*. The last column ignores the bands, so comparing it with the others shows
    whether a simple overall comparison is misleading (confounding).

    Args:
        shots: Rows of the shot or model table.
        rows: Group per shot (rows of the grid), aligned with ``shots``.
        columns: Band per shot (columns of the grid), aligned with ``shots``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        row_label: Label of the row variable.
        column_label: Label of the column variable.
        min_shots: Cells with fewer shots are left blank (too noisy).
        total_label: Header of the overall column.

    Returns:
        The axes the grid was drawn on.
    """
    by_cell = goal_rate_table(shots, [rows.rename("_row"), columns.rename("_column")])
    grid = by_cell.reset_index().pivot_table(
        index="_row", columns="_column", values=["goal_rate", "shots"], observed=True
    )
    rate, count = grid["goal_rate"].copy(), grid["shots"].copy()
    # Plain-text headers ("6-12"), so the overall column can be added to categorical bands.
    rate.columns = count.columns = [_band_label(band) for band in rate.columns]
    overall = goal_rate_table(shots, rows.rename("_row"))
    rate[total_label] = overall["goal_rate"]
    count[total_label] = overall["shots"]
    rate = rate.where(count >= min_shots)

    if ax is None:
        _, ax = plt.subplots(
            figsize=(1.7 * rate.shape[1] + 2.5, 0.9 * rate.shape[0] + 1.8), layout="constrained"
        )
    norm = Normalize(vmin=0, vmax=0.4)  # higher rates share the darkest colour
    rates, counts = rate.to_numpy(float), count.to_numpy(float)
    ax.imshow(np.ma.masked_invalid(rates), cmap=SEQUENTIAL_CMAP, norm=norm)
    for i, j in np.ndindex(rates.shape):
        value = rates[i, j]
        if np.isnan(value):
            continue
        ax.text(
            j,
            i,
            f"{value:.1%}\n(n={counts[i, j]:,.0f})",
            ha="center",
            va="center",
            fontsize=10,
            color="white" if norm(value) > 0.35 else INK,  # white from medium blue onwards
        )
    # A white gap separates the overall column from the distance bands.
    ax.axvline(rate.shape[1] - 1.5, color="white", linewidth=6)
    ax.set_xticks(range(rate.shape[1]), [_band_label(c) for c in rate.columns])
    ax.set_yticks(range(rate.shape[0]), [_band_label(r) for r in rate.index])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    if column_label:
        ax.set_xlabel(column_label)
    if row_label:
        ax.set_ylabel(row_label)
    if title:
        ax.set_title(title)
    return ax


def plot_dumbbell(
    tables: dict[str, pd.DataFrame],
    ax: Axes | None = None,
    title: str | None = None,
    ylabel: str | None = None,
) -> Axes:
    """Two groups compared band by band: a dot per group, a line showing the gap.

    Args:
        tables: Exactly two entries: group name -> ``eda.goal_rate_table`` over the same
            bands (e.g. distance bands).
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        ylabel: Label of the bands.

    Returns:
        The axes the dumbbells were drawn on.
    """
    if len(tables) != 2:
        raise ValueError("A dumbbell chart compares exactly two groups.")
    (name_a, table_a), (name_b, table_b) = tables.items()
    bands = table_a.index.intersection(table_b.index)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.8 * len(bands) + 1.8), layout="constrained")
    positions = np.arange(len(bands))[::-1]  # first band at the top
    rate_a, rate_b = table_a.loc[bands, "goal_rate"], table_b.loc[bands, "goal_rate"]
    ax.hlines(positions, rate_a, rate_b, color=PITCH_LINE_COLOUR, linewidth=4, zorder=1)
    for rates, colour, name in [
        (rate_a, CATEGORICAL_COLOURS[0], name_a),
        (rate_b, CATEGORICAL_COLOURS[1], name_b),
    ]:
        ax.scatter(rates, positions, s=140, color=colour, zorder=3, label=name)
        for position, rate, other in zip(positions, rates, rate_a + rate_b - rates, strict=True):
            # Each label sits on the outer side of its dot, away from the other dot.
            outward = 1 if rate >= other else -1
            ax.annotate(
                _rate_label(rate),
                (rate, position),
                xytext=(12 * outward, 0),
                textcoords="offset points",
                ha="left" if outward > 0 else "right",
                va="center",
                fontsize=9,
                color=INK,
            )
    ax.set_yticks(positions, [_band_label(b) for b in bands])
    # Room on the left too, for the label of a dot close to 0%.
    top = max(rate_a.max(), rate_b.max())
    ax.set_xlim(-0.08 * top, top * 1.2)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Goal rate")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", frameon=False)
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def plot_goal_rate_dots(
    table: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    reference: float | None = None,
) -> Axes:
    """Ordered groups as dots with their 95% interval, left to right (a "dot plot").

    Args:
        table: Output of ``eda.goal_rate_table`` for ordered groups (bands).
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        xlabel: Label of the grouping variable.
        reference: Optional average goal rate, drawn as a dashed line.

    Returns:
        The axes the dots were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
    x = np.arange(len(table))
    ax.errorbar(
        x,
        table["goal_rate"],
        yerr=[table["goal_rate"] - table["ci_low"], table["ci_high"] - table["goal_rate"]],
        fmt="none",
        ecolor=INK,
        elinewidth=1.2,
        capsize=4,
        zorder=2,
    )
    ax.scatter(x, table["goal_rate"], s=160, color=GOAL_COLOUR, zorder=3)
    for xi, rate, high in zip(x, table["goal_rate"], table["ci_high"], strict=True):
        ax.annotate(
            _rate_label(rate),
            (xi, high),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            **_VALUE_LABEL,
        )
    labels = [
        f"{_band_label(g)}\n(n={n:,})" for g, n in zip(table.index, table["shots"], strict=True)
    ]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, table["ci_high"].max() * 1.15)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel("Goal rate (dot) and 95% interval (whisker)")
    if xlabel:
        ax.set_xlabel(xlabel)
    if reference is not None:
        _draw_reference(ax, reference, vertical=False)
    _tidy(ax, "y")
    if title:
        ax.set_title(title)
    return ax


# ---------------------------------------------------------------- model charts (notebook 04+)


def plot_empirical_logit(
    table: pd.DataFrame, ax: Axes | None = None, title: str | None = None, xlabel: str = ""
) -> Axes:
    """Observed log-odds per bin (dots) and the best straight line through them (dashed).

    If the dots bend away from the line, a straight-line effect is the wrong shape.

    Args:
        table: Output of ``models.empirical_logit``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        xlabel: Name of the feature.

    Returns:
        The axes the chart was drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    slope, intercept = np.polyfit(table["value"], table["logit"], deg=1, w=np.sqrt(table["shots"]))
    line_x = np.linspace(table["value"].min(), table["value"].max(), 50)
    ax.plot(
        line_x,
        intercept + slope * line_x,
        color=MISS_COLOUR,
        linestyle="--",
        linewidth=2,
        label="best straight line",
    )
    ax.scatter(table["value"], table["logit"], s=110, color=GOAL_COLOUR, zorder=3, label="observed")
    # Second axis labels: the goal rate that each log-odds value means.
    rates = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    secondary = ax.secondary_yaxis("right")
    secondary.set_yticks(np.log(rates / (1 - rates)), [f"{r:.0%}" for r in rates])
    secondary.set_ylabel("Goal rate")
    ax.set_ylabel("Log-odds of a goal")
    ax.set_xlabel(xlabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    _tidy(ax, "both")
    if title:
        ax.set_title(title)
    return ax


def plot_calibration(
    tables: dict[str, pd.DataFrame],
    highlight: str,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Calibration (reliability) diagram: average xG vs actual goal rate per group of shots.

    Points on the diagonal = the model is right on average for those shots. Above the line =
    more goals than predicted (the model is too cautious), below = fewer (too confident).
    Both axes use a square-root scale, so the many small xG values are not squeezed together.
    One model is highlighted (dots and 95% intervals); the others are thin grey lines for
    context, so several panels can be compared without lines covering each other.

    Args:
        tables: Model name -> output of ``evaluation.calibration_table``.
        highlight: The model to draw in colour.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the diagram was drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    low = 0.005
    top = max(max(t["ci_high"].max(), t["mean_xg"].max()) for t in tables.values()) * 1.1
    ax.plot([low, top], [low, top], color=INK, linestyle="--", linewidth=1, zorder=1)
    for name, table in tables.items():
        if name != highlight:
            ax.plot(table["mean_xg"], table["goal_rate"], color="#cfcfcf", linewidth=1.5, zorder=1)
    table = tables[highlight]
    ax.errorbar(
        table["mean_xg"],
        table["goal_rate"],
        yerr=[table["goal_rate"] - table["ci_low"], table["ci_high"] - table["goal_rate"]],
        fmt="o-",
        color=GOAL_COLOUR,
        markersize=9,
        linewidth=2,
        elinewidth=1.4,
        capsize=4,
        zorder=3,
    )
    ax.set_xscale("function", functions=(np.sqrt, np.square))
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5) if t < top]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlim(low, top)
    ax.set_ylim(low, top)
    # Legend in the empty corner below the diagonal (no model reaches high xG with few goals).
    handles = [
        Line2D([], [], color=GOAL_COLOUR, marker="o", linewidth=2, label="this model"),
        Line2D([], [], color="#cfcfcf", linewidth=1.5, label="the other models"),
        Line2D([], [], color=INK, linestyle="--", linewidth=1, label="perfect calibration"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    ax.set_xlabel("Average predicted xG of the group")
    ax.set_ylabel("Actual goal rate (dot) and 95% interval")
    _tidy(ax, "both")
    if title:
        ax.set_title(title)
    return ax


def plot_odds_ratios(table: pd.DataFrame, ax: Axes | None = None, title: str | None = None) -> Axes:
    """Forest plot: each feature's odds ratio (dot) with its 95% interval (line).

    Right of 1 = raises the chance of a goal, left of 1 = lowers it, all else equal. The
    axis is logarithmic, so "double" (2) and "half" (0.5) are equally far from 1.

    Args:
        table: Rows of ``models.odds_ratio_table`` to show, in display order (top first),
            indexed by readable labels.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the plot was drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 0.45 * len(table) + 1.5), layout="constrained")
    positions = np.arange(len(table))[::-1]
    # Blue = clearly above 1, orange = clearly below 1, grey = interval includes 1.
    colours = np.where(
        table["ci_low"] > 1,
        CATEGORICAL_COLOURS[0],
        np.where(table["ci_high"] < 1, CATEGORICAL_COLOURS[1], MISS_COLOUR),
    )
    ax.hlines(positions, table["ci_low"], table["ci_high"], colors=colours, linewidth=2.5)
    ax.scatter(table["odds_ratio"], positions, color=colours, s=90, zorder=3)
    ax.axvline(1, color=INK, linewidth=1)
    for position, ratio, high in zip(positions, table["odds_ratio"], table["ci_high"], strict=True):
        ax.annotate(
            f"{ratio:.2f}",
            (high, position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            **_VALUE_LABEL,
        )
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(0.2, table["ci_low"].min() * 0.8), max(6, table["ci_high"].max() * 1.6))
    ax.set_yticks(positions, table.index)
    ax.set_xlabel("Odds ratio (log scale): <1 lowers, >1 raises the chance of a goal")
    ax.legend(
        handles=[
            Patch(color=CATEGORICAL_COLOURS[0], label="raises the chance (interval above 1)"),
            Patch(color=CATEGORICAL_COLOURS[1], label="lowers the chance (interval below 1)"),
            Patch(color=MISS_COLOUR, label="no clear effect (interval crosses 1)"),
        ],
        # Below the axis title, so it never covers a row.
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=3,
        frameon=False,
    )
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def plot_log_loss_penalty(ax: Axes | None = None, title: str | None = None) -> Axes:
    """The log-loss penalty one shot costs, as a function of the xG the model gave it.

    One curve if the shot was a goal (−log xG), one if it missed (−log(1 − xG)), labelled
    directly, with three worked examples marked: a goal given 10%, a miss given 10% and a miss
    given 90%.

    Args:
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the curves were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
    p = np.linspace(0.01, 0.99, 300)
    goal, miss = CATEGORICAL_COLOURS[0], CATEGORICAL_COLOURS[1]
    ax.plot(p, -np.log(p), color=goal, linewidth=2.2)
    ax.plot(p, -np.log(1 - p), color=miss, linewidth=2.2)
    ax.text(0.035, 3.9, "the shot was a goal", color=INK, fontsize=11, ha="left")
    ax.text(0.965, 3.9, "the shot missed", color=INK, fontsize=11, ha="right")
    examples = [
        (0.1, -np.log(0.1), goal, "goal, given only 10%:\npenalty 2.30 (a confident mistake)", 1),
        (0.1, -np.log(0.9), miss, "miss, given 10%: penalty 0.11", 1),
        (0.9, -np.log(0.1), miss, "miss, given 90%:\npenalty 2.30", -1),
    ]
    for x, value, colour, text, side in examples:
        ax.scatter([x], [value], s=70, color=colour, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(
            text,
            (x, value),
            xytext=(14 * side, 8),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            fontsize=10,
            color=INK,
        )
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("xG the model gave the shot")
    ax.set_ylabel("Log-loss penalty for this shot (lower is better)")
    ax.set_ylim(0, 4.7)
    _tidy(ax, "both")
    if title:
        ax.set_title(title)
    return ax


def plot_variable_importance(
    table: pd.DataFrame, ax: Axes | None = None, title: str | None = None, alpha: float = 0.05
) -> Axes:
    """How much worse the cross-validated log loss gets without each variable, with p-values.

    Blue = significant and helps the predictions; grey = not significant or no help.

    Args:
        table: ``significance_table`` joined with ``drop_one_scores``, indexed by labels.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        alpha: Significance level for the colour.

    Returns:
        The axes the bars were drawn on.
    """
    table = table.sort_values("log_loss_increase")
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 0.5 * len(table) + 1.5), layout="constrained")
    useful = (table["robust_p_value"] <= alpha) & (table["log_loss_increase"] > 0)
    increase = table["log_loss_increase"] * 1000
    positions = np.arange(len(table))
    ax.barh(
        positions,
        increase,
        color=np.where(useful, GOAL_COLOUR, MISS_COLOUR),
        height=0.65,
        edgecolor="white",
    )
    ax.axvline(0, color=INK, linewidth=1)
    for position, value, p_value in zip(positions, increase, table["robust_p_value"], strict=True):
        label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
        ax.annotate(
            label,
            (max(value, 0), position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            **_VALUE_LABEL,
        )
    ax.set_yticks(positions, table.index)
    ax.set_xlim(min(increase.min() * 1.3, -0.5), increase.max() * 1.35)
    ax.set_xlabel("Log loss increase × 1000 without the variable (right = the variable helps)")
    ax.legend(
        handles=[
            Patch(color=GOAL_COLOUR, label=f"significant (p < {alpha}) and helps the predictions"),
            Patch(color=MISS_COLOUR, label="not significant, or no help"),
        ],
        loc="lower right",
        frameon=False,
    )
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def plot_shooter_view(
    shot: pd.Series,
    ax: Axes | None = None,
    title: str | None = None,
    pitch_config: PitchConfig = PITCH,
    every: int = 4,
) -> Axes:
    """A freeze frame with the shooter's view: which straight paths to goal are open.

    Paths from the ball to points along the goal mouth are drawn blue when open and as
    grey dashes when an opponent stands in the way (``features.goal_mouth_visibility``).

    Args:
        shot: One row of the raw shot table; needs ``location`` and ``shot_freeze_frame``.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title; the share of open goal is added to it.
        pitch_config: Pitch geometry.
        every: Draw every n-th sampled path (all of them would merge into a solid fan).

    Returns:
        The axes the view was drawn on.
    """
    x, y = shot["location"][:2]
    open_paths = goal_mouth_visibility(x, y, shot["shot_freeze_frame"], pitch_config)
    share = open_paths.mean()
    label = f"{share:.0%} of the goal open"
    ax = plot_freeze_frame(shot, ax=ax, title=f"{title} · {label}" if title else label)
    # VerticalPitch draws pitch y on the horizontal axis and pitch x on the vertical axis.
    for (goal_x, goal_y), is_open in list(
        zip(goal_mouth_targets(pitch_config), open_paths, strict=True)
    )[::every]:
        ax.plot(
            [y, goal_y],
            [x, goal_x],
            color=GOAL_COLOUR if is_open else MISS_COLOUR,
            linestyle="-" if is_open else (0, (2, 2)),
            linewidth=1.3 if is_open else 1.0,
            alpha=0.8,
            zorder=2,
        )
    # Replace the cone entry with the two kinds of path, so the chart explains itself.
    legend = ax.get_legend()
    players = legend.legend_handles[:-1]
    paths = [
        Line2D([], [], color=GOAL_COLOUR, linewidth=1.5, label="Open path"),
        Line2D([], [], color=MISS_COLOUR, linestyle=(0, (2, 2)), label="Blocked path"),
    ]
    ax.legend(
        handles=[*players, *paths],
        labels=[*(t.get_text() for t in legend.get_texts()[:-1]), "Open path", "Blocked path"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=6,
        frameon=False,
    )
    return ax


def plot_rate_matrix(
    table: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    min_shots: int = 30,
) -> Axes:
    """Goal rate for every combination of two banded variables, as a grid of cells.

    Reading along a column compares shots that share the column's band (e.g. distance):
    a change down the column is the row variable's own effect.

    Args:
        table: Output of ``eda.goal_rate_table`` grouped by two ordered categoricals
            (row variable first).
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        xlabel, ylabel: Labels of the column and row variables.
        min_shots: Cells with fewer shots are left blank (their rate is too noisy).

    Returns:
        The axes the grid was drawn on.
    """
    rows, columns = table.index.names
    flat = table.reset_index()
    rates = flat.pivot_table(index=rows, columns=columns, values="goal_rate", observed=True)
    shots = flat.pivot_table(index=rows, columns=columns, values="shots", observed=True)
    shown = rates.where(shots >= min_shots)
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    image = ax.imshow(shown.to_numpy(dtype=float), cmap=SEQUENTIAL_CMAP, vmin=0, aspect="auto")
    vmax = np.nanmax(shown.to_numpy(dtype=float))
    for (row, col), rate in np.ndenumerate(shown.to_numpy(dtype=float)):
        if np.isnan(rate):
            continue
        colour = "white" if rate > 0.55 * vmax else INK
        ax.text(col, row - 0.1, f"{rate:.0%}", ha="center", va="center", fontsize=13, color=colour)
        ax.text(
            col,
            row + 0.25,
            f"n={int(shots.iloc[row, col]):,}",
            ha="center",
            va="center",
            fontsize=8,
            color=colour,
        )
    ax.set_xticks(range(rates.shape[1]), [str(c) for c in rates.columns])
    ax.set_yticks(range(rates.shape[0]), [str(r) for r in rates.index])
    ax.set_xlabel(xlabel or "")
    ax.set_ylabel(ylabel or "")
    colourbar = ax.figure.colorbar(image, ax=ax, shrink=0.8, format=PercentFormatter(1.0, 0))
    colourbar.set_label(f"Share of shots scored (n = shots; blank = under {min_shots} shots)")
    ax.spines[:].set_visible(False)
    if title:
        ax.set_title(title)
    return ax


def plot_bootstrap_differences(
    table: pd.DataFrame,
    ax: Axes | None = None,
    title: str | None = None,
    reference: str = "the reference",
) -> Axes:
    """Log-loss differences against one reference model, with their 95% bootstrap intervals.

    One row per model: a bar over the 95% interval with a dot at the observed difference.
    If a bar does not touch the zero line, the difference is real at the 5% level (blue);
    otherwise it is grey (cannot tell the two apart). The chart carries its own legend and
    direction hints, so it can be read without the text around it.

    Args:
        table: One row per model (index = label), with the ``difference``, ``ci_low`` and
            ``ci_high`` columns of ``evaluation.paired_bootstrap`` (model minus reference;
            negative = the model is better). An optional ``holm_p`` column is printed next
            to each interval. Drawn top to bottom in the table's order.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        reference: Name of the model every row is compared with, used in the labels.

    Returns:
        The axes the intervals were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 1.4 * len(table) + 1.5), layout="constrained")
    rows = table.iloc[::-1]
    ax.axvline(0, color=INK, linewidth=1.2, linestyle="--")
    ax.set_yticks(range(len(rows)), rows.index)
    ax.set_ylim(-0.7, len(rows) + 0.2)
    # Direction hints at the top, on either side of the zero line.
    top = len(rows) - 0.05
    hint = {"va": "center", "fontsize": 10, "color": INK}
    ax.text(0, top, f"← better than {reference}   ", ha="right", **hint)
    ax.text(0, top, f"   worse than {reference} →", ha="left", **hint)
    holm = rows["holm_p"] if "holm_p" in rows else pd.Series(np.nan, index=rows.index)
    for position, (middle, low, high, p) in enumerate(
        zip(
            rows["difference"] * 1000,
            rows["ci_low"] * 1000,
            rows["ci_high"] * 1000,
            holm,
            strict=True,
        )
    ):
        significant = high < 0 or low > 0
        colour = GOAL_COLOUR if significant else MISS_COLOUR
        ax.hlines(position, low, high, color=colour, linewidth=14, alpha=0.45)
        ax.scatter(middle, position, s=140, color=colour, edgecolors="white", zorder=3)
        label = f"{middle:+.2f}  [{low:+.2f}, {high:+.2f}]"
        if not np.isnan(p):
            label += f"   Holm p = {p:.2f}"
        ax.annotate(
            label,
            (high, position),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            **_VALUE_LABEL,
        )
    left, right = ax.get_xlim()
    ax.set_xlim(left, right + 0.45 * (right - left))
    ax.set_xlabel(
        f"Log loss of the model minus {reference}'s, × 1000 (dot = difference, bar = 95% interval)"
    )
    ax.legend(
        handles=[
            Patch(color=GOAL_COLOUR, alpha=0.6, label="real difference (bar misses 0)"),
            Patch(color=MISS_COLOUR, alpha=0.6, label="cannot tell apart (bar crosses 0)"),
        ],
        loc="lower right",
        frameon=False,
    )
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def plot_interaction_curves(
    curves: dict[str, pd.DataFrame],
    title: str | None = None,
) -> Figure:
    """Small multiples, one per model: xG against the open goal, one line per distance.

    Args:
        curves: Model name -> output of ``models.interaction_curves``.
        title: Optional figure title.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(
        len(curves), 1, figsize=(11, 4.6 * len(curves)), sharex=True, layout="constrained"
    )
    axes = np.atleast_1d(axes)
    distances = next(iter(curves.values())).columns
    colours = dict(zip(distances, CATEGORICAL_COLOURS, strict=False))
    top = max(float(table.to_numpy().max()) for table in curves.values())
    for ax, (name, table) in zip(axes, curves.items(), strict=True):
        for distance in distances:
            ax.plot(table.index, table[distance], color=colours[distance], linewidth=2.2)
            ax.annotate(
                f"{distance:g} yd",
                (table.index[-1], table[distance].iloc[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=INK,
            )
        ax.set_ylim(0, top * 1.08)
        ax.set_title(name, loc="left")
        ax.set_ylabel("Predicted xG")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        _tidy(ax, "y")
    axes[-1].xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[-1].set_xlabel("Share of the goal mouth open")
    axes[0].set_xlim(0, 1.12)
    if title:
        fig.suptitle(title)
    return fig


# Marker shapes tell the forms apart without colour (notebook 06).
_FORM_MARKERS = {"straight": "o", "log": "s", "quadratic": "^", "cubic": "v", "spline": "D"}


def plot_form_comparison(
    table: pd.DataFrame, ax: Axes | None = None, title: str | None = None
) -> Axes:
    """Which shape fits each number best? Cross-validated log loss of every form, per variable.

    One row per variable; one marker per form, placed at its log loss minus the variable's
    best form (× 1000), so the best form sits at 0. The best form is blue and named; the
    others are grey, told apart by their marker shape (legend).

    Args:
        table: Variables (index) × forms (columns), cross-validated log loss.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the markers were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 0.8 * len(table) + 2), layout="constrained")
    gaps = (table.sub(table.min(axis=1), axis=0) * 1000).iloc[::-1]
    for position, (_, row) in enumerate(gaps.iterrows()):
        ax.hlines(position, 0, row.max(), color=PITCH_LINE_COLOUR, linewidth=1, zorder=1)
        for form, gap in row.items():
            best = gap == 0
            ax.scatter(
                gap,
                position,
                marker=_FORM_MARKERS.get(str(form), "o"),
                s=110 if best else 70,
                color=GOAL_COLOUR if best else MISS_COLOUR,
                edgecolors="white",
                zorder=3 if best else 2,
            )
        ax.annotate(
            f"best: {row.idxmin()}",
            (row.max(), position),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            **_VALUE_LABEL,
        )
    ax.set_yticks(range(len(gaps)), gaps.index)
    left, right = ax.get_xlim()
    ax.set_xlim(min(left, -0.05 * right), right * 1.3)
    ax.set_xlabel("Log loss above the variable's best form × 1000 (0 = best)")
    handles = [
        Line2D([], [], marker=marker, linestyle="", color=MISS_COLOUR, markersize=8, label=form)
        for form, marker in _FORM_MARKERS.items()
        if form in table.columns
    ]
    ax.legend(handles=handles, title="Form", loc="lower right", frameon=False)
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def plot_goals_minus_xg(
    groups: pd.Series,
    y: pd.Series,
    p: pd.Series | np.ndarray,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Does a model already know about a feature? Goals minus xG per 100 shots, by group.

    If the model already uses the information a feature carries, every group scores as
    many goals as its xG says (dots on the zero line). A group whose interval stays away
    from zero is one the model mis-rates: the feature has something new to add.

    The whisker is a 95% interval from the binomial variance of the predictions,
    ±1.96 × √Σp(1−p), per 100 shots.

    Args:
        groups: The group of each shot (e.g. a band of the feature).
        y: Goal (1) or not (0), aligned with ``groups``.
        p: The model's xG for the same shots.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.

    Returns:
        The axes the dots were drawn on.
    """
    # Keep the group's own order (e.g. "2+ down" ... "2+ up"), not alphabetical order.
    frame = pd.DataFrame(
        {
            "group": groups.reset_index(drop=True),
            "y": np.asarray(y, float),
            "p": np.asarray(p, float),
        }
    )
    frame["v"] = frame["p"] * (1 - frame["p"])
    summary = frame.groupby("group", observed=True).agg(
        n=("y", "size"), goals=("y", "sum"), xg=("p", "sum"), v=("v", "sum")
    )
    gap = (summary["goals"] - summary["xg"]) / summary["n"] * 100
    half = 1.96 * np.sqrt(summary["v"]) / summary["n"] * 100
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 0.6 * len(summary) + 1.5), layout="constrained")
    positions = np.arange(len(summary))[::-1]
    clear = (gap - half > 0) | (gap + half < 0)
    for position, g, h, c in zip(positions, gap, half, clear, strict=True):
        colour = GOAL_COLOUR if c else MISS_COLOUR
        ax.hlines(position, g - h, g + h, color=INK, linewidth=1.2, zorder=1)
        ax.scatter(g, position, s=70, color=colour, edgecolors="white", zorder=3)
    ax.axvline(0, color=INK, linewidth=1, linestyle="--")
    labels = [f"{_band_label(group)}  (n={n:,})" for group, n in summary["n"].items()]
    ax.set_yticks(positions, labels)
    ax.set_ylim(-0.7, len(summary) - 0.3)
    ax.set_xlabel("Goals minus xG per 100 shots (right = more goals than expected)")
    _tidy(ax, "x")
    if title:
        ax.set_title(title)
    return ax


def _spread(values: pd.Series, gap: float) -> pd.Series:
    """Label heights for ``values``: in the same order, but at least ``gap`` apart."""
    placed = values.sort_values().copy()
    for i in range(1, len(placed)):
        placed.iloc[i] = max(placed.iloc[i], placed.iloc[i - 1] + gap)
    return placed.reindex(values.index)


def plot_slope(
    before: pd.Series,
    after: pd.Series,
    ax: Axes | None = None,
    title: str | None = None,
    labels: tuple[str, str] = ("Cross-validation", "Test set"),
    highlight: str | None = None,
    benchmark: str | None = None,
) -> Axes:
    """A slope chart: each model's score at two moments, joined by a line.

    Parallel lines = every model moved by the same amount (the new data is simply easier or
    harder); crossing lines = the ranking changed. Labels too close to read are spread
    apart, with a thin line to their point.

    Args:
        before: Score per model (index = model name) at the first moment.
        after: Score per model at the second moment.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        labels: Names of the two moments.
        highlight: Model drawn in blue; the others are grey.
        benchmark: Model drawn as a dark dashed line (e.g. the benchmark to beat).

    Returns:
        The axes the lines were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    for name in before.index:
        colour, width, style = MISS_COLOUR, 1.5, "-"
        if name == highlight:
            colour, width = GOAL_COLOUR, 2.5
        elif name == benchmark:
            colour, width, style = INK, 2.0, "--"
        ax.plot(
            [0, 1],
            [before[name], after[name]],
            color=colour,
            linewidth=width,
            linestyle=style,
            marker="o",
            markersize=8,
        )
    span = float(max(before.max(), after.max()) - min(before.min(), after.min()))
    for side, values, align, offset in ((0, before, "right", -0.06), (1, after, "left", 0.06)):
        heights = _spread(values, span / 30)
        for name, value in values.items():
            text = f"{value:.4f}" if side == 0 else f"{value:.4f}  {name}"
            ax.annotate(
                text,
                (side, value),
                xytext=(side + offset, heights[name]),
                textcoords="data",
                ha=align,
                va="center",
                fontsize=9,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": PITCH_LINE_COLOUR, "linewidth": 0.6},
            )
    ax.set_xticks([0, 1], list(labels))
    ax.set_xlim(-0.45, 1.9)
    ax.set_ylabel("Log loss (lower = better)")
    _tidy(ax, "y")
    if title:
        ax.set_title(title)
    return ax


def plot_player_finishing(
    table: pd.DataFrame, ax: Axes | None = None, title: str | None = None, label: int = 5
) -> Axes:
    """Goals against xG, one dot per player, with the "average finisher" diagonal.

    A dot above the diagonal scored more than the chances were worth. The grey band is the
    95% luck band of an average finisher, ±1.96 × √Σp(1−p), drawn at a typical player's xG
    per shot. Blue dots lie outside their own luck band. Players named: the ``label`` with
    the most goals above xG and the ``label`` with the most below.

    Args:
        table: Output of ``finishing.finishing_table`` (per player).
        ax: Axes to draw on; a new figure is created if omitted.
        title: Optional axes title.
        label: How many players to name at each end.

    Returns:
        The axes the dots were drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    top = float(max(table["xg"].max(), table["goals"].max())) * 1.05
    line = np.linspace(0, top, 100)
    typical = float(table["xg_per_shot"].median())
    band = 1.96 * np.sqrt(line * (1 - typical))
    ax.fill_between(
        line,
        line - band,
        line + band,
        color=MISS_COLOUR,
        alpha=0.18,
        linewidth=0,
        label="95% luck band (average finisher)",
    )
    ax.plot(line, line, color=INK, linestyle="--", linewidth=1, label="goals = xG")
    outside = (table["goals_minus_xg"].abs() > table["luck_band"]).to_numpy()
    ax.scatter(
        table["xg"],
        table["goals"],
        s=28,
        color=np.where(outside, GOAL_COLOUR, MISS_COLOUR),
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    gap = table["goals_minus_xg"]
    # Labels go to the right of their dot; labels closer than ``spacing`` goals in height
    # are pushed apart (a thin line links each moved label to its dot), so none overlap.
    spacing = top / 40
    for group in (gap.nlargest(label), gap.nsmallest(label)):
        placed: list[float] = []
        for player in table.loc[group.index].sort_values("goals").index:
            row = table.loc[player]
            text_y = float(row["goals"])
            while any(abs(text_y - other) < spacing for other in placed):
                text_y += spacing
            placed.append(text_y)
            ax.annotate(
                f"{player} ({row['goals']:.0f} vs {row['xg']:.1f})",
                (row["xg"], row["goals"]),
                xytext=(row["xg"] + top / 60, text_y),
                textcoords="data",
                va="center",
                arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.6},
                **{**_VALUE_LABEL, "fontsize": 11},  # larger: the names are the point here
            )
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Expected goals (sum of xG)")
    ax.set_ylabel("Goals scored")
    handles, _ = ax.get_legend_handles_labels()
    dot = {"marker": "o", "linestyle": "", "markeredgecolor": "white"}
    handles += [
        Line2D([], [], color=GOAL_COLOUR, label="beyond luck: outside their own band", **dot),
        Line2D([], [], color=MISS_COLOUR, label="within luck", **dot),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False)
    _tidy(ax, "both")
    if title:
        ax.set_title(title)
    return ax


def plot_split_half(
    halves: pd.DataFrame, axes: Sequence[Axes] | None = None, title: str | None = None
) -> Figure:
    """Is it a skill? One player per dot: a number in one half of their matches vs the other.

    Left: finishing (goals minus xG per shot). Right: chance quality (xG per shot). The
    correlation r is printed in each panel: near 0 = mostly luck, near 1 = a stable trait.

    Args:
        halves: Output of ``finishing.split_half``.
        axes: Two axes to draw on; a new figure is created if omitted.
        title: Optional figure title.

    Returns:
        The figure.
    """
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), layout="constrained")
    else:
        fig = axes[0].figure
    panels = [
        ("finishing", "Finishing: goals minus xG per shot"),
        ("xg_per_shot", "Chance quality: xG per shot"),
    ]
    for ax, (column, name) in zip(axes, panels, strict=True):
        a, b = halves[f"{column}_a"], halves[f"{column}_b"]
        r = float(np.corrcoef(a, b)[0, 1])
        ax.scatter(a, b, s=22, color=GOAL_COLOUR, alpha=0.6, edgecolors="white", linewidths=0.4)
        low, high = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
        ax.plot([low, high], [low, high], color=INK, linestyle="--", linewidth=1)
        ax.text(
            0.03,
            0.95,
            f"r = {r:.2f}  ({len(halves)} players)",
            transform=ax.transAxes,
            va="top",
            **_VALUE_LABEL,
        )
        ax.set_xlabel("First half of the matches")
        ax.set_ylabel("Second half of the matches")
        ax.set_title(name, loc="left")
        _tidy(ax, "both")
    if title:
        fig.suptitle(title)
    return fig
