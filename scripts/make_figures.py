"""Make the figures shown in the README (saved to docs/figures/).

Needs both datasets built first (scripts/build_dataset.py and scripts/build_features.py, with
and without ``--dataset tournaments``).

Usage:
    uv run python scripts/make_figures.py
"""

import logging

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend choice)
import pandas as pd  # noqa: E402

from football_xg.config import PATHS, PITCH, TOURNAMENT_PATHS  # noqa: E402
from football_xg.data import load_model_table, load_shot_table  # noqa: E402
from football_xg.evaluation import calibration_table, train_test_frames  # noqa: E402
from football_xg.models import WITH_CONTEXT, add_model_columns, make_logistic_model  # noqa: E402
from football_xg.plots import plot_calibration, plot_freeze_frame  # noqa: E402

logger = logging.getLogger(__name__)


def same_distance_pair(
    shots: pd.DataFrame, low: float = 11.0, high: float = 13.0, central: float = 4.0
) -> pd.DataFrame:
    """The highest- and lowest-rated footed shots from the same central spot.

    Same distance band and at most ``central`` yards from the middle of the pitch, so the angle
    is about the same too: only the players around the ball differ. Shows in one picture why
    the freeze frame matters, as distance and angle alone would rate both shots the same.
    """
    spot = (
        shots["distance"].between(low, high)
        & (shots["y"] - PITCH.goal_centre_y).abs().le(central)
        & shots["body_part"].ne("Head")
    )
    band = shots[spot]
    return pd.concat([band.nlargest(1, "our_xg"), band.nsmallest(1, "our_xg")])


def main() -> None:
    """Fit the final model on the training matches, then draw and save the README figures."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)

    train, test = train_test_frames(add_model_columns(load_model_table()))
    model = make_logistic_model(WITH_CONTEXT).fit(train, train["is_goal"])
    test = test.assign(our_xg=model.predict_proba(test)[:, 1])

    raw = load_shot_table().set_index("id")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), layout="constrained")
    for ax, (_, shot) in zip(axes, same_distance_pair(test).iterrows(), strict=True):
        outcome = "goal" if shot["is_goal"] else "no goal"
        title = (
            f"{shot['distance']:.0f} yards out: our xG {shot['our_xg']:.2f} "
            f"(StatsBomb {shot['statsbomb_xg']:.2f}), {outcome}"
        )
        plot_freeze_frame(raw.loc[shot["id"]], ax=ax, title=title)
    # No figure title: the README caption says what the pair shows.
    fig.savefig(PATHS.figures_dir / "same_distance.png", dpi=110, bbox_inches="tight")

    cups = add_model_columns(load_model_table(TOURNAMENT_PATHS))
    tables = {
        "Our final model": calibration_table(cups["is_goal"], model.predict_proba(cups)[:, 1]),
        "StatsBomb xG": calibration_table(cups["is_goal"], cups["statsbomb_xg"]),
    }
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    plot_calibration(
        tables,
        highlight="Our final model",
        ax=ax,
        title=(
            f"Predicted vs real goals on {len(cups):,} shots it never saw\n"
            "(World Cups 2018 and 2022, Euros 2020 and 2024; grey = StatsBomb xG)"
        ),
    )
    fig.savefig(PATHS.figures_dir / "calibration_tournaments.png", dpi=110, bbox_inches="tight")
    logger.info("Saved figures to %s", PATHS.figures_dir)


if __name__ == "__main__":
    main()
