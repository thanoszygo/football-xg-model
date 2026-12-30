"""Build the model table (cleaned open-play shots with all features).

Also builds the notebook-05 features (shooter's view, key-pass detail) and the notebook-06
features (build-up, game state, weak foot, team form) as separate tables, joined on by shot
id, so the notebook-03 model table stays as notebook 03 describes it.

Needs the shot table first (scripts/build_dataset.py). The key-pass table is built from the
cached match events on the first run (~1 minute) and reused afterwards.

Usage:
    uv run python scripts/build_features.py                        # the 2015/16 leagues
    uv run python scripts/build_features.py --dataset tournaments  # the outside test set
"""

import argparse
import logging

from football_xg.cleaning import clean_shots
from football_xg.config import DATASETS
from football_xg.context import (
    collect_event_context,
    context_features,
    dominant_foot,
    team_history,
    team_matches,
)
from football_xg.data import (
    build_key_pass_table,
    load_key_pass_table,
    load_shot_table,
    save_context_features,
    save_extra_features,
    save_feature_table,
)
from football_xg.features import build_feature_table, extra_features


def main() -> None:
    """Configure logging, then build and save the feature tables of the chosen dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="leagues")
    competitions, paths = DATASETS[parser.parse_args().dataset]
    # Logging is configured here, in the entry point, never inside the library (src/).
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    shots = load_shot_table(paths)
    key_passes = (
        load_key_pass_table(paths)
        if paths.key_passes_path.exists()
        else build_key_pass_table(competitions, paths)
    )
    save_feature_table(build_feature_table(shots, key_passes), paths)
    open_play = clean_shots(shots)
    save_extra_features(extra_features(open_play, key_passes), paths)
    event_context, foot_counts = collect_event_context(competitions, paths)
    history = team_history(team_matches(shots))
    save_context_features(
        context_features(open_play, event_context, dominant_foot(foot_counts), history), paths
    )


if __name__ == "__main__":
    main()
