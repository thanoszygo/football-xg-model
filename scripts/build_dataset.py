"""Build the shot table from StatsBomb Open Data.

Downloads only what is not cached yet (first run: ~1,500 matches; later runs: seconds).

Usage:
    uv run python scripts/build_dataset.py                        # the 2015/16 leagues
    uv run python scripts/build_dataset.py --dataset tournaments  # the outside test set
"""

import argparse
import logging

from football_xg.config import DATASETS
from football_xg.data import build_shot_table


def main() -> None:
    """Configure logging and build the shot table of the chosen dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="leagues")
    competitions, paths = DATASETS[parser.parse_args().dataset]
    # Logging is configured here, in the entry point, never inside the library (src/).
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_shot_table(competitions, paths)


if __name__ == "__main__":
    main()
