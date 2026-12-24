"""Build the shot table from StatsBomb Open Data.

Downloads only what is not cached yet (first run: ~1,500 matches; later runs: seconds).

Usage:
    uv run python scripts/build_dataset.py
"""

import logging

from football_xg.data import build_shot_table


def main() -> None:
    """Configure logging and build the shot table for all configured competitions."""
    # Logging is configured here, in the entry point, never inside the library (src/).
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_shot_table()


if __name__ == "__main__":
    main()
