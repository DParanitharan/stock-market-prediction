"""Download the raw data sources.

Usage: python scripts/download_data.py [SOURCE ...] [--force]
"""

import argparse
import logging
from pathlib import Path

from stockpred.data.download import SOURCES
from stockpred.utils.paths import DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", nargs="*", choices=list(SOURCES), default=None, help="default: all"
    )
    parser.add_argument("--force", action="store_true", help="redo snapshots that already exist")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # A failure stops the run; rerunning is cheap because finished snapshots are skipped.
    for name in args.sources or SOURCES:
        SOURCES[name](args.data_dir, args.force)


if __name__ == "__main__":
    main()
