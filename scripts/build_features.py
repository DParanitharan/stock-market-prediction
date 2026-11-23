"""Build the development model table (data/processed/features/dev/) and its audit.

Usage: python scripts/build_features.py
"""

import logging

from stockpred.pipeline.processed import build_features


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_features()


if __name__ == "__main__":
    main()
