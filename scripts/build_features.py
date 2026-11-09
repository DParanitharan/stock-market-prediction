"""Build the development model table (data/processed/features/dev/) and its audit.

Usage: python scripts/build_features.py
"""

import logging

from stockpred.pipeline.processed import build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
build_features()
