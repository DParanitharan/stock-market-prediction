"""Build the interim tables from the raw snapshots named in configs/data.yaml.

Usage: python scripts/build_interim.py [SOURCE ...]
"""

import argparse
import logging

import yaml

from stockpred.pipeline.interim import STEPS, build_interim
from stockpred.utils.paths import AUDIT_DIR, CONFIG_DIR, DATA_DIR

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("sources", nargs="*", choices=list(STEPS), default=None, help="default: all")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
labels = yaml.safe_load((CONFIG_DIR / "data.yaml").read_text())
for source in args.sources or STEPS:
    build_interim(source, labels, DATA_DIR, AUDIT_DIR)
