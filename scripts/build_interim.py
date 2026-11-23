"""Build the interim tables from the raw snapshots named in configs/data.yaml.

Usage: python scripts/build_interim.py [SOURCE ...]
"""

import argparse
import logging

from stockpred.data.snapshot import snapshot_label
from stockpred.pipeline.interim import STEPS, build_interim
from stockpred.utils.paths import AUDIT_DIR, DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", nargs="*", choices=list(STEPS), default=None, help="default: all"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    labels = {source: snapshot_label(source, DATA_DIR) for source in STEPS}
    for source in args.sources or STEPS:
        build_interim(source, labels, DATA_DIR, AUDIT_DIR)


if __name__ == "__main__":
    main()
