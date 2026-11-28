"""Tune one model on development folds 1-3.

Usage: python scripts/tune.py MODEL
"""

import argparse

from stockpred.evaluation.walk_forward import load
from stockpred.pipeline.tuning import TUNERS, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(TUNERS))
    args = parser.parse_args()
    print(f"{args.model} selected: {run(args.model, load())}")


if __name__ == "__main__":
    main()
