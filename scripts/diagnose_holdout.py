"""Write the diagnosis tables and figures that explain the final test to reports/.

Usage: python scripts/diagnose_holdout.py
"""

from stockpred.evaluation.diagnosis import run


def main() -> None:
    loadings = run()["factor_loadings"]
    print(loadings[["alpha_annual", "alpha_t"]].to_string())


if __name__ == "__main__":
    main()
