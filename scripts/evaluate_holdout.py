"""Run the one-time final evaluation on the test period, with the rules in the README.

Usage: python scripts/evaluate_holdout.py
"""

from stockpred.evaluation.holdout import HEADLINE, run


def main() -> None:
    for name, result in run().items():
        print(f"\n{name}: Tier 1 passed = {result.counts['tier_1_passed']}")
        print(result.verdict.to_string(index=False))
        rows = result.strategy[
            result.strategy["portfolio"].isin([HEADLINE, "spy_held", "universe"])
        ]
        print(
            rows[["portfolio", "cost_bps", "annual_return", "sharpe", "max_drawdown"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
