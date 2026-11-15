"""Run baseline 6: logistic L2 without VIX interactions."""

from stockpred.models.logistic_experiment import run

if __name__ == "__main__":
    run(interactions=False)
