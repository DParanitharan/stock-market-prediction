"""Run logistic L2 with the predefined VIX interactions."""

from stockpred.models.logistic_experiment import run

if __name__ == "__main__":
    run(interactions=True)
