# scripts/

Thin command-line entry points: each parses arguments and calls `src/stockpred/`. No logic lives here.

- `score_baselines.py` - Scores the five fixed-rule baselines on development folds 1-3 and saves prediction snapshots and validation audits.
- `tune.py MODEL` - Tunes one model (`logistic_l2`, `logistic_l2_plain` without the two VIX interactions, `random_forest`, `gradient_boosting` or `mlp`) on development folds 1-3 by mean validation log loss and saves the chosen settings in its validation audit. Gradient boosting reads every tree count from one fit per setting and fold and saves the tree count for the final fit; the MLP scores the average of five seeds after every epoch; logistic regression also writes each fold's coefficients to `reports/tables/`.
- `build_ensembles.py` - Combines the saved validation predictions of the four tuned models: an equal-weight average, and a stack with non-negative weights learned only from earlier validation years. Run the four tuners first.
- `evaluate_holdout.py` - The final test, run once with the rules in the root README. It refits every model with its saved settings, scores 2016-2017 and the 2017 retrain, and writes the Tier 1 and Tier 2 results to `reports/`.
