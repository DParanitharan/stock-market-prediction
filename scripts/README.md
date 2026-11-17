# scripts/

Thin command-line entry points: each parses arguments and calls `src/stockpred/`. No logic lives here.

- `score_baselines.py` - Scores the five fixed-rule baselines on development folds 1-3 and saves prediction snapshots and validation audits.
- `tune_random_forest.py` - Tunes the random forest on development folds 1-3 by mean validation log loss and saves the chosen settings in its validation audit.
