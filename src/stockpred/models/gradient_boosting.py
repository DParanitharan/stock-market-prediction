"""Histogram gradient boosting: the grid, a stage-by-stage search and a model for one setting."""

from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from stockpred.evaluation.walk_forward import Inputs
from stockpred.features.panel import settings
from stockpred.models.baselines import Model

TREE_COUNTS = range(10, 601, 10)
# Early stopping stays off: its default holds out a random 10% of rows, which leaks across dates.
GRID = [
    {
        "learning_rate": rate,
        "max_depth": depth,
        "min_samples_leaf": leaf,
        "early_stopping": False,
        "random_state": 42,
    }
    for rate, depth, leaf in product((0.01, 0.02, 0.05), (1, 2, 3), (1_000, 5_000))
]


def model(params: dict[str, Any]) -> Model:
    features = settings()["model_features"]
    hist = {key: value for key, value in params.items() if key != "final_max_iter"}

    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
        boost = HistGradientBoostingClassifier(**hist).fit(train[features], train["label"])
        return np.asarray(boost.predict_proba(scored[features])[:, 1], dtype=np.float64)

    return Model("gradient_boosting", fit_predict, True)


def final(params: dict[str, Any]) -> dict[str, Any]:
    return {**params, "max_iter": params["final_max_iter"]}


def scaled(count: int, rows: int, last_rows: int) -> int:
    """The last fold's best tree count grown with the training rows, rounded to 10."""
    return int(round(count * rows / last_rows, -1))


def last_best(scores: pd.DataFrame, candidate: int, fold: str) -> int:
    """The best tree count of one setting on one fold, from the search's score table."""
    last = scores[(scores["candidate"] == candidate) & (scores["fold"] == fold)]
    return int(last["max_iter"].to_numpy()[np.nanargmin(last["log_loss"].to_numpy())])


def search(data: Inputs) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit each setting once per fold with the most trees and score every tree count from the
    stages, so a count costs no extra fit. Pick the lowest mean validation log loss.

    The best count grows with training size, so the final fit on all development rows uses the
    last fold's best count scaled by the rows, rounded to 10 (`final_max_iter`)."""
    features = settings()["model_features"]
    splits = [
        (
            fold.name,
            data.table[data.table["date"].isin(fold.train)],
            data.table[data.table["date"].isin(fold.scored)],
        )
        for fold in data.folds
    ]
    rows = []
    for (candidate, params), (fold, train, scored) in product(enumerate(GRID), splits):
        boost = HistGradientBoostingClassifier(**params, max_iter=TREE_COUNTS[-1])
        stages = boost.fit(train[features], train["label"]).staged_predict_proba(scored[features])
        rows += [
            {
                "candidate": candidate,
                "fold": fold,
                "max_iter": count,
                "log_loss": log_loss(scored["label"], p[:, 1], labels=[0, 1]),
            }
            for count, p in enumerate(stages, start=1)
            if count in TREE_COUNTS
        ]
    scores = pd.DataFrame(rows)
    means = scores.groupby(["candidate", "max_iter"], as_index=False)["log_loss"].mean()
    best = means.iloc[int(np.nanargmin(means["log_loss"].to_numpy()))]
    candidate = int(best["candidate"])
    last_name, last_train, _ = splits[-1]
    trees = scaled(last_best(scores, candidate, last_name), len(data.table), len(last_train))
    return {**GRID[candidate], "max_iter": int(best["max_iter"]), "final_max_iter": trees}, scores
