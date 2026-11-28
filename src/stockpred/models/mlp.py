"""Multilayer perceptron, searched epoch by epoch over its grid. `model` builds one setting."""

from collections.abc import Iterator
from itertools import islice, product
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from stockpred.data.splits import Fold
from stockpred.evaluation.walk_forward import Inputs
from stockpred.features.panel import settings
from stockpred.models import Model

SEEDS = range(5)
EPOCHS = 40
# Early stopping is off because it holds out random rows, which leaks across dates. sklearn divides
# the L2 penalty (alpha) by the batch size at every step, so the batch size stays fixed.
FIXED = {"learning_rate_init": 3e-4, "batch_size": 1024, "early_stopping": False}
GRID = [
    {**FIXED, "hidden_layer_sizes": hidden, "alpha": alpha}
    for hidden, alpha in product(((32,), (32, 16), (32, 16, 8)), (0.3, 1.0, 3.0))
]

Array = NDArray[np.float64]


def scaled(train: pd.DataFrame, scored: pd.DataFrame) -> tuple[Array, Array, Array]:
    features = settings()["model_features"]
    scaler = StandardScaler().fit(train[features])
    return (
        scaler.transform(train[features]),
        train["label"].to_numpy(),
        scaler.transform(scored[features]),
    )


def training(params: dict[str, Any], x: Array, y: Array, seed: int) -> Iterator[Any]:
    """Yield the network after each epoch. `partial_fit` keeps Adam's state between epochs, and a
    RandomState object (not an int) makes each epoch shuffle the rows differently."""
    net = MLPClassifier(**params, random_state=np.random.RandomState(seed))
    while True:
        yield net.partial_fit(x, y, classes=[0.0, 1.0])


def model(params: dict[str, Any]) -> Model:
    net = {key: value for key, value in params.items() if key != "epochs"}

    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> Array:
        x, y, scored_x = scaled(train, scored)
        fitted = (
            next(islice(training(net, x, y, seed), params["epochs"] - 1, None)) for seed in SEEDS
        )
        return np.asarray(sum(f.predict_proba(scored_x)[:, 1] for f in fitted) / len(SEEDS))

    return Model("mlp", fit_predict, True)


def fold_inputs(data: Inputs, fold: Fold) -> tuple[str, Array, Array, Array, Array]:
    train, scored = (data.table[data.table["date"].isin(d)] for d in (fold.train, fold.scored))
    return fold.name, *scaled(train, scored), scored["label"].to_numpy()


def search(data: Inputs) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train each setting's seeds once per fold for the most epochs and score the seed average
    after every epoch, so an epoch count costs no extra fit. Pick the lowest mean log loss."""
    splits = [fold_inputs(data, fold) for fold in data.folds]
    rows = []
    for (candidate, params), (fold, x, y, scored_x, scored_y) in product(enumerate(GRID), splits):
        total = np.zeros((EPOCHS, len(scored_y)))
        train_loss = np.zeros(EPOCHS)
        for seed in SEEDS:
            for epoch, net in enumerate(islice(training(params, x, y, seed), EPOCHS)):
                total[epoch] += net.predict_proba(scored_x)[:, 1]
                train_loss[epoch] += net.loss_ / len(SEEDS)
        rows += [
            {
                "candidate": candidate,
                "fold": fold,
                "epochs": epoch + 1,
                "train_loss": train_loss[epoch],
                "log_loss": log_loss(scored_y, total[epoch] / len(SEEDS), labels=[0, 1]),
            }
            for epoch in range(EPOCHS)
        ]
    scores = pd.DataFrame(rows)
    means = scores.groupby(["candidate", "epochs"], as_index=False)["log_loss"].mean()
    best = means.iloc[int(np.nanargmin(means["log_loss"].to_numpy()))]
    return {**GRID[int(best["candidate"])], "epochs": int(best["epochs"])}, scores
