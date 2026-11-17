"""Random forest: the tuning grid and a model for any one setting."""

from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from stockpred.features.panel import settings
from stockpred.models.baselines import Model

FIXED = {"n_estimators": 300, "max_samples": 0.2, "max_features": "sqrt", "random_state": 42}
GRID = [
    {**FIXED, "max_depth": depth, "min_samples_leaf": leaf}
    for depth, leaf in product((2, 4, 6, 8, 10), (500, 1_000, 2_000, 5_000, 10_000, 20_000))
]


def model(params: dict[str, Any]) -> Model:
    features = settings()["model_features"]

    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
        forest = RandomForestClassifier(**params, n_jobs=-1).fit(train[features], train["label"])
        return np.asarray(forest.predict_proba(scored[features])[:, 1], dtype=np.float64)

    return Model("random_forest", fit_predict, True)
