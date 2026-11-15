"""Train the random forest with the selected configuration."""

import json

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from stockpred.features.panel import settings
from stockpred.utils.paths import CONFIG_DIR

BEST_PARAMS_PATH = CONFIG_DIR / "random_forest.json"


def fit_random_forest(train: pd.DataFrame) -> RandomForestClassifier:
    features = settings()["model_features"]
    params = json.loads(BEST_PARAMS_PATH.read_text())
    forest = RandomForestClassifier(**params, n_jobs=-1)
    return forest.fit(train[features], train["label"])
