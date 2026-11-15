"""Train histogram-based Gradient Boosting."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from stockpred.features.panel import settings
from stockpred.models.gradient_boosting_config import BEST_PARAMS


def fit_gradient_boosting(train: pd.DataFrame) -> HistGradientBoostingClassifier:
    features = settings()["model_features"]

    model = HistGradientBoostingClassifier(**BEST_PARAMS)

    return model.fit(train[features], train["label"])
