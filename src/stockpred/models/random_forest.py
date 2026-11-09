# Train random forest model with the best parameters

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from stockpred.features.panel import settings


def fit_random_forest(train: pd.DataFrame) -> RandomForestClassifier:
    features = settings()["model_features"]
    forest = RandomForestClassifier(
        n_estimators=64,
        max_depth=6,
        min_samples_leaf=50,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    return forest.fit(train[features], train["label"])
