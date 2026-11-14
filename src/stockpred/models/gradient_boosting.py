
# Train Gradient Boosting model with the best parameters

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from stockpred.features.panel import settings


def fit_gradient_boosting(train: pd.DataFrame) -> GradientBoostingClassifier:
    features = settings()["model_features"]

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.01,
        max_depth=2,
        min_samples_leaf=50,
        random_state=42,
    )

    return model.fit(train[features], train["label"])
