"""Unit tests for the Gradient Boosting classifier."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from stockpred.features.panel import settings
from stockpred.models.gradient_boosting import fit_gradient_boosting
from stockpred.models.gradient_boosting_config import BEST_PARAMS


def test_gradient_boosting_training():
    """Check that the model trains and returns valid probabilities."""

    features = settings()["model_features"]
    rng = np.random.default_rng(42)

    # Create a small synthetic dataset
    train = pd.DataFrame(
        rng.normal(size=(2500, len(features))),
        columns=features,
    )
    train["label"] = rng.integers(0, 2, size=len(train))

    # Train the model
    model = fit_gradient_boosting(train)

    assert isinstance(model, HistGradientBoostingClassifier)
    assert model.n_iter_ == BEST_PARAMS["max_iter"]

    # Check predicted probabilities
    probabilities = model.predict_proba(train[features])

    assert probabilities.shape == (2500, 2)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_gradient_boosting_configuration():
    """Check that the selected hyperparameters are used."""

    assert BEST_PARAMS["learning_rate"] == 0.02
    assert BEST_PARAMS["max_iter"] == 140
    assert BEST_PARAMS["max_depth"] == 2
    assert BEST_PARAMS["min_samples_leaf"] == 1000
    assert BEST_PARAMS["early_stopping"] is False
