import numpy as np
import pandas as pd
import pytest

from stockpred.models import random_forest


def test_model_uses_configured_features_and_returns_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(random_forest, "settings", lambda: {"model_features": ["signal", "other"]})
    params = {"n_estimators": 8, "max_depth": 2, "min_samples_leaf": 2, "random_state": 42}
    train = pd.DataFrame(
        {
            "other": [0.0, 1.0] * 20,
            "label": [0.0] * 20 + [1.0] * 20,
            "signal": [-1.0] * 20 + [1.0] * 20,
        }
    )
    scored = pd.DataFrame({"signal": [-1.0, 1.0], "other": [0.0, 0.0], "unused": [9.0, -9.0]})

    model = random_forest.model(params)
    first = model.fit_predict(train, scored)

    assert model.name == "random_forest"
    assert model.probabilistic
    assert first.shape == (2,)
    assert ((first >= 0) & (first <= 1)).all()
    assert first[0] < first[1]
    np.testing.assert_array_equal(first, model.fit_predict(train, scored))


def test_grid_crosses_depth_and_leaf_with_fixed_settings() -> None:
    pairs = {(p["max_depth"], p["min_samples_leaf"]) for p in random_forest.GRID}

    assert len(random_forest.GRID) == len(pairs) == 30
    assert all(p["n_estimators"] == 300 and p["max_samples"] == 0.2 for p in random_forest.GRID)
