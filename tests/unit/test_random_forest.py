import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from stockpred.models import random_forest


def test_fit_random_forest_uses_configured_features_and_settings(tmp_path, monkeypatch):
    config = tmp_path / "random_forest.json"
    params = {
        "n_estimators": 8,
        "max_depth": 2,
        "min_samples_leaf": 2,
        "max_samples": 0.5,
        "random_state": 42,
    }
    config.write_text(json.dumps(params))
    features = ["signal", "secondary"]
    monkeypatch.setattr(random_forest, "BEST_PARAMS_PATH", config)
    monkeypatch.setattr(random_forest, "settings", lambda: {"model_features": features})

    train = pd.DataFrame(
        {
            "secondary": [0, 1] * 20,
            "label": [0] * 20 + [1] * 20,
            "ticker": ["TEST"] * 40,
            "signal": [-1] * 20 + [1] * 20,
        }
    )
    model = random_forest.fit_random_forest(train)

    assert isinstance(model, RandomForestClassifier)
    assert all(model.get_params()[name] == value for name, value in params.items())
    assert model.feature_names_in_.tolist() == features
    assert model.classes_.tolist() == [0, 1]
    probabilities = model.predict_proba(train[features])
    assert probabilities.shape == (len(train), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert probabilities[0, 1] < probabilities[-1, 1]
