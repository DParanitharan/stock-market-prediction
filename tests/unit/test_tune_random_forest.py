import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn.metrics import log_loss

from stockpred.data import development, splits
from stockpred.features import panel
from stockpred.models import random_forest
from stockpred.utils import paths

TUNER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "tune_random_forest.py"


def test_tuning_saves_log_loss_winner_and_training_uses_settings(tmp_path, monkeypatch):
    dates = pd.date_range("2013-01-01", periods=3)
    table = pd.DataFrame(
        {
            "date": dates.repeat(4),
            "ticker": ["A", "B", "C", "D"] * 3,
            "label": [0, 0, 1, 1] * 3,
            "feature": [0.0, 0.1, 0.9, 1.0] * 3,
        }
    )
    data_dir = tmp_path / "data"
    features_file = data_dir / "processed/features/dev/features.parquet"
    features_file.parent.mkdir(parents=True)
    table.to_parquet(features_file)
    calendar_file = tmp_path / "sessions.parquet"
    pd.DataFrame({"session": dates}).to_parquet(calendar_file)
    folds = [
        SimpleNamespace(name="first", train=dates[:1], scored=dates[1:2]),
        SimpleNamespace(name="second", train=dates[:2], scored=dates[2:]),
    ]
    config = tmp_path / "random_forest.json"
    monkeypatch.setattr(random_forest, "BEST_PARAMS_PATH", config)
    monkeypatch.setattr(random_forest, "settings", lambda: {"model_features": ["feature"]})
    monkeypatch.setattr(panel, "settings", random_forest.settings)
    monkeypatch.setattr(paths, "DATA_DIR", data_dir)
    monkeypatch.setattr(development, "interim", lambda *_: calendar_file)
    monkeypatch.setattr(splits, "make_folds", lambda _: folds)

    # The 2,000-row candidate has better AUC but the 5,000-row candidate has lower log loss.
    def fake_forest(**params):
        probabilities = {
            (4, 2000): [0.49, 0.49, 0.51, 0.51],
            (4, 5000): [0.01, 0.51, 0.49, 0.99],
        }
        positive = np.array(
            probabilities.get((params["max_depth"], params["min_samples_leaf"]), [0.5] * 4)
        )
        return Mock(predict_proba=Mock(return_value=np.column_stack((1 - positive, positive))))

    monkeypatch.setattr(ensemble, "RandomForestClassifier", fake_forest)

    runpy.run_path(str(TUNER_PATH), run_name="__main__")

    output = tmp_path / "artifacts" / "random_forest"
    scores = pd.read_csv(output / "tuning_results.csv")
    assert len(scores) == 60
    assert set(scores["max_depth"]) == {2, 4, 6, 8, 10}
    assert set(scores["min_samples_leaf"]) == {500, 1_000, 2_000, 5_000, 10_000, 20_000}
    mean_scores = scores.groupby("candidate")[["roc_auc", "log_loss"]].mean()
    auc_winner = scores[scores["candidate"] == mean_scores["roc_auc"].idxmax()]
    winner = scores[scores["candidate"] == mean_scores["log_loss"].idxmin()]
    assert (auc_winner["min_samples_leaf"] == 2_000).all()
    assert (winner["min_samples_leaf"] == 5_000).all()
    predictions = pd.read_parquet(output / "validation_predictions.parquet")
    assert not predictions.duplicated(["fold", "date", "ticker"]).any()
    keys = ["date", "ticker", "label"]
    for fold in folds:
        rows = predictions[predictions["fold"] == fold.name]
        expected = table[table["date"].isin(fold.scored)][keys]
        pd.testing.assert_frame_equal(
            rows[keys].reset_index(drop=True), expected.reset_index(drop=True)
        )
        loss = log_loss(rows["label"], rows["probability"])
        assert loss == pytest.approx(winner.loc[winner["fold"] == fold.name, "log_loss"].item())

    params = json.loads(config.read_text())
    assert params["max_depth"] == 4
    assert params["min_samples_leaf"] == 5_000
    assert params["max_samples"] == 0.2
    assert params["n_estimators"] == 300
    trained = random_forest.fit_random_forest(pd.concat([table] * 10, ignore_index=True))
    assert all(trained.get_params()[name] == value for name, value in params.items())
