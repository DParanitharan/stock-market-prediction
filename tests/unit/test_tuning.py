from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from stockpred.data.splits import Fold
from stockpred.evaluation import walk_forward
from stockpred.evaluation.walk_forward import Inputs
from stockpred.models import Model, logistic_l2
from stockpred.pipeline import tuning

FEATURES = ["vix", "ret_2_5_rank", "volatility_rank"]


def sample() -> Inputs:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2013-01-01", periods=4)
    table = pd.DataFrame(rng.normal(size=(400, 3)), columns=FEATURES)
    table["date"] = np.repeat(dates, 100)
    table["ticker"] = np.tile([f"t{i}" for i in range(100)], 4)
    table["label"] = (table["ret_2_5_rank"] + rng.normal(size=400) > 0).astype(float)
    table["excess"] = table["ret_2_5_rank"] + rng.normal(size=400)
    folds = [Fold("fold_1", dates[:2], dates[2:3]), Fold("fold_2", dates[:3], dates[3:])]
    return Inputs(table, folds, pd.Timestamp("2016-01-04"))


@pytest.fixture
def outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    features = tmp_path / "data" / "processed" / "features" / "dev"
    features.mkdir(parents=True)
    (features / "manifest.json").write_text("{}")
    monkeypatch.setattr(walk_forward, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(walk_forward, "FEATURES", features)
    monkeypatch.setattr(walk_forward, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(walk_forward, "AUDIT_DIR", tmp_path / "audits")
    monkeypatch.setattr(tuning, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(tuning, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(logistic_l2, "settings", lambda: {"model_features": FEATURES})
    return tmp_path


def test_run_saves_the_choice_its_tuning_table_and_the_coefficients(outputs: Path) -> None:
    best = tuning.run("logistic_l2_plain", sample())

    assert best == walk_forward.selected("logistic_l2_plain")
    tuned = pd.read_csv(outputs / "artifacts" / "logistic_l2_plain" / "tuning_results.csv")
    assert len(tuned) == 2 * len(logistic_l2.ALPHAS) and "alpha" in tuned
    coefficients = pd.read_csv(outputs / "logistic_l2_plain_coefficients.csv")
    assert set(coefficients["fold"]) == {"fold_1", "fold_2"}


def test_run_uses_the_model_search_when_it_has_one(
    monkeypatch: pytest.MonkeyPatch, outputs: Path
) -> None:
    def constant(params: dict[str, Any]) -> Model:
        def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
            return np.full(len(scored), params["p"], dtype=np.float64)

        return Model("constant", fit_predict, True)

    def search(data: Inputs) -> tuple[dict[str, Any], pd.DataFrame]:
        return {"p": 0.5}, pd.DataFrame({"candidate": [0], "log_loss": [0.69]})

    monkeypatch.setitem(tuning.TUNERS, "constant", tuning.Tuner(constant, [{"p": 0.9}], search))

    assert tuning.run("constant", sample()) == {"p": 0.5}
    assert (outputs / "artifacts" / "constant" / "tuning_results.csv").exists()
    assert not (outputs / "constant_coefficients.csv").exists()
