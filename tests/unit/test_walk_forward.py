import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from stockpred.data.splits import Fold
from stockpred.evaluation import walk_forward
from stockpred.evaluation.walk_forward import Inputs, score_folds, selected, tune
from stockpred.models import Model
from stockpred.models.baselines import intercept_only, momentum


def sample_data() -> tuple[pd.DataFrame, Fold]:
    train_date = pd.Timestamp("2012-01-03")
    scored_date = pd.Timestamp("2013-01-02")

    table = pd.DataFrame(
        {
            "date": [train_date, train_date, scored_date, scored_date],
            "ticker": ["A", "B", "A", "B"],
            "label": [0, 1, 1, 0],
            "excess": [-0.01, 0.01, 0.02, -0.02],
            "excess_21_250": [-0.1, 0.2, 0.0, 0.1],
        }
    )

    fold = Fold(
        "fold_1",
        pd.DatetimeIndex([train_date]),
        pd.DatetimeIndex([scored_date]),
    )
    return table, fold


def constant(params: dict[str, Any]) -> Model:
    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
        return np.full(len(scored), params["p"], dtype=np.float64)

    return Model("constant", fit_predict, True)


def test_score_folds_columns_and_dates() -> None:
    table, fold = sample_data()
    model = Model("momentum", momentum, False)

    result = score_folds(model, table, [fold])

    assert result.columns.tolist() == [
        "date",
        "ticker",
        "fold",
        "score",
        "prediction",
    ]
    assert len(result) == 2
    assert result["date"].eq(pd.Timestamp("2013-01-02")).all()
    assert result["fold"].eq("fold_1").all()
    assert not result["date"].isin(fold.train).any()

    np.testing.assert_array_equal(result["score"].to_numpy(), [0.0, 0.1])


def test_rule_threshold() -> None:
    table, fold = sample_data()
    model = Model("momentum", momentum, False)

    result = score_folds(model, table, [fold])

    np.testing.assert_array_equal(result["prediction"].to_numpy(), [0, 1])


def test_probability_threshold() -> None:
    table, fold = sample_data()
    model = Model("intercept_only", intercept_only, True)

    result = score_folds(model, table, [fold])

    np.testing.assert_array_equal(result["score"].to_numpy(), [0.5, 0.5])
    np.testing.assert_array_equal(result["prediction"].to_numpy(), [1, 1])


def test_score_folds_deterministic() -> None:
    table, fold = sample_data()
    model = Model("momentum", momentum, False)

    first = score_folds(model, table, [fold])
    second = score_folds(model, table, [fold])

    pd.testing.assert_frame_equal(first, second)


def test_reject_wrong_score_shape() -> None:
    table, fold = sample_data()

    def wrong_scores(train: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(scored) + 1)

    model = Model("wrong", wrong_scores, False)

    with pytest.raises(ValueError, match="returned scores of shape"):
        score_folds(model, table, [fold])


def test_tune_picks_lowest_log_loss_and_first_on_ties() -> None:
    table, fold = sample_data()
    data = Inputs(table, [fold], pd.Timestamp("2016-01-04"))

    best, scores = tune(
        constant, [{"p": 0.9}, {"p": 0.5, "tag": "a"}, {"p": 0.5, "tag": "b"}], data
    )

    assert best == {"p": 0.5, "tag": "a"}
    assert scores["candidate"].tolist() == [0, 1, 2]


def test_save_writes_settings_that_selected_reads_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    table, fold = sample_data()
    features = tmp_path / "data" / "processed" / "features" / "dev"
    features.mkdir(parents=True)
    (features / "manifest.json").write_text("{}")
    monkeypatch.setattr(walk_forward, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(walk_forward, "FEATURES", features)
    monkeypatch.setattr(walk_forward, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(walk_forward, "AUDIT_DIR", tmp_path / "audits")

    walk_forward.save(
        constant({"p": 0.5}), Inputs(table, [fold], pd.Timestamp("2016-01-04")), {"p": 0.5}
    )

    audit = json.loads((tmp_path / "audits" / "validation_constant.json").read_text())
    assert audit["per_fold"][0]["rows"] == 2
    assert (tmp_path / "artifacts" / "predictions" / "constant" / "predictions.parquet").exists()
    assert selected("constant") == {"p": 0.5}


def test_score_folds_hides_the_outcome_from_the_model() -> None:
    table, fold = sample_data()
    seen: list[str] = []

    def peeking(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
        seen.extend(scored.columns)
        return np.zeros(len(scored))

    score_folds(Model("peeking", peeking, False), table, [fold])

    assert "label" not in seen and "excess" not in seen
    assert "excess_21_250" in seen
