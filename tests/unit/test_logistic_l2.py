"""Tests for preprocessing, regularisation and prediction reuse."""

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from stockpred.data.splits import Fold
from stockpred.models import logistic_experiment as experiment
from stockpred.models.logistic_l2 import (
    LogisticFit,
    fit_l2,
    prepare_fold,
)


def test_validation_cannot_change_training_preparation() -> None:
    train = pd.DataFrame(
        {
            "vix": [10.0, 20.0, 30.0],
            "ret_2_5_rank": [-1.0, 0.0, 1.0],
            "volatility_rank": [0.2, 0.6, 0.9],
        }
    )

    features = list(train.columns)
    valid = train.iloc[:1].copy()

    first, _, terms = prepare_fold(train, valid, features)
    second, _, _ = prepare_fold(train, valid * 1000, features)

    pd.testing.assert_frame_equal(first, second)
    assert "vix_x_reversal" in terms

    baseline, _, baseline_terms = prepare_fold(train, valid, features, interactions=False)

    assert "vix_x_reversal" not in baseline.columns
    assert baseline_terms == features
    assert list(train.columns) == features


def test_stronger_l2_shrinks_coefficient() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=400)
    probability = 1 / (1 + np.exp(-2 * x))

    train = pd.DataFrame(
        {
            "x": x,
            "label": rng.binomial(1, probability),
        }
    )

    weak = fit_l2(train, ["x"], 0.001)
    strong = fit_l2(train, ["x"], 1.0)

    assert abs(strong.params["x"]) < abs(weak.params["x"])
    assert strong.predict(train).between(0, 1).all()


def test_selection_uses_log_loss_not_auc() -> None:
    tuning = pd.DataFrame(
        {
            "alpha": [0.01, 0.01, 0.1, 0.1],
            "log_loss": [0.70, 0.70, 0.69, 0.69],
            "roc_auc": [0.60, 0.60, 0.51, 0.51],
        }
    )

    selected, _ = experiment.select_alpha(tuning)

    assert selected == 0.1


def test_selected_predictions_are_not_refitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dates = pd.date_range("2013-01-01", periods=4)

    data = pd.DataFrame(
        {
            "date": np.repeat(dates, 4),
            "ticker": ["A", "B", "C", "D"] * 4,
            "label": [0, 1, 0, 1] * 4,
            "excess": [-0.02, 0.02, -0.01, 0.01] * 4,
            "x": [-1.0, 1.0, -0.5, 0.5] * 4,
        }
    )

    folds = [Fold("fold_1", dates[:2], dates[2:])]
    calls: list[float] = []

    class Model:
        exog_names = ["Intercept", "x"]

    class FakeFit:
        model = Model()
        params = pd.Series([0.0, 0.2])

        def __init__(self, alpha: float) -> None:
            self.alpha = alpha

        def predict(self, rows: pd.DataFrame) -> pd.Series:
            if self.alpha == 0.01:
                p = np.where(rows["x"] > 0, 0.7, 0.3)
                return pd.Series(p, index=rows.index)

            return pd.Series(0.5, index=rows.index)

    def fake_fit(
        train: pd.DataFrame,
        terms: list[str],
        alpha: float,
    ) -> LogisticFit:
        calls.append(alpha)
        return cast(LogisticFit, FakeFit(alpha))

    monkeypatch.setattr(experiment, "fit_l2", fake_fit)

    experiment.evaluate(
        data,
        folds,
        ["x"],
        tmp_path,
        interactions=False,
        alphas=(0.01, 0.1),
    )

    # Two candidates means two fits, with no extra selected-model fit.
    assert calls == [0.01, 0.1]

    saved = pd.read_csv(tmp_path / "validation_predictions.csv")

    assert (saved["alpha"] == 0.01).all()
    assert np.allclose(
        saved["probability"],
        [0.3, 0.7, 0.3, 0.7] * 2,
    )
