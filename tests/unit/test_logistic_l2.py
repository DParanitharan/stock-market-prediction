"""Tests for preprocessing, regularisation and the shared model interface."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from stockpred.data.splits import Fold
from stockpred.models import logistic_l2
from stockpred.models.logistic_l2 import fit_l2, prepare_fold

FEATURES = ["vix", "ret_2_5_rank", "volatility_rank"]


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


def test_non_finite_coefficients_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real inputs cannot reach this check (statsmodels refuses inf and NaN first), so the solver
    # is replaced by one that diverged.
    diverged = SimpleNamespace(params=pd.Series([np.nan, 0.0]))
    monkeypatch.setattr(sm.GLM, "fit_regularized", lambda *args, **kwargs: diverged)
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "label": [0.0, 1.0, 0.0, 1.0]})

    with pytest.raises(RuntimeError, match="Non-finite"):
        fit_l2(train, ["x"], 0.1)


def sample() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(400, 3)), columns=FEATURES)
    rows["label"] = (rows["ret_2_5_rank"] + rng.normal(size=400) > 0).astype(float)
    rows["date"] = np.repeat(pd.date_range("2013-01-01", periods=4), 100)
    return rows


@pytest.mark.parametrize(
    ("interactions", "name"), [(True, "logistic_l2"), (False, "logistic_l2_plain")]
)
def test_model_returns_probabilities_from_training_fit(
    monkeypatch: pytest.MonkeyPatch, interactions: bool, name: str
) -> None:
    monkeypatch.setattr(logistic_l2, "settings", lambda: {"model_features": FEATURES})
    rows = sample()
    model = logistic_l2.model({"alpha": 0.01, "interactions": interactions})

    scores = model.fit_predict(rows.iloc[:300], rows.iloc[300:])

    assert model.name == name
    assert model.probabilistic
    assert scores.shape == (100,)
    assert ((scores > 0) & (scores < 1)).all()
    assert np.corrcoef(scores, rows["ret_2_5_rank"].iloc[300:])[0, 1] > 0.5
    np.testing.assert_allclose(model.fit_predict(rows.iloc[:300], rows.iloc[300:310]), scores[:10])


def test_grid_covers_every_alpha_once() -> None:
    assert [p["alpha"] for p in logistic_l2.grid(True)] == list(logistic_l2.ALPHAS)
    assert all(not p["interactions"] for p in logistic_l2.grid(False))


def test_coefficients_one_row_per_term_and_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logistic_l2, "settings", lambda: {"model_features": FEATURES})
    rows = sample()
    dates = pd.DatetimeIndex(rows["date"].unique())
    folds = [Fold("fold_1", dates[:2], dates[2:3]), Fold("fold_2", dates[:3], dates[3:])]

    table = logistic_l2.coefficients({"alpha": 0.01, "interactions": True}, rows, folds)

    assert table["fold"].value_counts().to_dict() == {"fold_1": 6, "fold_2": 6}
    assert table["term"].iloc[0] == "Intercept"
