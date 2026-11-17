import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from stockpred.data.splits import Fold
from stockpred.evaluation.walk_forward import Inputs
from stockpred.models import mlp

FEATURES = ["signal", "noise"]
SMALL = {"hidden_layer_sizes": (8,), "alpha": 1e-4, "learning_rate_init": 1e-2, "batch_size": 64}


@pytest.fixture(autouse=True)
def small_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlp, "settings", lambda: {"model_features": FEATURES})
    monkeypatch.setattr(mlp, "SEEDS", range(2))


def sample() -> tuple[pd.DataFrame, list[Fold]]:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(1200, 2)), columns=FEATURES)
    rows["label"] = (rows["signal"] + 0.3 * rng.normal(size=1200) > 0).astype(float)
    rows["date"] = np.repeat(pd.date_range("2013-01-01", periods=4), 300)
    dates = pd.DatetimeIndex(rows["date"].unique())
    return rows, [Fold("fold_1", dates[:2], dates[2:3]), Fold("fold_2", dates[:3], dates[3:])]


def test_model_learns_repeats_and_ignores_the_scored_rows() -> None:
    rows, _ = sample()
    train, scored = rows.iloc[:900], rows.iloc[900:].assign(unused=1.0)
    model = mlp.model({**SMALL, "epochs": 5})

    scores = model.fit_predict(train, scored)

    assert (model.name, model.probabilistic) == ("mlp", True)
    assert scores.shape == (300,)
    assert ((scores > 0) & (scores < 1)).all()
    assert roc_auc_score(scored["label"], scores) > 0.9
    np.testing.assert_array_equal(model.fit_predict(train, scored), scores)
    np.testing.assert_array_equal(model.fit_predict(train, scored.iloc[:10]), scores[:10])


def test_model_averages_its_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    rows, _ = sample()
    train, scored = rows.iloc[:900], rows.iloc[900:]
    model = mlp.model({**SMALL, "epochs": 3})
    both = model.fit_predict(train, scored)

    singles = []
    for seed in (0, 1):
        monkeypatch.setattr(mlp, "SEEDS", range(seed, seed + 1))
        singles.append(model.fit_predict(train, scored))

    np.testing.assert_allclose(both, (singles[0] + singles[1]) / 2)


def test_search_epoch_scores_match_a_fresh_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlp, "EPOCHS", 4)
    grid = [SMALL, {**SMALL, "alpha": 1.0}]
    monkeypatch.setattr(mlp, "GRID", grid)
    rows, folds = sample()

    best, scores = mlp.search(Inputs(rows, folds, pd.Timestamp("2016-01-04")))

    assert len(scores) == 2 * 2 * 4
    assert best["epochs"] in range(1, 5)
    assert {k: best[k] for k in SMALL} in grid
    train, scored = (rows[rows["date"].isin(d)] for d in (folds[1].train, folds[1].scored))
    fresh = mlp.model({**grid[0], "epochs": 3}).fit_predict(train, scored)
    staged = scores.query("candidate == 0 and fold == 'fold_2' and epochs == 3")["log_loss"]
    assert log_loss(scored["label"], fresh) == pytest.approx(staged.item())


def test_grid_keeps_early_stopping_off_and_the_batch_fixed() -> None:
    assert len(mlp.GRID) == 9
    assert all(p["early_stopping"] is False and p["batch_size"] == 1024 for p in mlp.GRID)
