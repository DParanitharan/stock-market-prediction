import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from stockpred.data.splits import Fold
from stockpred.evaluation.walk_forward import Inputs
from stockpred.models import gradient_boosting

FEATURES = ["signal", "noise"]
SMALL = {"learning_rate": 0.1, "max_depth": 2, "min_samples_leaf": 20}


def sample() -> tuple[pd.DataFrame, list[Fold]]:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(1200, 2)), columns=FEATURES)
    rows["label"] = (rows["signal"] + rng.normal(size=1200) > 0).astype(float)
    rows["date"] = np.repeat(pd.date_range("2013-01-01", periods=4), 300)
    dates = pd.DatetimeIndex(rows["date"].unique())
    return rows, [Fold("fold_1", dates[:2], dates[2:3]), Fold("fold_2", dates[:3], dates[3:])]


def test_model_returns_probabilities_from_configured_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gradient_boosting, "settings", lambda: {"model_features": FEATURES})
    rows, _ = sample()
    model = gradient_boosting.model({**SMALL, "max_iter": 20, "early_stopping": False})

    scores = model.fit_predict(rows.iloc[:900], rows.iloc[900:].assign(unused=1.0))

    assert model.name == "gradient_boosting"
    assert model.probabilistic
    assert scores.shape == (300,)
    assert ((scores > 0) & (scores < 1)).all()
    assert np.corrcoef(scores, rows["signal"].iloc[900:])[0, 1] > 0.5


def test_search_stage_scores_match_a_fresh_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gradient_boosting, "settings", lambda: {"model_features": FEATURES})
    monkeypatch.setattr(gradient_boosting, "TREE_COUNTS", range(2, 11, 2))
    fixed = {"early_stopping": False, "random_state": 0}
    grid = [{**SMALL, **fixed}, {**SMALL, **fixed, "max_depth": 1}]
    monkeypatch.setattr(gradient_boosting, "GRID", grid)
    rows, folds = sample()

    best, scores = gradient_boosting.search(Inputs(rows, folds, pd.Timestamp("2016-01-04")))

    assert len(scores) == 2 * 2 * 5
    assert best["max_iter"] in range(2, 11, 2)
    fold = folds[1]
    train, scored = rows[rows["date"].isin(fold.train)], rows[rows["date"].isin(fold.scored)]
    fresh = gradient_boosting.model({**grid[0], "max_iter": 6, "final_max_iter": 99})
    staged = scores.query("candidate == 0 and fold == 'fold_2' and max_iter == 6")["log_loss"]
    assert log_loss(scored["label"], fresh.fit_predict(train, scored)) == pytest.approx(
        staged.item()
    )

    chosen = scores[scores["candidate"] == grid.index({k: best[k] for k in grid[0]})]
    last = chosen[chosen["fold"] == "fold_2"].sort_values(["log_loss", "max_iter"])
    assert best["final_max_iter"] == round(last["max_iter"].iloc[0] * len(rows) / len(train), -1)
    assert gradient_boosting.final(best)["max_iter"] == best["final_max_iter"]


def test_grid_keeps_early_stopping_off() -> None:
    assert len(gradient_boosting.GRID) == 18
    assert all(p["early_stopping"] is False for p in gradient_boosting.GRID)


def test_tree_count_rule_scales_the_last_folds_best_count() -> None:
    scores = pd.DataFrame(
        {
            "candidate": [0, 0, 0, 1],
            "fold": ["fold_2"] * 4,
            "max_iter": [10, 20, 30, 10],
            "log_loss": [0.70, 0.69, 0.695, 0.60],
        }
    )

    assert gradient_boosting.last_best(scores, 0, "fold_2") == 20
    assert gradient_boosting.scaled(260, 1_501_732, 1_250_740) == 310
