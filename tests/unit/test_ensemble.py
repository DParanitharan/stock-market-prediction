import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.special import expit

from stockpred.data.splits import Fold
from stockpred.evaluation.metrics import fold_metrics
from stockpred.evaluation.walk_forward import Inputs, score_folds
from stockpred.models import ensemble
from stockpred.models.baselines import Model

VAULT = pd.Timestamp("2016-01-04")


@pytest.fixture(autouse=True)
def two_members(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ensemble, "MEMBERS", ["signal", "noise"])


def sample(strength: float = 1.0) -> tuple[pd.DataFrame, list[Fold]]:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2013-01-07", periods=3)
    table = pd.DataFrame(
        {"date": np.repeat(dates, 400), "ticker": np.tile([f"t{i}" for i in range(400)], 3)}
    )
    table["signal"] = rng.normal(size=len(table))
    table["noise"] = rng.normal(size=len(table))
    table["label"] = (strength * table["signal"] + rng.normal(size=len(table)) > 0).astype(float)
    table["excess"] = table["signal"] + rng.normal(size=len(table))
    folds = [Fold("fold_1", dates[:1], dates[1:2]), Fold("fold_2", dates[:2], dates[2:])]
    return table, folds


def member(column: str) -> Model:
    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
        return np.asarray(expit(0.5 * scored[column].to_numpy()), dtype=np.float64)

    return Model(column, fit_predict, True)


def scores_of(table: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    scored = table[table["date"].isin(folds[0].scored.union(folds[1].scored))]
    return scored[["date", "ticker"]].assign(
        signal=expit(0.5 * scored["signal"]), noise=expit(0.5 * scored["noise"])
    )


def write_member(root: Path, predictions: pd.DataFrame, name: str, data: Inputs) -> None:
    folder = root / "artifacts" / "predictions" / name
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(folder / "predictions.parquet", index=False)
    per_fold = fold_metrics(predictions, data.table, data.folds, True)
    (root / "audits").mkdir(exist_ok=True)
    audit = {"per_fold": json.loads(per_fold.to_json(orient="records"))}
    (root / "audits" / f"validation_{name}.json").write_text(json.dumps(audit))


def test_member_scores_refuse_stale_or_mismatched_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ensemble, "REPO_DIR", tmp_path)
    monkeypatch.setattr(ensemble, "AUDIT_DIR", tmp_path / "audits")
    table, folds = sample()
    data = Inputs(table, folds, VAULT)
    predictions = {name: score_folds(member(name), table, folds) for name in ("signal", "noise")}
    for name, frame in predictions.items():
        write_member(tmp_path, frame, name, data)

    scores = ensemble.member_scores(data)
    assert scores.columns.tolist() == ["date", "ticker", "signal", "noise"]
    assert len(scores) == 800

    stale = predictions["noise"].assign(score=predictions["noise"]["score"] + 0.01)
    stale.to_parquet(tmp_path / "artifacts" / "predictions" / "noise" / "predictions.parquet")
    with pytest.raises(ValueError, match="rerun its tuner"):
        ensemble.member_scores(data)

    write_member(tmp_path, predictions["noise"].iloc[1:], "noise", data)
    with pytest.raises(ValueError, match="different rows"):
        ensemble.member_scores(data)


def test_mean_ensemble_matches_rows_by_key() -> None:
    table, folds = sample()
    scores = scores_of(table, folds)
    scored = table[table["date"].isin(folds[0].scored)].sample(frac=1, random_state=0)
    model = ensemble.mean_ensemble(scores)

    result = model.fit_predict(table.iloc[:0], scored)

    expected = scored[["date", "ticker"]].merge(scores, on=["date", "ticker"])
    np.testing.assert_allclose(result, (expected["signal"] + expected["noise"]) / 2)
    assert (model.name, model.probabilistic) == ("ensemble_mean", True)
    with pytest.raises(ValueError, match="no saved prediction"):
        model.fit_predict(table.iloc[:0], table[table["date"].isin(folds[0].train)])


def test_stacking_weights_are_non_negative_and_favour_the_informative_member() -> None:
    table, folds = sample()
    scores = scores_of(table, folds).assign(noise=lambda s: 1 - s["signal"])

    fitted = ensemble.weights(table, scores)

    assert fitted.coef_[0] > 0.5
    assert fitted.coef_[1] == 0


def test_stacking_learns_only_from_saved_training_rows() -> None:
    table, folds = sample(strength=0.1)
    scores = scores_of(table, folds)
    train, scored = (table[table["date"].isin(d)] for d in (folds[1].train, folds[1].scored))
    model = ensemble.stacked_ensemble(scores)

    first = model.fit_predict(train, scored)

    np.testing.assert_array_equal(model.fit_predict(train, scored.assign(label=0.0)), first)
    assert ((first > 0) & (first < 1)).all()
    with pytest.raises(ValueError, match="No saved predictions"):
        model.fit_predict(table[table["date"].isin(folds[0].train)], scored)
    weights = ensemble.fold_weights(scores, Inputs(table, folds, VAULT))
    assert weights["fit"].tolist() == ["fold_2", "final"]
    assert (weights[["signal", "noise"]] >= 0).all().all()


def test_stacking_refuses_probabilities_outside_zero_and_one() -> None:
    table, folds = sample(strength=5.0)
    train, scored = (table[table["date"].isin(d)] for d in (folds[1].train, folds[1].scored))

    with pytest.raises(ValueError, match="outside"):
        ensemble.stacked_ensemble(scores_of(table, folds)).fit_predict(train, scored)


def test_frozen_stack_applies_the_fixed_weights() -> None:
    table, folds = sample()
    scores = scores_of(table, folds)
    scored = table[table["date"].isin(folds[1].scored)]
    fixed = {"intercept": 0.1, "signal": 0.5, "noise": 0.3}

    found = ensemble.frozen_stack(scores, fixed).fit_predict(table.iloc[:0], scored)

    expected = scored[["date", "ticker"]].merge(scores, on=["date", "ticker"])
    np.testing.assert_allclose(found, 0.1 + 0.5 * expected["signal"] + 0.3 * expected["noise"])
    with pytest.raises(ValueError, match="outside"):
        ensemble.frozen_stack(scores, fixed | {"intercept": 0.9}).fit_predict(
            table.iloc[:0], scored
        )
