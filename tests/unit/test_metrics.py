from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockpred.data.splits import Fold
from stockpred.evaluation import metrics


def test_fold_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:

    train_date = pd.Timestamp("2012-01-03")
    scored_dates = pd.to_datetime(
        [
            "2013-01-02",
            "2013-01-03",
        ]
    )
    sessions = pd.DatetimeIndex(
        [
            "2012-01-03",
            "2013-01-02",
            "2013-01-03",
        ]
    )
    calendar_path = tmp_path / "sessions.parquet"
    pd.DataFrame({"session": sessions}).to_parquet(calendar_path)

    fold = Fold(
        "fold_1",
        pd.DatetimeIndex([train_date]),
        pd.DatetimeIndex(scored_dates),
    )

    monkeypatch.setattr(
        metrics.development,
        "interim",
        lambda *_args: calendar_path,
    )

    monkeypatch.setattr(
        metrics,
        "make_folds",
        lambda _sessions: [fold],
    )

    table = pd.DataFrame(
        {
            "date": [train_date, train_date, *([scored_dates[0]] * 3), *([scored_dates[1]] * 3)],
            "ticker": ["A", "B", "A", "B", "C", "A", "B", "C"],
            "label": [0, 1, 0, 1, 1, 0, 1, 0],
            "excess": [0.0, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        }
    )

    predictions = table.iloc[2:][["date", "ticker"]].copy()
    predictions["fold"] = "fold_1"
    predictions["score"] = 0.5
    predictions["prediction"] = 1

    result = metrics.fold_metrics(predictions, table, True)
    row = result.iloc[0]

    assert row["rows"] == 6
    assert row["train_base_rate"] == 0.5
    assert row["auc"] == 0.5
    assert row["accuracy"] == 0.5
    assert row["mcc"] == 0.0
    assert np.isclose(row["log_loss"], np.log(2))
    assert np.isclose(row["log_loss_gain"], 0.0, atol=1e-12)
    assert np.isnan(row["rank_correlation"])

    predictions["score"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    predictions["prediction"] = 1

    result = metrics.fold_metrics(predictions, table, False)

    assert np.isnan(result.iloc[0]["log_loss"])
    assert np.isnan(result.iloc[0]["log_loss_gain"])
    assert np.isclose(result.iloc[0]["rank_correlation"], 1.0)


def test_summary() -> None:
    per_fold = pd.DataFrame(
        {
            "fold": ["fold_1", "fold_2", "fold_3"],
            "auc": [0.5, 0.6, 0.7],
            "accuracy": [0.4, 0.5, 0.6],
        }
    )

    result = metrics.summary(per_fold)

    assert np.isclose(result.loc["auc", "mean"], 0.6)
    assert np.isclose(result.loc["auc", "sd"], 0.1)
    assert np.isclose(result.loc["accuracy", "mean"], 0.5)
    assert np.isclose(result.loc["accuracy", "sd"], 0.1)
