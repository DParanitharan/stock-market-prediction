import numpy as np
import pandas as pd

from stockpred.data.splits import Fold
from stockpred.evaluation import metrics


def test_fold_metrics() -> None:
    train_date = pd.Timestamp("2012-01-03")
    scored_dates = pd.to_datetime(
        [
            "2013-01-02",
            "2013-01-03",
        ]
    )

    fold = Fold(
        "fold_1",
        pd.DatetimeIndex([train_date]),
        pd.DatetimeIndex(scored_dates),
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

    result = metrics.fold_metrics(predictions, table, [fold], True)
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

    result = metrics.fold_metrics(predictions, table, [fold], False)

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

    np.testing.assert_allclose(
        result.loc[["auc", "accuracy"], ["mean", "sd"]].to_numpy(dtype=float),
        [[0.6, 0.1], [0.5, 0.1]],
    )
