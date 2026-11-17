import numpy as np
import pandas as pd
import pytest

from stockpred.data.splits import Fold
from stockpred.evaluation.walk_forward import score_folds
from stockpred.models.baselines import Model, intercept_only, momentum


def sample_data() -> tuple[pd.DataFrame, Fold]:
    train_date = pd.Timestamp("2012-01-03")
    scored_date = pd.Timestamp("2013-01-02")

    table = pd.DataFrame(
        {
            "date": [train_date, train_date, scored_date, scored_date],
            "ticker": ["A", "B", "A", "B"],
            "label": [0, 1, 1, 0],
            "excess_21_250": [-0.1, 0.2, 0.0, 0.1],
        }
    )

    fold = Fold(
        "fold_1",
        pd.DatetimeIndex([train_date]),
        pd.DatetimeIndex([scored_date]),
    )
    return table, fold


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


def test_score_folds_determimnistic() -> None:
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
