import numpy as np
import pandas as pd
import pytest

from stockpred.labels.excess import excess_returns, labels, window_returns

DATES = pd.bdate_range("2020-01-01", periods=6)


def test_excess_return_runs_from_next_open_to_horizon_close_minus_the_benchmark() -> None:
    open_ = pd.DataFrame({"x": [1.0, 2, 2, 2, 2, 2], "spy": [1.0, 4, 4, 4, 4, 4]}, DATES)
    close = pd.DataFrame({"x": [1.0, 2, 6, 6, 6, 6], "spy": [1.0, 4, 8, 8, 8, 8]}, DATES)
    excess = excess_returns(open_, close, horizon=2, benchmark="spy")
    assert excess.loc[DATES[0], "x"] == pytest.approx(np.log(6 / 2) - np.log(8 / 4))
    assert excess["x"].iloc[-2:].isna().all()  # label would end after the panel


def test_excess_return_is_undefined_without_an_entry_open() -> None:
    open_ = pd.DataFrame({"x": [1.0, np.nan, 1, 1], "spy": [1.0, 1, 1, 1]}, DATES[:4])
    close = open_.fillna(1.0)
    assert np.isnan(excess_returns(open_, close, 1, "spy")["x"].iloc[0])


def test_label_is_one_only_when_strictly_beating_the_benchmark() -> None:
    excess = pd.DataFrame({"x": [0.1, 0.0, -0.1, np.nan]})
    assert labels(excess)["x"].tolist()[:3] == [1.0, 0.0, 0.0]
    assert np.isnan(labels(excess)["x"].iloc[3])


def test_window_return_is_the_stock_own_return() -> None:
    open_ = pd.DataFrame({"x": [1.0, 2, 2]}, DATES[:3])
    close = pd.DataFrame({"x": [1.0, 2, 6]}, DATES[:3])
    assert window_returns(open_, close, 2).iloc[0, 0] == pytest.approx(np.log(3))
