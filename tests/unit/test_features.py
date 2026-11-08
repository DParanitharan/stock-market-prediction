import numpy as np
import pandas as pd
import pytest

from stockpred.features.panel import settings, to_long, wide
from stockpred.features.returns import (
    daily_returns,
    rank_by_date,
    segment,
    stock_features,
    volatility,
)
from stockpred.features.universe import enough_history, median_dollar_volume, members, universe

DATES = pd.bdate_range("2020-01-01", periods=10)


def panel(values: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(values, index=DATES[: len(next(iter(values.values())))])


def test_wide_aligns_to_the_calendar_and_leaves_missing_sessions_empty() -> None:
    prices = pd.DataFrame(
        {"ticker": pd.Categorical(["a", "a", "b"]), "date": DATES[[0, 2, 1]], "close": [1, 2, 3.0]}
    )
    table = wide(prices, DATES[:3], "close")
    assert table.loc[DATES[1], "a"] != table.loc[DATES[1], "a"]  # NaN
    assert list(table.columns) == ["a", "b"] and table.loc[DATES[2], "a"] == 2


def test_to_long_keeps_only_masked_cells() -> None:
    mask = panel({"a": [True, False], "b": [False, True]})
    values = panel({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    table = to_long({"x": values}, mask)
    assert table[["ticker", "x"]].values.tolist() == [["a", 1.0], ["b", 4.0]]


def test_segment_falls_back_at_most_lookback_sessions() -> None:
    close = panel({"a": [1.0, np.nan, np.nan, 4.0]})
    assert segment(close, 1, 1, lookback=2).iloc[3, 0] == pytest.approx(np.log(4.0))
    assert np.isnan(segment(close, 1, 1, lookback=1).iloc[3, 0])
    assert segment(close, 2, 3, lookback=5).iloc[3, 0] == pytest.approx(0.0)


def test_daily_returns_never_span_a_missing_session() -> None:
    returns = daily_returns(panel({"a": [1.0, np.nan, 2.0, 4.0]}))["a"]
    assert np.isnan(returns.iloc[2]) and returns.iloc[3] == pytest.approx(np.log(2))


def test_volatility_needs_enough_returns() -> None:
    close = panel({"a": [1.0, 2.0, 1.0, 2.0]})
    assert np.isnan(volatility(close, 3, 3).iloc[2, 0])
    assert volatility(close, 3, 3).iloc[3, 0] > 0


def test_rank_is_scaled_to_plus_minus_one_with_average_ties_among_members_only() -> None:
    values = panel({"a": [1.0], "b": [2.0], "c": [2.0], "d": [9.0]})
    mask = panel({"a": [True], "b": [True], "c": [True], "d": [False]})
    assert rank_by_date(values, mask).iloc[0].tolist()[:3] == [-1.0, 0.5, 0.5]
    assert np.isnan(rank_by_date(values, mask).iloc[0, 3])


def test_dollar_volume_median_skips_missing_rows_but_needs_enough() -> None:
    close = panel({"a": [1.0, np.nan, 1.0, 1.0]})
    volume = panel({"a": [10.0, 99.0, 30.0, 20.0]})
    median = median_dollar_volume(close, volume, window=3, min_rows=2)["a"]
    assert np.isnan(median.iloc[1]) and median.iloc[2] == 20.0 and median.iloc[3] == 25.0


def test_history_counts_sessions_since_the_first_row_inclusive() -> None:
    first = pd.Series(DATES[[0]], index=["a"])
    ok = enough_history(first, pd.DatetimeIndex(DATES), pd.DatetimeIndex(DATES[[1, 2]]), 3)
    assert ok["a"].tolist() == [False, True]


def test_members_are_the_top_eligible_and_ties_go_to_the_first_ticker() -> None:
    dollar_volume = panel({"b": [5.0], "a": [5.0], "c": [9.0], "d": [1.0]})
    eligible = panel({"b": [True], "a": [True], "c": [False], "d": [True]})
    assert members(dollar_volume, eligible, 1).iloc[0].to_dict() == {
        "b": False,
        "a": True,
        "c": False,
        "d": False,
    }
    assert members(dollar_volume, eligible, 2).iloc[0].sum() == 2


def test_universe_needs_a_row_on_the_session_and_ignores_the_future() -> None:
    config = settings() | {
        "volume_window": 2,
        "min_volume_rows": 1,
        "min_history": 1,
        "universe_size": 1,
    }
    close = panel({"a": [1.0, 1.0, np.nan, 1.0], "b": [1.0, 1.0, 1.0, 1.0]})
    volume = panel({"a": [100.0, 100.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0, 1.0]})
    first = pd.Series(DATES[[0, 0]], index=["a", "b"])
    member, _ = universe(close, volume, first, pd.DatetimeIndex(DATES), config)
    assert member["a"].tolist()[:3] == [True, True, False]

    later = volume.copy()
    later.iloc[3:] = 1e9
    changed, _ = universe(close, later, first, pd.DatetimeIndex(DATES), config)
    pd.testing.assert_frame_equal(member.iloc[:3], changed.iloc[:3])


def test_stock_features_have_raw_and_ranked_columns_and_ignore_the_future() -> None:
    config = settings() | {
        "segments": [[1, 1], [2, 3]],
        "volatility_window": 3,
        "min_volatility_returns": 2,
    }
    rng = np.random.default_rng(0)
    close = pd.DataFrame(np.exp(rng.normal(0, 0.01, (10, 3)).cumsum(0)), DATES, ["a", "b", "c"])
    volume = close * 0 + 1
    mask = close.notna() & (np.arange(10) >= 5)[:, None]
    features = stock_features(close, volume, mask, config)
    assert {"ret_1_1", "ret_2_3_rank", "volatility_rank", "log_dollar_volume"} <= set(features)
    shocked = close.copy()
    shocked.iloc[8:] *= 50
    before = features[features["date"] < DATES[8]].reset_index(drop=True)
    again = stock_features(shocked, volume, mask, config)
    pd.testing.assert_frame_equal(before, again[again["date"] < DATES[8]].reset_index(drop=True))
