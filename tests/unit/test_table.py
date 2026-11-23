from typing import Any

import numpy as np
import pandas as pd
import pytest

from stockpred.features.panel import settings
from stockpred.features.table import baseline_inputs, model_table, vix_features

N = 280  # the momentum input needs 250 sessions of history
DATES = pd.bdate_range("2020-01-01", periods=N)
START = 255
HORIZON = 2
CONFIG = settings() | {
    "universe_size": 3,
    "volume_window": 3,
    "min_volume_rows": 2,
    "min_history": 1,
    "segments": [[1, 1], [2, 3]],
    "volatility_window": 4,
    "min_volatility_returns": 3,
    "ma_window": 4,
    "min_ma_rows": 3,
    "excluded_signal_dates": [str(DATES[START + 8].date())],
    "model_features": ["ret_1_1_rank", "ret_2_3_rank", "volatility_rank", "vix", "vix_vix3m"],
}


def market(seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tickers = ["a", "b", "c", "d", "spy"]
    close = pd.DataFrame(np.exp(rng.normal(0, 0.02, (N, 5)).cumsum(0)), DATES, tickers)
    vix = pd.DataFrame({"date": DATES, "vix": rng.uniform(10, 30, N), "vix3m": 20.0})
    return {
        "close": close,
        "open_": close * rng.uniform(0.99, 1.01, close.shape),
        "volume": pd.DataFrame(rng.uniform(1, 9, close.shape), DATES, tickers),
        "vix": vix,
    }


def build(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    first = pd.Series(DATES[0], ["a", "b", "c", "d"])
    return model_table(
        data["close"],
        data["open_"],
        data["volume"],
        first,
        pd.DatetimeIndex(DATES),
        data["vix"],
        CONFIG,
        HORIZON,
        DATES[START],
    )


def test_baseline_inputs_are_relative_to_the_benchmark() -> None:
    close = pd.DataFrame({"a": [1.0] * 6 + [np.e], "spy": [1.0] * 6 + [2.0]}, DATES[:7])
    inputs = baseline_inputs(close, CONFIG)
    assert inputs["excess_1_5"].iloc[6].tolist() == pytest.approx([1 - np.log(2), 0])
    assert (
        inputs["relative_ma_gap"]["a"].iloc[6] > 0 and inputs["relative_ma_gap"]["a"].iloc[5] == 0
    )


def test_vix_features_are_the_level_and_the_3_month_ratio_by_date() -> None:
    vix = pd.DataFrame({"date": DATES[:2], "vix": [10.0, 30.0], "vix3m": [20.0, 20.0]})
    assert vix_features(vix).loc[DATES[1]].to_numpy().tolist() == [30.0, 1.5]


def test_table_keeps_complete_rows_outside_excluded_dates_and_counts_the_rest() -> None:
    table, dropped = build(market())
    assert table["date"].min() == DATES[START] and DATES[START + 8] not in set(table["date"])
    assert table[[*CONFIG["model_features"], "label"]].notna().all().all()
    assert dropped["excluded_signal_dates"] == 3
    assert (
        dropped["member_rows"]
        == len(table) + dropped["excluded_signal_dates"] + dropped["incomplete"]
    )
    assert dropped["missing_by_column"]["label"] == 3 * HORIZON  # labels past the panel's end


def test_table_ignores_the_future() -> None:
    cut = START + 15
    data, shocked = market(), market()
    rng = np.random.default_rng(1)
    for name in ("close", "open_", "volume"):
        shocked[name].iloc[cut:] *= rng.uniform(0.5, 2, shocked[name].iloc[cut:].shape)
    shocked["vix"].loc[cut:, "vix"] *= 2
    before, after = build(data)[0], build(shocked)[0]

    known = before["date"] < DATES[cut]
    inputs = before.columns.drop(["excess", "label"])
    pd.testing.assert_frame_equal(before.loc[known, inputs], after.loc[known, inputs])
    settled = before["date"] < DATES[cut - HORIZON]  # label ends before the shock
    pd.testing.assert_frame_equal(before[settled], after[settled])
