import pandas as pd
import pytest

from stockpred.data.development import check_before_vault, panels

DATES = pd.bdate_range("2007-12-28", periods=6)


def test_vault_dates_in_an_input_are_rejected() -> None:
    check_before_vault(pd.Timestamp("2016-01-04"), pd.Series(DATES))
    with pytest.raises(ValueError, match="vault"):
        check_before_vault(pd.Timestamp("2016-01-04"), pd.Index([pd.Timestamp("2016-01-04")]))


def test_panels_keep_stocks_and_the_benchmark_from_the_panel_start() -> None:
    prices = pd.DataFrame(
        {
            "ticker": pd.Categorical(["a", "a", "etf", "spy"]),
            "asset_type": pd.Categorical(["stock", "stock", "etf", "etf"]),
            "date": DATES[[0, 3, 3, 3]],
            "close": 1.0,
            "open": 1.0,
            "volume": 1,
        }
    )
    close, _, _, first = panels(prices, pd.DatetimeIndex(DATES))
    assert list(close.columns) == ["a", "spy"] and close.index[0] == pd.Timestamp("2008-01-02")
    assert first["a"] == DATES[0]  # first dates use rows before the panel start too
