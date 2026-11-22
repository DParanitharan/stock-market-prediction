import numpy as np
import pandas as pd
import pytest

from stockpred.data.prices import BENCHMARK
from stockpred.evaluation import strategy

# Weekdays with a Monday holiday on 2016-01-18, so one week holds four sessions.
CALENDAR = pd.bdate_range("2016-01-04", "2016-02-12").drop([pd.Timestamp("2016-01-18")])
END = pd.Timestamp("2016-02-12")


def between(calendar: pd.DatetimeIndex, start: str | None, end: str) -> pd.DatetimeIndex:
    return calendar[calendar.slice_indexer(start, end)]


def test_weeks_follow_the_calendar() -> None:
    table = strategy.weeks(CALENDAR, between(CALENDAR, None, "2016-02-05"), END)

    first = table.iloc[0]
    assert first["signal"] == pd.Timestamp("2016-01-08")
    assert (first["entry"], first["exit"], first["sessions"]) == (
        pd.Timestamp("2016-01-11"),
        pd.Timestamp("2016-01-15"),
        5,
    )
    holiday = table[table["entry"] == pd.Timestamp("2016-01-19")].iloc[0]
    assert (holiday["signal"], holiday["sessions"]) == (pd.Timestamp("2016-01-15"), 4)
    assert (table["entry"].to_numpy()[1:] > table["exit"].to_numpy()[:-1]).all()
    assert len(table) == 5
    assert table["exit"].iloc[-1] == END


def test_top_weights_share_the_last_places_when_tied() -> None:
    weights = strategy.top_weights(pd.Series([9.0, 7, 7, 7] + [1.0] * 16))

    np.testing.assert_allclose(weights.iloc[:4], [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert (weights.iloc[4:] == 0).all()
    assert weights.sum() == pytest.approx(1)
    assert (strategy.top_weights(pd.Series(np.arange(20.0))).nlargest(2) == 0.5).all()


def test_a_stock_without_a_last_trade_is_valued_at_its_last_close() -> None:
    days = between(CALENDAR, "2016-01-11", "2016-01-15")
    open_ = pd.DataFrame({"a": 10.0, "b": 20.0}, index=days)
    close = pd.DataFrame(
        {"a": [10.0, 11, 12, 13, 14], "b": [20.0, 21, 22, np.nan, np.nan]}, index=days
    )
    table = pd.DataFrame({"entry": [days[0]], "exit": [days[-1]]})

    returns, marked = strategy.holding_returns(table, open_, close)

    assert returns.loc[0, "a"] == pytest.approx(0.4)
    assert returns.loc[0, "b"] == pytest.approx(0.1)
    assert marked.iloc[0].tolist() == [False, True]


def test_costs_fall_on_each_buy_and_sell_and_break_even_meets_spy() -> None:
    rng = np.random.default_rng(1)
    gross, spy = pd.Series(rng.normal(0.004, 0.02, 60)), pd.Series(rng.normal(0.001, 0.015, 60))
    rf, factors = pd.Series(np.zeros(60)), pd.DataFrame(rng.normal(size=(60, 2)))

    cost = strategy.break_even_bps(gross, spy)

    net = (1 - cost / 10_000) ** 2 * (1 + gross) - 1
    assert net.mean() == pytest.approx(spy.mean())
    free, costly = (strategy.summary(gross, rf, factors, c)["annual_return"] for c in (0, 10))
    assert costly < free


def test_summary_finds_the_drawdown_and_a_planted_alpha() -> None:
    rng = np.random.default_rng(2)
    factors = pd.DataFrame(rng.normal(0, 0.02, (200, 2)))
    gross = 0.002 + 0.8 * factors[0] + rng.normal(0, 0.001, 200)

    fitted = strategy.summary(gross, pd.Series(np.zeros(200)), factors)

    assert fitted["alpha_annual"] == pytest.approx(0.002 * 52, rel=0.1)
    assert fitted["alpha_t"] > 5
    path = pd.Series([0.1, -0.5, 0.2, *np.zeros(20)])
    flat = strategy.summary(path, pd.Series(np.zeros(23)), pd.DataFrame(rng.normal(size=(23, 1))))
    assert flat["max_drawdown"] == pytest.approx(0.5)


def test_report_buys_each_weeks_top_ten_percent() -> None:
    rng = np.random.default_rng(3)
    # Long enough for the factor regression; the only holiday is still 2016-01-18.
    calendar = pd.bdate_range("2016-01-04", "2016-06-24").drop([pd.Timestamp("2016-01-18")])
    tickers = [f"t{i}" for i in range(10)]
    open_ = pd.DataFrame(rng.uniform(10, 20, (len(calendar), 11)), calendar, [*tickers, BENCHMARK])
    close = open_ * rng.uniform(0.95, 1.05, open_.shape)
    signals = between(calendar, None, "2016-06-17")
    rows = pd.DataFrame([(d, t) for d in signals for t in tickers], columns=["date", "ticker"])
    predictions = {"model": rows.assign(score=rng.uniform(size=len(rows)))}
    names = [*strategy.FACTORS, "rf"]
    factors = pd.DataFrame(rng.normal(0, 0.01, (len(calendar), 7)), calendar, names)

    summary, weekly, counts = strategy.report(
        predictions, calendar, signals, (open_, close), factors
    )

    table = strategy.weeks(calendar, signals, calendar[-1])
    assert counts["weeks"] == len(table) == 24
    assert counts["short_weeks"] == 1
    assert sorted(summary["portfolio"].unique()) == ["model", "spy_held", "spy_window", "universe"]
    first = table.iloc[0]
    day = predictions["model"][predictions["model"]["date"] == first["signal"]]
    pick = day.loc[day["score"].idxmax(), "ticker"]
    expected = close.loc[first["exit"], pick] / open_.loc[first["entry"], pick] - 1
    found = weekly[weekly["portfolio"] == "model"]["gross"].iloc[0]
    assert found == pytest.approx(expected)
