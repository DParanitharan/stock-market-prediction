"""The weekly top-10% strategy of Tier 2, its benchmarks and its summary, by the README's rules."""

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from stockpred.data.prices import BENCHMARK

SHARE = 0.1
COSTS_BPS = (0, 5, 10)  # per buy and per sell; 5 is the main result
WEEKS_PER_YEAR = 52
HAC_LAGS = 4
FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]


def top_weights(score: pd.Series) -> pd.Series:
    """Equal weights on the top 10% of one day's stocks, zero elsewhere. Stocks tied at the cut-off
    share the last places equally."""
    count = int(np.ceil(SHARE * len(score)))
    cutoff = score.nlargest(count).iloc[-1]
    above, tied = score > cutoff, score == cutoff
    weights: pd.Series = (above + tied * (count - above.sum()) / tied.sum()) / count
    return weights


def weeks(calendar: pd.DatetimeIndex, signals: pd.DatetimeIndex, end: pd.Timestamp) -> pd.DataFrame:
    """One row per traded calendar week. The signal is the previous week's last close, the trade
    buys at the week's first open and sells at its last close, so trades never overlap."""
    period = calendar[calendar >= signals[0]]
    week = pd.Series(period, index=period).groupby(period.to_period("W-FRI"))
    table = pd.DataFrame({"entry": week.min(), "exit": week.max(), "sessions": week.size()})
    table.insert(0, "signal", calendar[calendar.get_indexer(pd.DatetimeIndex(table["entry"])) - 1])
    kept = table["signal"].isin(signals) & (table["exit"] <= end)
    return table[kept].reset_index(drop=True)


def holding_returns(
    table: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every ticker's simple return from each week's first open to its last close. A stock with no
    trade on the last day is valued at its last close that week; the second frame flags those."""
    returns, marked = [], []
    for entry, exit_ in zip(table["entry"], table["exit"], strict=True):
        window = close.loc[entry:exit_]
        returns.append(window.ffill().iloc[-1] / open_.loc[entry] - 1)
        marked.append(window.iloc[-1].isna())
    return pd.DataFrame(returns, index=table.index), pd.DataFrame(marked, index=table.index)


def compounded(
    daily: pd.DataFrame, table: pd.DataFrame, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Daily returns compounded over each week's held sessions; every session must have one. Ken
    French's factors run from close to close, so a week's factor returns include the night before
    entry, which the strategy never holds."""
    rows = []
    for entry, exit_ in zip(table["entry"], table["exit"], strict=True):
        window = daily.reindex(calendar[(calendar >= entry) & (calendar <= exit_)])
        if window.isna().any().any():
            raise ValueError(f"No factor data for the week of {entry:%Y-%m-%d}.")
        rows.append((1 + window).prod() - 1)
    return pd.DataFrame(rows, index=table.index)


def portfolio(
    predictions: pd.DataFrame, table: pd.DataFrame, returns: pd.DataFrame, marked: pd.DataFrame
) -> pd.DataFrame:
    """One model's weekly gross return, turnover (half the change in weights) and the number of
    picks valued at an earlier close."""
    by_date = predictions.set_index("date")
    rows, previous = [], pd.Series(dtype=float)
    for week, signal in enumerate(table["signal"]):
        held = top_weights(by_date.loc[[signal]].set_index("ticker")["score"])
        held = held[held > 0]
        picked = returns.iloc[week][held.index]
        if picked.isna().any():
            raise ValueError(f"A pick on {signal:%Y-%m-%d} has no holding return.")
        rows.append(
            {
                "gross": float(np.dot(held.to_numpy(), picked.to_numpy())),
                "turnover": 0.5 * held.sub(previous, fill_value=0).abs().sum()
                if len(previous)
                else np.nan,
                "marked": int(marked.iloc[week][held.index].sum()),
            }
        )
        previous = held
    return pd.DataFrame(rows, index=table.index)


def benchmarks(
    rows: pd.DataFrame,
    table: pd.DataFrame,
    returns: pd.DataFrame,
    marked: pd.DataFrame,
    close: pd.DataFrame,
) -> dict[str, pd.Series]:
    """SPY bought and held (weekly close to close), SPY over the strategy's own windows, and the
    equal-weight universe (every scored stock of the signal date) over the same windows."""
    members = rows.groupby("date")["ticker"].apply(list)
    held = close[BENCHMARK]
    universe: list[float] = [
        float(returns.iloc[week][members.loc[signal]].mean(skipna=False))
        for week, signal in enumerate(table["signal"])
    ]
    series = {
        "spy_held": pd.Series(
            held.loc[table["exit"]].to_numpy() / held.loc[table["signal"]].to_numpy() - 1,
            index=table.index,
        ),
        "spy_window": returns[BENCHMARK].where(~marked[BENCHMARK]),
        "universe": pd.Series(universe, index=table.index),
    }
    if any(s.isna().any() for s in series.values()):
        raise ValueError("A benchmark has no return for some week.")
    return series


def factor_fit(weekly: pd.Series, factors: pd.DataFrame) -> Any:
    """Weekly returns regressed on the factors, with Newey-West standard errors."""
    return sm.OLS(weekly.to_numpy(), sm.add_constant(factors.to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}
    )


def summary(
    gross: pd.Series, rf: pd.Series, factors: pd.DataFrame, cost_bps: float = 0
) -> dict[str, float]:
    """Annualised return and volatility, Sharpe ratio, maximum drawdown and the alpha left after
    the factors, from weekly returns after a cost on each buy and each sell."""
    net = (1 - cost_bps / 10_000) ** 2 * (1 + gross) - 1
    excess = net - rf
    wealth = (1 + net).cumprod()
    fit = factor_fit(excess, factors)
    return {
        "annual_return": float(wealth.iloc[-1] ** (WEEKS_PER_YEAR / len(net)) - 1),
        "annual_volatility": float(net.std() * np.sqrt(WEEKS_PER_YEAR)),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(WEEKS_PER_YEAR)),
        "max_drawdown": float((1 - wealth / wealth.cummax().clip(lower=1)).max()),
        "alpha_annual": float(fit.params[0] * WEEKS_PER_YEAR),
        "alpha_t": float(fit.tvalues[0]),
    }


def break_even_bps(gross: pd.Series, spy_window: pd.Series) -> float:
    """The cost per buy or sell at which the mean weekly return after costs equals SPY's over the
    same windows; negative when the strategy trails SPY before costs."""
    return float((1 - np.sqrt((1 + spy_window.mean()) / (1 + gross.mean()))) * 10_000)


def report(
    predictions: dict[str, pd.DataFrame],
    calendar: pd.DatetimeIndex,
    signals: pd.DatetimeIndex,
    panels: tuple[pd.DataFrame, pd.DataFrame],
    factors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The summary per portfolio and cost, the weekly returns, and counts for the audit."""
    open_, close = panels
    table = weeks(calendar, signals, close.index.max())
    returns, marked = holding_returns(table, open_, close)
    weekly = compounded(factors, table, calendar)
    series = benchmarks(next(iter(predictions.values())), table, returns, marked, close)
    held = {name: portfolio(p, table, returns, marked) for name, p in predictions.items()}
    rows = [
        {
            "portfolio": name,
            "cost_bps": cost,
            "weeks": len(table),
            **summary(frame["gross"], weekly["rf"], weekly[FACTORS], cost),
            "turnover": frame["turnover"].mean(),
            "break_even_bps": break_even_bps(frame["gross"], series["spy_window"]),
        }
        for name, frame in held.items()
        for cost in COSTS_BPS
    ]
    rows += [
        {
            "portfolio": name,
            "cost_bps": 0,
            "weeks": len(table),
            **summary(s, weekly["rf"], weekly[FACTORS]),
        }
        for name, s in series.items()
    ]
    weekly_returns = pd.concat(
        [
            table.assign(portfolio=name, gross=frame["gross"], turnover=frame["turnover"])
            for name, frame in held.items()
        ]
        + [table.assign(portfolio=name, gross=s) for name, s in series.items()]
    )
    counts = {
        "weeks": len(table),
        "short_weeks": int((table["sessions"] < 5).sum()),
        "valued_at_last_close": {name: int(frame["marked"].sum()) for name, frame in held.items()},
    }
    return pd.DataFrame(rows), weekly_returns, counts
