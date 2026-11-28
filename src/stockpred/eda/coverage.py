"""Parts 1 and 8: structure, coverage, open prices, the universe, and survivorship."""

from typing import Any

import numpy as np
import pandas as pd

from stockpred.data.prices import missing_sessions
from stockpred.features.panel import log
from stockpred.features.universe import universe

SOURCE_CUTOFF = pd.Timestamp("2005-02-25")  # shared first date of 2,616 tickers


def tickers_per_year(prices: pd.DataFrame) -> pd.DataFrame:
    year = prices["date"].dt.year.rename("year")
    return prices.groupby([year, "asset_type"], observed=True)["ticker"].nunique().unstack()


def gaps_per_ticker(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """Missing sessions inside each ticker's own date range, over the rows given."""
    return missing_sessions(prices, sessions)


def quality_by_year(prices: pd.DataFrame) -> pd.DataFrame:
    """Share of rows with zero volume, and with zero volume and one price for the whole day."""
    zero = prices["volume"] == 0
    flat = prices[["open", "high", "low"]].eq(prices["close"], axis=0).all(axis=1)
    frame = pd.DataFrame({"zero_volume": zero, "flat_zero_volume": zero & flat})
    return frame.groupby(prices["date"].dt.year.rename("year")).mean()


def half_days_per_year(sessions: pd.DataFrame) -> pd.Series:
    return sessions.groupby(sessions["session"].dt.year.rename("year"))["half_day"].sum()


def open_checks(close: pd.DataFrame, open_: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """How often the open equals the previous session's close, and the size of the overnight gap
    |log(open / previous close)|, per year over the masked rows that have that close."""
    previous = close.shift(1)
    both = mask & open_.notna() & previous.notna()
    equal = (open_ == previous).where(both).stack().dropna()
    gap = (log(open_) - log(previous)).abs().where(both).stack().dropna()
    year = pd.DatetimeIndex(gap.index.get_level_values(0)).year.rename("year")
    return pd.DataFrame(
        {
            "rows": gap.groupby(year).size(),
            "open_equals_previous_close": equal.groupby(year).mean(),
            "median_gap": gap.groupby(year).median(),
            "p99_gap": gap.groupby(year).quantile(0.99),
        }
    )


def universe_by_year(
    members: pd.DataFrame, dollar_volume: pd.DataFrame, close: pd.DataFrame, window: int
) -> pd.DataFrame:
    """Size, daily turnover, rank-1000 dollar-volume cut-off, and members with a gap in the
    volume window, by year of signal session."""
    size = members.sum(axis=1)
    live = size > 0
    entered = (members & ~members.shift(1, fill_value=False)).sum(axis=1) / size
    cutoff = dollar_volume.where(members).min(axis=1)
    gapped = (members & (close.notna().rolling(window).sum() < window)).sum(axis=1) / size
    frame = pd.DataFrame(
        {
            "size_min": size,
            "size_mean": size,
            "daily_turnover": entered.iloc[1:],
            "cutoff_median": cutoff,
            "share_with_gaps": gapped,
        }
    )[live]
    year = pd.DatetimeIndex(frame.index).year.rename("year")
    return frame.groupby(year).agg(
        {
            "size_min": "min",
            "size_mean": "mean",
            "daily_turnover": "mean",
            "cutoff_median": "median",
            "share_with_gaps": "mean",
        }
    )


def rows_rule_effect(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    first_dates: pd.Series,
    calendar: pd.DatetimeIndex,
    config: dict[str, Any],
    members: pd.DataFrame,
) -> pd.Series:
    """Per year, mean members per session that would be in the universe without the
    minimum-rows rule but are kept out by it."""
    loose, _ = universe(close, volume, first_dates, calendar, config, min_rows=1)
    removed = (loose & ~members).sum(axis=1)[members.any(axis=1)]
    return removed.groupby(pd.DatetimeIndex(removed.index).year.rename("year")).mean()


def cohort(first_dates: pd.Series) -> pd.Series:
    labels = np.select(
        [first_dates < SOURCE_CUTOFF, first_dates == SOURCE_CUTOFF],
        ["before 2005-02-25", "on 2005-02-25"],
        "after 2005-02-25",
    )
    return pd.Series(labels, index=first_dates.index)


def cohorts_per_year(prices: pd.DataFrame, first_dates: pd.Series) -> pd.DataFrame:
    """Stocks with at least one row each year, by when their data starts."""
    stocks = prices[prices["asset_type"] == "stock"]
    pairs = pd.DataFrame(
        {"year": stocks["date"].dt.year, "ticker": stocks["ticker"].astype(str)}
    ).drop_duplicates()
    pairs["cohort"] = cohort(first_dates).reindex(pairs["ticker"]).to_numpy()
    return pairs.groupby(["year", "cohort"]).size().unstack(fill_value=0)


def member_cohorts(members: pd.DataFrame, first_dates: pd.Series) -> pd.DataFrame:
    """Share of member rows by cohort, per year."""
    groups = cohort(first_dates).reindex(members.columns)
    counts = members.T.groupby(groups.to_numpy()).sum().T
    by_year = (
        counts[members.any(axis=1)]
        .groupby(pd.DatetimeIndex(counts.index).year[members.any(axis=1)])
        .sum()
    )
    return by_year.div(by_year.sum(axis=1), axis=0).rename_axis("year")


def last_rows_before(prices: pd.DataFrame, end: pd.Timestamp) -> int:
    """Tickers whose last row before the vault is earlier than the last development session."""
    last = prices.groupby("ticker", observed=True)["date"].max()
    return int((last < end).sum())
