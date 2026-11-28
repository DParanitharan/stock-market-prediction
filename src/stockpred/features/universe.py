"""Picks each session's most-traded stocks with enough history, using only past data."""

from typing import Any

import pandas as pd


def median_dollar_volume(
    close: pd.DataFrame, volume: pd.DataFrame, window: int, min_rows: int
) -> pd.DataFrame:
    """Median close x volume over the last `window` sessions with a row; NaN if fewer than
    `min_rows` of them have one."""
    return (close * volume).rolling(window, min_periods=min_rows).median()


def enough_history(
    first_dates: pd.Series, calendar: pd.DatetimeIndex, dates: pd.DatetimeIndex, min_history: int
) -> pd.DataFrame:
    """True where at least `min_history` sessions have passed since each ticker's first row,
    counting both ends."""
    first = calendar.searchsorted(pd.DatetimeIndex(first_dates))
    now = calendar.get_indexer(dates)
    passed = now[:, None] - first[None, :] + 1
    return pd.DataFrame(passed >= min_history, index=dates, columns=first_dates.index)


def members(dollar_volume: pd.DataFrame, eligible: pd.DataFrame, size: int) -> pd.DataFrame:
    """Each session, the `size` eligible tickers with the highest dollar volume. Ties go to the
    ticker that sorts first."""
    ranked = dollar_volume.where(eligible).sort_index(axis=1)
    order = ranked.rank(axis=1, ascending=False, method="first")
    return (order <= size).reindex(columns=dollar_volume.columns)


def universe(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    first_dates: pd.Series,
    calendar: pd.DatetimeIndex,
    config: dict[str, Any],
    min_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membership and the dollar volume it ranks on. A stock needs a row on the session itself."""
    rows = config["min_volume_rows"] if min_rows is None else min_rows
    dollar_volume = median_dollar_volume(close, volume, config["volume_window"], rows)
    history = enough_history(
        first_dates.reindex(close.columns),
        calendar,
        pd.DatetimeIndex(close.index),
        config["min_history"],
    )
    eligible = close.notna() & history
    return members(dollar_volume, eligible, config["universe_size"]), dollar_volume
