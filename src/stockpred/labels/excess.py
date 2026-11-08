"""Labels: does a stock's log return, open of t+1 to close of t+h, beat the benchmark's?"""

import numpy as np
import pandas as pd

from stockpred.data.trading_calendar import nth_session_after


def window_returns(open_: pd.DataFrame, close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Per signal session t (the panel's rows): the log return from the next session's open to the
    close `horizon` sessions on. NaN when either endpoint has no row; a trade can't enter at an
    open that never happened, so labels never fall back."""
    sessions = pd.DatetimeIndex(close.index)
    entry = open_.reindex(index=nth_session_after(sessions, sessions, 1), columns=close.columns)
    exit_ = close.reindex(nth_session_after(sessions, sessions, horizon))
    return pd.DataFrame(
        np.log(exit_.to_numpy() / entry.to_numpy()), index=sessions, columns=close.columns
    )


def excess_returns(
    open_: pd.DataFrame, close: pd.DataFrame, horizon: int, benchmark: str
) -> pd.DataFrame:
    """Each stock's window return minus the benchmark's over the same window."""
    stock = window_returns(open_, close, horizon)
    return stock.sub(stock[benchmark], axis=0)


def labels(excess: pd.DataFrame) -> pd.DataFrame:
    """1 when the stock strictly beats the benchmark, 0 otherwise, NaN when undefined."""
    return excess.gt(0).astype(float).where(excess.notna())
