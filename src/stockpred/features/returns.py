"""Stock features: non-overlapping log-return segments, volatility, and the per-session rank."""

from typing import Any

import pandas as pd

from stockpred.features.panel import log, to_long


def segment(close: pd.DataFrame, start: int, end: int, lookback: int) -> pd.DataFrame:
    """Log return from the close `end` sessions back to the close `start - 1` sessions back. An
    endpoint without a row falls back to the last close at most `lookback` sessions earlier."""
    log_close = log(close).ffill(limit=lookback)
    return log_close.shift(start - 1) - log_close.shift(end)


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Log returns between consecutive sessions only; NaN across a session without a row."""
    return log(close).diff()


def volatility(close: pd.DataFrame, window: int, min_returns: int) -> pd.DataFrame:
    return daily_returns(close).rolling(window, min_periods=min_returns).std()


def rank_by_date(values: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Rank across the tickers in `mask` each session, scaled to [-1, 1]; ties share the average."""
    kept = values.where(mask)
    ranks = kept.rank(axis=1, method="average")
    return (ranks - 1).mul(2).div(kept.count(axis=1) - 1, axis=0) - 1


def stock_features(
    close: pd.DataFrame, dollar_volume: pd.DataFrame, mask: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Raw and ranked features, one row per (session, ticker) in `mask`."""
    lookback = config["max_lookback"]
    raw = {f"ret_{a}_{b}": segment(close, a, b, lookback) for a, b in config["segments"]}
    raw["volatility"] = volatility(
        close, config["volatility_window"], config["min_volatility_returns"]
    )
    raw["log_dollar_volume"] = log(dollar_volume)
    ranked = {f"{name}_rank": rank_by_date(frame, mask) for name, frame in raw.items()}
    return to_long(raw | ranked, mask)
