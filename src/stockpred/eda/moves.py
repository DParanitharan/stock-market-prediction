"""Parts 4 and 5: the missing benchmark session, and daily moves over 50%."""

import numpy as np
import pandas as pd


def missing_benchmark_dates(
    window: pd.DataFrame, benchmark: str, signal_dates: pd.DatetimeIndex
) -> pd.DatetimeIndex:
    """Signal dates where the benchmark's window return is undefined but some stock's is not."""
    rows = window.reindex(signal_dates)
    undefined = rows[benchmark].isna() & rows.drop(columns=benchmark).notna().any(axis=1)
    return pd.DatetimeIndex(signal_dates[undefined.to_numpy()])


def rows_per_session(close: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    return close.reindex(dates).notna().sum(axis=1)


def large_moves(
    close: pd.DataFrame,
    threshold: float = 0.5,
    later: int = 2,
    reversal: float = 0.8,
    tolerance: float = 0.02,
) -> pd.DataFrame:
    """Close-to-close moves above `threshold` between consecutive sessions, each classed as
    decimal_shift (price ratio within `tolerance` of a power of 10); spike (at least `reversal`
    of the log move undone within `later` sessions, or the move takes the price back to where it
    was up to `later` sessions before the previous one); not_checkable (fewer than `later`
    sessions left before the vault); or other."""
    ratio = close / close.shift(1)
    rows, cols = np.nonzero(((ratio - 1).abs() > threshold).to_numpy())
    log_move = np.log(ratio.to_numpy()[rows, cols])
    log_close = np.log(close.to_numpy())
    here = log_close[rows, cols]
    steps = range(1, later + 1)
    ahead = np.stack([here - log_close[np.minimum(rows + j, len(close) - 1), cols] for j in steps])
    behind = np.stack([np.abs(here - log_close[np.maximum(rows - 1 - j, 0), cols]) for j in steps])
    undone = (ahead * np.sign(log_move) >= reversal * np.abs(log_move)).any(axis=0)
    back = (behind <= (1 - reversal) * np.abs(log_move)).any(axis=0)
    power = np.log10(ratio.to_numpy()[rows, cols])
    shift = (np.round(power) != 0) & (np.abs(power - np.round(power)) < np.log10(1 + tolerance))
    checkable = rows + later < len(close)
    kind = np.select(
        [shift, back, ~checkable, undone],
        ["decimal_shift", "spike", "not_checkable", "spike"],
        "other",
    )
    return pd.DataFrame(
        {
            "date": close.index[rows],
            "ticker": close.columns[cols],
            "move": np.exp(log_move) - 1,
            "kind": kind,
        }
    )


def rows_touched(moves: pd.DataFrame, mask: pd.DataFrame, window: int) -> float:
    """Share of masked rows whose last `window` sessions include one of `moves`."""
    hit = pd.DataFrame(False, index=mask.index, columns=mask.columns)
    for ticker, dates in moves.groupby("ticker")["date"]:
        hit.loc[pd.DatetimeIndex(dates), ticker] = True
    touched = hit.astype(float).rolling(window, min_periods=1).max().astype(bool)
    return float((touched & mask).to_numpy().sum() / mask.to_numpy().sum())


def feature_effect(moves: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """The raw one-day return of each move on a member row, as a cross-sectional robust z-score
    next to its rank, by kind."""
    daily = features.groupby("date")["ret_1_1"]
    centre = daily.transform("median")
    spread = 1.4826 * (features["ret_1_1"] - centre).abs().groupby(features["date"]).transform(
        "median"
    )
    scored = features.assign(raw_z=(features["ret_1_1"] - centre) / spread)
    joined = moves.merge(scored, on=["date", "ticker"])
    return joined.groupby("kind").agg(
        moves=("raw_z", "size"),
        median_abs_raw_z=("raw_z", lambda z: z.abs().median()),
        max_abs_raw_z=("raw_z", lambda z: z.abs().max()),
        max_abs_rank=("ret_1_1_rank", lambda r: r.abs().max()),
    )
