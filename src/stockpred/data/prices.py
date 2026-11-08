"""Kaggle daily prices for every stock and ETF. Rows that fail a check go to a quarantine table."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stockpred.data import splits, trading_calendar
from stockpred.data.snapshot import Interim, raw_origin

SOURCE = "kaggle"
FOLDERS = {"Stocks": "stock", "ETFs": "etf"}
PRICE_COLUMNS = ["open", "high", "low", "close"]
DTYPES = {
    "Date": "str",
    **dict.fromkeys(["Open", "High", "Low", "Close"], "float64"),
    "Volume": "int64",
    "OpenInt": "int64",
}
BENCHMARK = "spy"
LARGE_MOVE = 0.5  # reported only, never dropped or clipped


def _read_ticker(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=DTYPES)
    table["Date"] = pd.to_datetime(table["Date"], format="%Y-%m-%d")
    return table


def load_prices(kaggle_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """All non-empty ticker files in one table, plus the names of the empty files.

    The ticker is the file name without `.us.txt`, kept exactly: `agm-a` and `agm_a` differ.
    """
    frames, tickers, type_codes, empty = [], [], [], []
    for code, folder in enumerate(FOLDERS):
        for path in sorted((kaggle_dir / folder).glob("*.us.txt")):
            if path.stat().st_size == 0:
                empty.append(f"{folder}/{path.name}")
                continue
            frames.append(_read_ticker(path))
            tickers.append(path.name.removesuffix(".us.txt"))
            type_codes.append(code)

    lengths = [len(f) for f in frames]
    prices = pd.concat(frames, ignore_index=True)
    if (prices.pop("OpenInt") != 0).any():
        raise ValueError("OpenInt is not 0 everywhere, so it can't be dropped unchecked")
    # mathematically verifies that every single row is exactly zero
    prices.columns = prices.columns.str.lower()
    # Categorical codes keep 17M ticker labels small in memory.
    ticker = pd.Categorical.from_codes(
        np.repeat(np.arange(len(tickers)), lengths), pd.Index(tickers)
    )
    asset_type = pd.Categorical.from_codes(
        np.repeat(type_codes, lengths), pd.Index(FOLDERS.values())
    )
    prices = pd.concat([pd.DataFrame({"ticker": ticker, "asset_type": asset_type}), prices], axis=1)
    return prices.sort_values(["ticker", "date"], ignore_index=True), empty
    # converts the ticker and asset type columns into "Categorical"
    # memory-saving codes, attaches them to the main table,
    # sorts the entire database by ticker and date, and returns it.


def quarantine(
    prices: pd.DataFrame, sessions: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off rows that fail a check. `reason` names every check the row fails."""
    covered = prices["date"].between(sessions[0], sessions[-1])
    failed = pd.DataFrame(
        {
            "outside_calendar": ~covered,
            "not_nyse_session": covered & ~prices["date"].isin(sessions),
            "non_positive_price": (prices[PRICE_COLUMNS] <= 0).any(axis=1),
            "negative_volume": prices["volume"] < 0,
            "duplicate_ticker_date": prices.duplicated(["ticker", "date"], keep=False),
            "high_below_open_or_close": prices["high"] < prices[["open", "close"]].max(axis=1),
            "low_above_open_or_close": prices["low"] > prices[["open", "close"]].min(axis=1),
        }
        # create a grid of true/false tests for every single row in the database
    )
    bad = failed.any(axis=1)
    names = pd.Series(failed.columns + ",", index=failed.columns)
    reason = failed[bad].dot(names).str.rstrip(",")  # e.g. "a,b"
    quarantined = prices[bad].assign(reason=reason)
    return prices[~bad].reset_index(drop=True), quarantined.reset_index(drop=True)
    # split the database into two pristine tables:
    # the clean prices and the quarantined prices


def missing_sessions(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """Per ticker, the sessions between its first and last row that have no row."""
    span = prices.groupby("ticker", observed=True)["date"].agg(["min", "max", "size"])
    first = sessions.get_indexer(pd.DatetimeIndex(span["min"]))
    last = sessions.get_indexer(pd.DatetimeIndex(span["max"]))
    return pd.Series(last - first + 1 - span["size"].to_numpy(), index=span.index)


def large_moves(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Close-to-close moves above LARGE_MOVE between rows on consecutive sessions."""
    position = pd.Series(sessions.get_indexer(pd.DatetimeIndex(prices["date"])), index=prices.index)
    previous = (
        pd.DataFrame({"position": position, "close": prices["close"]})
        .groupby(prices["ticker"], observed=True)
        .shift()
    )
    move = prices["close"] / previous["close"] - 1
    # Only the previous session counts, never a row from before a missing day.
    large = (position - previous["position"] == 1) & (move.abs() > LARGE_MOVE)
    return prices.loc[large, ["ticker", "date", "close"]].assign(move=move[large])
    # critical for understanding the "outlier" behavior


def _dates(values: pd.Series | pd.Index) -> list[str]:
    return list(pd.DatetimeIndex(values).strftime("%Y-%m-%d"))


def _audit(
    rows_read: int,
    clean: pd.DataFrame,
    quarantined: pd.DataFrame,
    empty: list[str],
    sessions: pd.DatetimeIndex,
    vault: pd.Timestamp,
) -> dict[str, Any]:
    last_dates = clean.groupby("ticker", observed=True)["date"].max()
    early = last_dates[last_dates < last_dates.max()]
    gaps = missing_sessions(clean, sessions)
    spy = clean.loc[clean["ticker"] == BENCHMARK, "date"]
    spy_sessions = sessions[(sessions >= spy.min()) & (sessions <= spy.max())]
    # Rows from the vault are checked for errors, but their returns are never studied.
    moves = large_moves(clean[clean["date"] < vault], sessions)
    largest = moves.loc[moves["move"].abs().nlargest(20).index]
    first_dates = clean.groupby("ticker", observed=True)["date"].min().value_counts().head(3)
    return {
        "rows_read": rows_read,
        "rows_kept": len(clean),
        "rows_quarantined": len(quarantined),
        # A row failing several checks is counted under each one.
        "quarantined_by_check": quarantined["reason"]
        .str.split(",")
        .explode()
        .value_counts()
        .to_dict(),
        "empty_files": empty,
        "openint": "0 in every row, dropped",
        "zero_volume_rows_kept": int((clean["volume"] == 0).sum()),
        # A shared first date is a cut-off in the source, not real listing dates.
        "most_common_first_dates": dict(
            zip(_dates(first_dates.index), first_dates.tolist(), strict=True)
        ),
        "tickers_ending_before_last_date": dict(zip(early.index, _dates(early), strict=True)),
        "missing_sessions": {
            "total": int(gaps.sum()),
            "tickers_with_gaps": int((gaps > 0).sum()),
            "worst": gaps.nlargest(10).to_dict(),
        },
        "spy_missing_sessions": _dates(spy_sessions.difference(pd.DatetimeIndex(spy))),
        "large_moves": {
            "before": vault.strftime("%Y-%m-%d"),
            "threshold": LARGE_MOVE,
            "count": len(moves),
            "by_year": moves["date"].dt.year.value_counts().sort_index().to_dict(),
            "largest": [
                {"ticker": t, "date": d, "move": round(m, 4)}
                for t, d, m in zip(
                    largest["ticker"], _dates(largest["date"]), largest["move"], strict=True
                )
            ],
        },
    }


def build(data_dir: Path, labels: Mapping[str, str]) -> Interim:
    raw = data_dir / "raw" / SOURCE / labels[SOURCE]
    calendar = trading_calendar.snapshot(data_dir, labels)
    sessions = trading_calendar.session_dates(calendar)
    prices, empty = load_prices(raw)
    clean, quarantined = quarantine(prices, sessions)
    audit = _audit(len(prices), clean, quarantined, empty, sessions, splits.vault_start(sessions))
    tables = {"prices": clean, "quarantine": quarantined}
    return Interim(tables, raw_origin(data_dir, raw, calendar), audit)
