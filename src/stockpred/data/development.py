"""Development data: the interim tables cut before the vault start, so vault rows never load."""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

from stockpred.data import splits
from stockpred.data.prices import BENCHMARK
from stockpred.data.snapshot import snapshot_label
from stockpred.features.panel import wide
from stockpred.utils.paths import DATA_DIR

PANEL_START = "2008-01-02"  # covers the 2009 warm-up of the 250-session segment


class Development(NamedTuple):
    calendar: pd.DatetimeIndex  # every session, dates only
    vault: pd.Timestamp
    sessions: pd.DataFrame  # calendar rows before the vault
    prices: pd.DataFrame  # long, every ticker, before the vault
    vix: pd.DataFrame
    close: pd.DataFrame  # wide panels of stocks plus the benchmark, from PANEL_START
    open_: pd.DataFrame
    volume: pd.DataFrame
    first_dates: pd.Series


def interim(source: str, table: str) -> Path:
    return DATA_DIR / "interim" / source / snapshot_label(source, DATA_DIR) / f"{table}.parquet"


def check_before_vault(vault: pd.Timestamp, *dates: pd.Series | pd.Index) -> None:
    if any((pd.DatetimeIndex(d) >= vault).any() for d in dates):
        raise ValueError("A development input has dates in the vault")


def panels(
    prices: pd.DataFrame, dates: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Close, open and volume of the stocks plus the benchmark from PANEL_START, and every
    ticker's first date over all the rows given."""
    recent = prices[prices["date"] >= PANEL_START]
    kept = recent[(recent["asset_type"] == "stock") | (recent["ticker"] == BENCHMARK)]
    dates = dates[dates >= pd.Timestamp(PANEL_START)]
    close, open_, volume = (wide(kept, dates, c) for c in ("close", "open", "volume"))
    first_dates = prices.groupby("ticker", observed=True)["date"].min()
    first_dates.index = first_dates.index.astype(str)
    return close, open_, volume, first_dates


def load() -> Development:
    path = interim("nyse_calendar", "sessions")
    calendar = pd.DatetimeIndex(pd.read_parquet(path, columns=["session"])["session"])
    vault = splits.vault_start(calendar)
    sessions = splits.read_development(path, calendar, "session")
    prices = splits.read_development(interim("kaggle", "prices"), calendar)
    vix = splits.read_development(interim("cboe", "vix"), calendar)
    check_before_vault(vault, sessions["session"], prices["date"], vix["date"])
    dates = pd.DatetimeIndex(sessions["session"])
    return Development(calendar, vault, sessions, prices, vix, *panels(prices, dates))
