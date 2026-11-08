"""Development data for EDA, built once. Nothing dated from the vault start (2016-01-04) is read."""

from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import yaml

from stockpred.data import splits
from stockpred.data.prices import BENCHMARK
from stockpred.features.panel import settings, to_long, wide
from stockpred.features.returns import stock_features
from stockpred.features.universe import universe
from stockpred.labels.excess import excess_returns, labels
from stockpred.utils.paths import CONFIG_DIR, DATA_DIR

PANEL_START = "2008-01-02"  # covers the 2009 warm-up of the 250-session segment


class Study(NamedTuple):
    calendar: pd.DatetimeIndex  # every session, dates only
    vault: pd.Timestamp
    sessions: pd.DataFrame  # calendar rows before the vault
    prices: pd.DataFrame  # long, every ticker, before the vault
    close: pd.DataFrame  # wide panels of stocks plus the benchmark, from PANEL_START
    open_: pd.DataFrame
    volume: pd.DataFrame
    first_dates: pd.Series
    members: pd.DataFrame  # universe, signal sessions only
    dollar_volume: pd.DataFrame
    excess: pd.DataFrame
    features: pd.DataFrame  # one row per member, with excess return and label
    vix: pd.DataFrame
    folds: list[splits.Fold]
    config: dict[str, Any]


def interim(source: str, table: str) -> Path:
    labels_ = yaml.safe_load((CONFIG_DIR / "data.yaml").read_text())
    return Path(DATA_DIR / "interim" / source / labels_[source] / f"{table}.parquet")


def check_before_vault(vault: pd.Timestamp, *dates: pd.Series | pd.Index) -> None:
    if any((pd.DatetimeIndex(d) >= vault).any() for d in dates):
        raise ValueError("An EDA input has dates in the vault")


def load() -> Study:
    path = interim("nyse_calendar", "sessions")
    calendar = pd.DatetimeIndex(pd.read_parquet(path, columns=["session"])["session"])
    vault = splits.vault_start(calendar)
    sessions = splits.read_development(path, calendar, "session")
    prices = splits.read_development(interim("kaggle", "prices"), calendar)
    vix = splits.read_development(interim("cboe", "vix"), calendar)
    check_before_vault(vault, sessions["session"], prices["date"], vix["date"])

    config = settings()
    split_config = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    dates = pd.DatetimeIndex(sessions["session"])
    dates = dates[dates >= pd.Timestamp(PANEL_START)]
    recent = prices[prices["date"] >= PANEL_START]
    kept = recent[(recent["asset_type"] == "stock") | (recent["ticker"] == BENCHMARK)]
    close, open_, volume = (wide(kept, dates, c) for c in ("close", "open", "volume"))
    stocks = close.columns.drop(BENCHMARK)
    first_dates = prices.groupby("ticker", observed=True)["date"].min()
    first_dates.index = first_dates.index.astype(str)

    members, dollar_volume = universe(close[stocks], volume[stocks], first_dates, calendar, config)
    members.loc[members.index < splits.year_start(calendar, split_config["train_start_year"])] = (
        False
    )
    excess = excess_returns(open_, close, split_config["horizon"], BENCHMARK)[stocks]
    features = stock_features(close[stocks], dollar_volume, members, config)
    target = to_long({"excess": excess, "label": labels(excess)}, members)
    features[["excess", "label"]] = target[["excess", "label"]].to_numpy()
    return Study(
        calendar,
        vault,
        sessions,
        prices,
        close,
        open_,
        volume,
        first_dates,
        members,
        dollar_volume,
        excess,
        features,
        vix,
        splits.make_folds(calendar),
        config,
    )
