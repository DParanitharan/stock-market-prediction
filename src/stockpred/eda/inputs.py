"""Development data for EDA, built once. Nothing dated from the vault start (2016-01-04) is read."""

from typing import Any, NamedTuple

import pandas as pd
import yaml

from stockpred.data import development, splits
from stockpred.features.panel import settings
from stockpred.features.table import member_rows
from stockpred.utils.paths import CONFIG_DIR


class Study(NamedTuple):
    calendar: pd.DatetimeIndex  # every session, dates only
    vault: pd.Timestamp
    sessions: pd.DataFrame  # calendar rows before the vault
    prices: pd.DataFrame  # long, every ticker, before the vault
    close: pd.DataFrame  # wide panels of stocks plus the benchmark, from 2008-01-02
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


def load() -> Study:
    data = development.load()
    config = settings()
    split_config = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    start = splits.year_start(data.calendar, split_config["train_start_year"])
    members, dollar_volume, excess, features = member_rows(
        data.close,
        data.open_,
        data.volume,
        data.first_dates,
        data.calendar,
        config,
        split_config["horizon"],
        start,
    )
    return Study(
        data.calendar,
        data.vault,
        data.sessions,
        data.prices,
        data.close,
        data.open_,
        data.volume,
        data.first_dates,
        members,
        dollar_volume,
        excess,
        features,
        data.vix,
        splits.make_folds(data.calendar),
        config,
    )
