"""Walk-forward folds of signal dates.

A signal date t is in block [start, end) if t >= start and label_end(t) < end, where label_end(t)
is the `horizon`-th session after t. Every fold trains from the same start and scores only later
dates, so no training label overlaps a scored one and no separate embargo is needed.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import yaml

from stockpred.data.trading_calendar import nth_session_after
from stockpred.utils.paths import CONFIG_DIR


class Fold(NamedTuple):
    name: str
    train: pd.DatetimeIndex  # signal dates
    scored: pd.DatetimeIndex


def year_start(sessions: pd.DatetimeIndex, year: int) -> pd.Timestamp:
    """First Monday session of `year`."""
    return sessions[(sessions.year == year) & (sessions.day_of_week == 0)][0]


def vault_start(
    sessions: pd.DatetimeIndex, config_path: Path = CONFIG_DIR / "splits.yaml"
) -> pd.Timestamp:
    """First vault date. No analysis or report may use returns from this date on."""
    return year_start(sessions, yaml.safe_load(config_path.read_text())["vault_years"][0])


def read_development(path: Path, sessions: pd.DatetimeIndex, column: str = "date") -> pd.DataFrame:
    """A Parquet table without its vault rows. The filter runs while reading, so they never load."""
    return pd.read_parquet(path, filters=[(column, "<", vault_start(sessions))])


def signal_block(
    sessions: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp, horizon: int
) -> pd.DatetimeIndex:
    label_end = nth_session_after(sessions, sessions, horizon)
    return sessions[(sessions >= start) & (label_end < end)]


def make_folds(
    sessions: pd.DatetimeIndex,
    # False hides the vault folds, which score 2016-2017
    include_vault: bool = False,
    config_path: Path = CONFIG_DIR / "splits.yaml",
) -> list[Fold]:
    """Folds 1-3; the vault folds (final, refit) only with `include_vault=True`."""
    config = yaml.safe_load(config_path.read_text())
    train_start = year_start(sessions, config["train_start_year"])
    starts = [year_start(sessions, y) for y in config["validation_years"] + config["vault_years"]]
    vault_end = pd.Timestamp(config["last_price_date"]) + pd.Timedelta(days=1)  # exclusive
    block = partial(signal_block, sessions, horizon=config["horizon"])

    def fold(name: str, start: pd.Timestamp, end: pd.Timestamp) -> Fold:
        return Fold(name, block(train_start, start), block(start, end))

    n = len(config["validation_years"])
    folds = [fold(f"fold_{i + 1}", starts[i], starts[i + 1]) for i in range(n)]
    if include_vault:
        folds += [fold("final", starts[n], vault_end), fold("refit", starts[n + 1], vault_end)]
    return folds
