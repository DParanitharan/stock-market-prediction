"""Calendar-aligned panels: one row per session, one column per ticker."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from stockpred.utils.paths import CONFIG_DIR


def settings(path: Path = CONFIG_DIR / "features.yaml") -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


def wide(prices: pd.DataFrame, sessions: pd.DatetimeIndex, column: str) -> pd.DataFrame:
    """`column` by session and ticker, NaN where a ticker has no row. Shifting a panel by one row
    moves one session on the calendar, never one row of a ticker."""
    table = prices.pivot(index="date", columns="ticker", values=column)
    table = table.reindex(sessions).dropna(axis=1, how="all")
    table.columns = pd.Index(table.columns.astype(str), name="ticker")
    return table


def log(frame: pd.DataFrame) -> pd.DataFrame:
    """Natural log keeping the frame; zero gives -inf, its true value."""
    with np.errstate(divide="ignore"):
        return pd.DataFrame(np.log(frame.to_numpy()), index=frame.index, columns=frame.columns)


def to_long(frames: dict[str, pd.DataFrame], mask: pd.DataFrame) -> pd.DataFrame:
    """One row per True cell of `mask` with each frame's value there; frames have mask's shape."""
    rows, cols = np.nonzero(mask.to_numpy(dtype=bool))
    table = pd.DataFrame({"date": mask.index[rows], "ticker": mask.columns[cols]})
    for name, frame in frames.items():
        table[name] = frame.reindex_like(mask).to_numpy()[rows, cols]
    return table
