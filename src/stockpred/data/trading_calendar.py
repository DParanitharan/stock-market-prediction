"""NYSE sessions and session counting. Not named `calendar`, which would shadow the stdlib."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from stockpred.data.snapshot import Interim, raw_origin

SOURCE = "nyse_calendar"
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S%z"


def load_sessions(path: Path) -> pd.DataFrame:
    """One row per session. `half_day`: closed before 16:00 New York time (not UTC, which
    shifts with daylight saving)."""
    raw = pd.read_csv(path, dtype=str)
    sessions = pd.DataFrame(
        {
            "session": pd.to_datetime(raw["session"], format="%Y-%m-%d"),
            "market_open": pd.to_datetime(raw["market_open"], format=TIMESTAMP_FORMAT, utc=True),
            "market_close": pd.to_datetime(raw["market_close"], format=TIMESTAMP_FORMAT, utc=True),
        }
    )
    sessions["half_day"] = sessions["market_close"].dt.tz_convert("America/New_York").dt.hour < 16
    # convert to NY time to check for half days, since the UTC close shifts with daylight saving

    if not (sessions["session"].is_monotonic_increasing and sessions["session"].is_unique):
        raise ValueError("Sessions must be unique and sorted")
    if not (sessions["market_open"] < sessions["market_close"]).all():
        raise ValueError("Every session must open before it closes")
    return sessions


def nth_session_after(
    sessions: pd.DatetimeIndex, dates: pd.DatetimeIndex, n: int
) -> pd.DatetimeIndex:
    """n-th session strictly after each date, counted on the calendar, not on a ticker's rows.
    NaT when outside the calendar. `sessions` must be sorted and unique."""
    if n < 1:
        raise ValueError("n must be at least 1")  # Cannot use negative days into the future
    positions = sessions.searchsorted(dates, side="right") + (n - 1)
    # find exactly where that day sits in your master calendar, and then
    # skips forward n trading days to find the index position of the
    # future date
    outside = (positions >= len(sessions)) | (dates < sessions[0])
    picked = sessions[np.minimum(positions, len(sessions) - 1)]
    return pd.DatetimeIndex(picked.where(~outside))


def snapshot(data_dir: Path, labels: Mapping[str, str]) -> Path:
    return data_dir / "external" / SOURCE / labels[SOURCE]


def session_dates(snapshot: Path) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(load_sessions(snapshot / "nyse_schedule.csv")["session"])


def build(data_dir: Path, labels: Mapping[str, str]) -> Interim:
    raw = snapshot(data_dir, labels)
    sessions = load_sessions(raw / "nyse_schedule.csv")
    dates = sessions["session"].dt.strftime("%Y-%m-%d")
    audit = {
        "sessions": len(sessions),
        "first_session": dates.iloc[0],
        "last_session": dates.iloc[-1],
        "half_days": dates[sessions["half_day"]].tolist(),
    }
    return Interim({"sessions": sessions}, raw_origin(data_dir, raw), audit)
