"""Cboe VIX closes (VIX, VIX9D, VIX3M, VIX6M), one row per NYSE session."""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from stockpred.data import trading_calendar
from stockpred.data.snapshot import Interim, raw_origin

SOURCE = "cboe"
FILES = {
    "vix": "VIX_History.csv",
    "vix9d": "VIX9D_History.csv",
    "vix3m": "VIX3M_History.csv",
    "vix6m": "VIX6M_History.csv",
}


def read_close(path: Path) -> pd.Series:
    raw = pd.read_csv(path, usecols=["DATE", "CLOSE"], dtype={"DATE": "str", "CLOSE": "float64"})
    # Cboe writes MM/DD/YYYY; the explicit format stops 03/04 being read as 3 April.
    # Americans write dates backwards, and the world suffers for it.
    close = pd.Series(raw["CLOSE"].to_numpy(), pd.to_datetime(raw["DATE"], format="%m/%d/%Y"))
    if not close.index.is_unique:
        raise ValueError(f"{path.name}: duplicate dates")
    if not (close > 0).all():
        raise ValueError(f"{path.name}: missing or non-positive closes")
    return close
    # crashes the pipeline if Cboe accidentally published the same date twice,
    # or if the VIX price is missing, zero, or negative


def load_vix(folder: Path, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Closes side by side, NA before a series starts. Returns the table and the dropped dates."""
    vix = pd.concat({name: read_close(folder / file) for name, file in FILES.items()}, axis=1)
    # Align all four files by date
    vix = vix.sort_index()
    covered = (vix.index >= sessions[0]) & (vix.index <= sessions[-1])
    dropped = {
        # Remove data before or after the calendar (1990-2025)
        "outside_calendar": vix.index[~covered],
        # Remove data on NYSE holidays
        "not_nyse_session": vix.index[covered & ~vix.index.isin(sessions)],
    }
    kept = vix[vix.index.isin(sessions)].rename_axis("date").reset_index()
    return kept, {k: list(pd.DatetimeIndex(v).strftime("%Y-%m-%d")) for k, v in dropped.items()}


def build(data_dir: Path, labels: Mapping[str, str]) -> Interim:
    raw = data_dir / "raw" / SOURCE / labels[SOURCE]
    calendar = trading_calendar.snapshot(data_dir, labels)
    sessions = trading_calendar.session_dates(calendar)
    vix, dropped = load_vix(raw, sessions)
    starts = {name: vix["date"][vix[name].notna()].min() for name in FILES}
    span = sessions[(sessions >= vix["date"].min()) & (sessions <= vix["date"].max())]
    audit = {
        "rows_kept": len(vix),
        "sessions_without_a_row": list(
            span.difference(pd.DatetimeIndex(vix["date"])).strftime("%Y-%m-%d")
        ),
        "rows_dropped_outside_calendar": len(dropped["outside_calendar"]),
        "dropped_not_nyse_session": dropped["not_nyse_session"],
        "first_date": {name: start.strftime("%Y-%m-%d") for name, start in starts.items()},
        # Gaps after a series has started; before its start NA is expected.
        "missing_after_first_date": {
            name: int(vix.loc[vix["date"] >= starts[name], name].isna().sum()) for name in FILES
        },
    }
    return Interim({"vix": vix}, raw_origin(data_dir, raw, calendar), audit)
