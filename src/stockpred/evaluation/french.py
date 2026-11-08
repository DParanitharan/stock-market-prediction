"""Ken French daily factors, for evaluation only (risk-free rate, factor checks of returns).
"""

import io
import itertools
import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from stockpred.data import trading_calendar
from stockpred.data.snapshot import Interim, raw_origin

SOURCE = "french"
FILES = ["F-F_Research_Data_5_Factors_2x3_daily.csv", "F-F_Momentum_Factor_daily.csv"]
COLUMNS = {
    "Mkt-RF": "mkt_rf",
    "SMB": "smb",
    "HML": "hml",
    "RMW": "rmw",
    "CMA": "cma",
    "RF": "rf",
    "Mom": "mom",
}
SENTINELS = [-99.99, -999]


def read_factors(path: Path) -> tuple[pd.DataFrame, str]:
    """One factor file as decimals indexed by date, plus the CRSP release it was built from."""
    text = path.read_text()
    release = re.search(r"(\d{6}) CRSP database", text)
    if release is None:
        raise ValueError(f"{path.name}: no CRSP release in the header")
    # If this stamp is missing, the crash to prevent using unverified data
    lines = text.splitlines()
    # The column row is the first line starting with a comma (the date column has no name).
    # Data rows run from there to the first blank line; the text and footer are skipped.
    header = next(i for i, line in enumerate(lines) if line.startswith(","))
    rows = itertools.takewhile(str.strip, lines[header + 1 :])
    table = pd.read_csv(io.StringIO("\n".join([lines[header], *rows])), index_col=0)
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m%d")
    if not table.index.is_unique:
        raise ValueError(f"{path.name}: duplicate dates")
    table = table.rename(columns=lambda name: COLUMNS[name.strip()])
    return table.mask(table.isin(SENTINELS)) / 100, release.group(1)


def load_factors(folder: Path) -> tuple[pd.DataFrame, str]:
    (five, release), (momentum, momentum_release) = (read_factors(folder / f) for f in FILES)
    if release != momentum_release:
        raise ValueError(f"Files come from different releases: {release}, {momentum_release}")
    factors = five.join(momentum, how="outer", validate="one_to_one")
    return factors.rename_axis("date").reset_index(), release


def build(data_dir: Path, labels: Mapping[str, str]) -> Interim:
    raw = data_dir / "raw" / SOURCE / labels[SOURCE]
    calendar = trading_calendar.snapshot(data_dir, labels)
    sessions = trading_calendar.session_dates(calendar)
    factors, release = load_factors(raw)
    covered = factors["date"].between(sessions[0], sessions[-1])
    audit = {
        "rows": len(factors),
        "first_date": factors["date"].min().strftime("%Y-%m-%d"),
        "last_date": factors["date"].max().strftime("%Y-%m-%d"),
        "missing_values": factors.drop(columns="date").isna().sum().to_dict(),
        "not_nyse_session": int((covered & ~factors["date"].isin(sessions)).sum()),
    }
    origin = {**raw_origin(data_dir, raw, calendar), "crsp_release": release}
    return Interim({"factors": factors}, origin, audit)
