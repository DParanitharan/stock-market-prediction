"""Download each raw data source into its own snapshot folder under the data directory.

Snapshot folders are labelled by whatever determines their content: the dataset version for
Kaggle, the library version for the calendar, and the download date for sources that are
revised over time (Cboe, Ken French).
"""

import shutil
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import kagglehub
import pandas_market_calendars as mcal

from stockpred.data.snapshot import write_snapshot

KAGGLE_VERSION = 3
KAGGLE_HANDLE = (
    f"borismarjanovic/price-volume-data-for-all-us-stocks-etfs/versions/{KAGGLE_VERSION}"
)

URL_SOURCES = {
    "cboe": (
        "https://cdn.cboe.com/api/global/us_indices/daily_prices/",
        ["VIX_History.csv", "VIX9D_History.csv", "VIX3M_History.csv", "VIX6M_History.csv"],
    ),
    "french": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/",
        ["F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"],
    ),
}

# Starts with the VIX history (1990) and runs past the Kaggle data (ends 2017) to leave room
# for the planned post-2017 out-of-time test.
CALENDAR_START, CALENDAR_END = "1990-01-01", "2025-12-31"


def download_url_source(name: str, data_dir: Path, force: bool) -> Path:
    base_url, file_names = URL_SOURCES[name]

    def fill(folder: Path) -> dict[str, Any]:
        for file_name in file_names:
            with urllib.request.urlopen(base_url + file_name, timeout=60) as response:
                (folder / file_name).write_bytes(response.read())
        # Ken French ships one CSV per zip; keep the CSV so readers never need to unzip.
        for zip_path in folder.glob("*.zip"):
            shutil.unpack_archive(zip_path, folder)
            zip_path.unlink()
        return {"base_url": base_url, "files": file_names}

    today = datetime.now(UTC).date().isoformat()
    return write_snapshot(data_dir / "raw" / name / today, fill, force)


def download_kaggle(data_dir: Path, force: bool) -> Path:
    def fill(folder: Path) -> dict[str, Any]:
        kagglehub.dataset_download(KAGGLE_HANDLE, output_dir=str(folder), force_download=True)
        # kagglehub's own download markers, not part of the dataset.
        shutil.rmtree(folder / ".complete", ignore_errors=True)
        # In v3, Data/ is a byte-identical copy of Stocks/ and ETFs/ (all 8,539 SHA-256 match).
        shutil.rmtree(folder / "Data")
        return {
            "kaggle_handle": KAGGLE_HANDLE,
            "kagglehub_version": kagglehub.__version__,
            "dropped": "Data/ (duplicate of Stocks/ and ETFs/)",
        }

    return write_snapshot(data_dir / "raw" / "kaggle" / f"v{KAGGLE_VERSION}", fill, force)


def build_nyse_calendar(data_dir: Path, force: bool) -> Path:
    def fill(folder: Path) -> dict[str, Any]:
        schedule = mcal.get_calendar("NYSE").schedule(CALENDAR_START, CALENDAR_END)
        schedule.to_csv(folder / "nyse_schedule.csv", index_label="session")
        return {
            "pandas_market_calendars": mcal.__version__,
            "start": CALENDAR_START,
            "end": CALENDAR_END,
        }

    target = data_dir / "external" / "nyse_calendar" / f"pmc-{mcal.__version__}"
    return write_snapshot(target, fill, force)


SOURCES: dict[str, Callable[[Path, bool], Path]] = {
    "kaggle": download_kaggle,
    "cboe": partial(download_url_source, "cboe"),
    "french": partial(download_url_source, "french"),
    "calendar": build_nyse_calendar,
}
