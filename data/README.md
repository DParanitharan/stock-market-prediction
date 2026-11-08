# data/

## Snapshots

`python scripts/download_data.py` fills `raw/` and `external/`.

- `raw/kaggle/v3/`: the Kaggle Huge Stock Market Dataset (`Stocks/` and `ETFs/`, SPY included), labelled by dataset version.
- `raw/cboe/<date>/`: VIX, VIX9D, VIX3M and VIX6M, labelled by download date.
- `raw/french/<date>/`: Ken French daily 5 factors and momentum, labelled by download date.
- `external/nyse_calendar/pmc-<version>/`: the NYSE calendar 1990-2025, labelled by the `pandas_market_calendars` version.

Each snapshot has a `manifest.json` with its origin and the size and SHA-256 of every file. It is written to a `.partial` folder and renamed when complete. Existing snapshots are skipped unless `--force` is passed.

## Interim tables

`python scripts/build_interim.py [SOURCE ...]` rebuilds `interim/<source>/<label>/` from the snapshots named in `configs/data.yaml`, and writes what it dropped or changed to `reports/audits/<source>_<label>.json`.

`nyse_calendar` gives `sessions`: one row per session with `session`, `market_open` and `market_close` (UTC), and `half_day` (closed before 16:00 New York time).

Count trading days with `trading_calendar.nth_session_after`, never by row position, since tickers have missing days.
