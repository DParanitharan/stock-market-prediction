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

- `nyse_calendar` gives `sessions`: one row per session with `session`, `market_open` and `market_close` (UTC), and `half_day` (closed before 16:00 New York time).
- `kaggle` gives `prices`, one row per ticker and session for every stock and ETF (`ticker`, `asset_type`, `date`, `open`, `high`, `low`, `close`, `volume`), and `quarantine`, the rows that failed a check with a `reason`. Rows before the calendar starts in 1990 are quarantined because they can't be checked. Prices are never filled, so tickers have missing days. The shared first date 2005-02-25 is a cut-off in the source, not a listing date.
- `cboe` gives `vix`: the VIX, VIX9D, VIX3M and VIX6M closes per session, NA before each series starts.
- `french` gives `factors`: the daily Fama-French five factors and momentum as decimals. They are for evaluation only and must never become a model feature.

Count trading days with `trading_calendar.nth_session_after`, never by row position, since tickers have missing days.
