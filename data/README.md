# data/

## Snapshots

`python scripts/download_data.py` fills `raw/` and `external/`.

- `raw/kaggle/v3/`: the Kaggle Huge Stock Market Dataset (`Stocks/` and `ETFs/`, SPY included), labelled by dataset version.
- `raw/cboe/<date>/`: VIX, VIX9D, VIX3M and VIX6M, labelled by download date.
- `raw/french/<date>/`: Ken French daily 5 factors and momentum, labelled by download date.
- `external/nyse_calendar/pmc-<version>/`: the NYSE calendar 1990-2025, labelled by the `pandas_market_calendars` version.

Each snapshot has a `manifest.json` with its origin and the size and SHA-256 of every file. It is written to a `.partial` folder and renamed when complete. Existing snapshots are skipped unless `--force` is passed.

## Interim tables

`python scripts/build_interim.py [SOURCE ...]` rebuilds `interim/<source>/<label>/` from the snapshots named in `configs/data.yaml`, and writes what it dropped or changed to `reports/audits/<source>_<label>.json`. Cboe and Ken French serve only their latest files, so a machine without the download date named there uses its newest download of that source and logs a warning; the values before 2016 match.

- `nyse_calendar` gives `sessions`: one row per session with `session`, `market_open` and `market_close` (UTC), and `half_day` (closed before 16:00 New York time).
- `kaggle` gives `prices`, one row per ticker and session for every stock and ETF (`ticker`, `asset_type`, `date`, `open`, `high`, `low`, `close`, `volume`), and `quarantine`, the rows that failed a check with a `reason`. Rows before the calendar starts in 1990 are quarantined because they can't be checked. Prices are never filled, so tickers have missing days. The shared first date 2005-02-25 is a cut-off in the source, not a listing date.
- `cboe` gives `vix`: the VIX, VIX9D, VIX3M and VIX6M closes per session, NA before each series starts.
- `french` gives `factors`: the daily Fama-French five factors and momentum as decimals. They are for evaluation only and must never become a model feature.

Count trading days with `trading_calendar.nth_session_after`, never by row position, since tickers have missing days.

Every interim and processed `.parquet` has a `.csv` copy beside it for reading by eye. The copy stops before the vault start (2016-01-04) and is never read by code.

## Processed tables

`python scripts/build_features.py` writes `processed/features/dev/features.parquet` and its audit `reports/audits/features_dev.json`. It reads only data before the vault start (2016-01-04).

- One row per universe member and signal date from 2010-01-04, with the raw and ranked stock features, `vix`, `vix_vix3m`, the baseline inputs, `excess` (5-day excess log return) and `label`.
- Rows missing any feature, baseline input or label are dropped and counted, never filled. Signal dates 2011-02-10, 2011-02-16 and 2011-02-17 are dropped because of a source-wide gap on 2011-02-17.
- Standardising and interactions are fitted inside each fold, so they are not stored.
