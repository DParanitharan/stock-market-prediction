"""Build the interim layer: one Parquet snapshot and one audit per source."""

from collections.abc import Callable, Mapping
from pathlib import Path

from stockpred.data import prices, splits, trading_calendar, vix
from stockpred.data.snapshot import Interim, write_interim
from stockpred.evaluation import french

STEPS: dict[str, Callable[[Path, Mapping[str, str]], Interim]] = {
    trading_calendar.SOURCE: trading_calendar.build,
    prices.SOURCE: prices.build,
    vix.SOURCE: vix.build,
    french.SOURCE: french.build,
}
# Maps string to the function that knows how to build it


def build_interim(source: str, labels: Mapping[str, str], data_dir: Path, audit_dir: Path) -> Path:
    label = labels[source]
    calendar = trading_calendar.session_dates(trading_calendar.snapshot(data_dir, labels))
    return write_interim(
        data_dir / "interim" / source / label,
        STEPS[source](data_dir, labels),
        audit_dir / f"{source}_{label}.json",
        splits.vault_start(calendar),
    )
