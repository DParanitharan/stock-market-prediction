from pathlib import Path

import pandas as pd
import pytest

from stockpred.data.vix import FILES, load_vix, read_close

HEADER = "DATE,OPEN,HIGH,LOW,CLOSE"
SESSIONS = pd.DatetimeIndex(["2013-03-01", "2013-03-04", "2013-03-05"])


def _write(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join([HEADER, *rows]) + "\n")
    return path


def test_dates_are_read_month_first(tmp_path: Path) -> None:
    close = read_close(_write(tmp_path / "v.csv", ["03/04/2013,1,1,1,14.5"]))

    assert close.index[0] == pd.Timestamp("2013-03-04")


@pytest.mark.parametrize(
    "rows",
    [
        ["03/04/2013,1,1,1,14.5", "03/04/2013,1,1,1,14.6"],  # duplicate date
        ["03/04/2013,1,1,1,0"],  # non-positive close
        ["03/04/2013,1,1,1,"],  # missing close
        ["31/12/2012,1,1,1,14.5"],  # day-first date
    ],
)
def test_bad_files_are_rejected(tmp_path: Path, rows: list[str]) -> None:
    with pytest.raises(ValueError):
        read_close(_write(tmp_path / "v.csv", rows))


def test_closes_join_on_sessions_with_na_before_a_series_starts(tmp_path: Path) -> None:
    rows = [
        "03/01/2013,1,1,1,15",
        "03/02/2013,1,1,1,16",
        "03/04/2013,1,1,1,17",
        "01/02/2026,1,1,1,9",
    ]
    for name, file in FILES.items():
        _write(tmp_path / file, rows if name == "vix" else ["03/04/2013,1,1,1,18"])

    vix, dropped = load_vix(tmp_path, SESSIONS)

    assert vix["date"].tolist() == [pd.Timestamp("2013-03-01"), pd.Timestamp("2013-03-04")]
    assert vix["vix"].tolist() == [15, 17]
    assert vix["vix9d"].isna().tolist() == [True, False]  # NA, never 0 or back-filled
    assert dropped == {"outside_calendar": ["2026-01-02"], "not_nyse_session": ["2013-03-02"]}
