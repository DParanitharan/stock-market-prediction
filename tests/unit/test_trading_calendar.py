from pathlib import Path

import pandas as pd
import pytest

from stockpred.data.trading_calendar import load_sessions, nth_session_after

HEADER = "session,market_open,market_close\n"


def _schedule(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "nyse_schedule.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n")
    return path


def test_half_day_is_decided_in_new_york_time(tmp_path: Path) -> None:
    rows = [
        "2013-01-02,2013-01-02 14:30:00+00:00,2013-01-02 21:00:00+00:00",  # 16:00 EST, full
        "2013-07-03,2013-07-03 13:30:00+00:00,2013-07-03 17:00:00+00:00",  # 13:00 EDT, half
        # 16:00 EDT is 20:00 UTC: a rule on the UTC hour would wrongly call this a half day.
        "2013-07-05,2013-07-05 13:30:00+00:00,2013-07-05 20:00:00+00:00",
        "2013-11-29,2013-11-29 14:30:00+00:00,2013-11-29 18:00:00+00:00",  # 13:00 EST, half
    ]
    sessions = load_sessions(_schedule(tmp_path, rows))

    assert sessions["half_day"].tolist() == [False, True, False, True]
    assert sessions["session"].iloc[1] == pd.Timestamp("2013-07-03")


@pytest.mark.parametrize(
    "rows",
    [
        [  # unsorted
            "2013-01-03,2013-01-03 14:30:00+00:00,2013-01-03 21:00:00+00:00",
            "2013-01-02,2013-01-02 14:30:00+00:00,2013-01-02 21:00:00+00:00",
        ],
        [  # duplicated
            "2013-01-02,2013-01-02 14:30:00+00:00,2013-01-02 21:00:00+00:00",
            "2013-01-02,2013-01-02 14:30:00+00:00,2013-01-02 21:00:00+00:00",
        ],
        ["2013-01-02,2013-01-02 21:00:00+00:00,2013-01-02 14:30:00+00:00"],  # closes before open
    ],
)
def test_invalid_schedules_are_rejected(tmp_path: Path, rows: list[str]) -> None:
    with pytest.raises(ValueError):
        load_sessions(_schedule(tmp_path, rows))


SESSIONS = pd.DatetimeIndex(["2013-07-01", "2013-07-02", "2013-07-03", "2013-07-05", "2013-07-08"])


@pytest.mark.parametrize(
    ("date", "n", "expected"),
    [
        ("2013-07-03", 1, "2013-07-05"),  # skips the 4 July holiday
        ("2013-07-04", 1, "2013-07-05"),  # from a non-session date
        ("2013-07-01", 4, "2013-07-08"),  # across the holiday and the weekend
        ("2013-07-05", 2, None),  # past the end of the calendar
        ("2013-06-28", 1, None),  # before the start: earlier sessions are unknown
    ],
)
def test_nth_session_after_counts_on_the_calendar(date: str, n: int, expected: str | None) -> None:
    result = nth_session_after(SESSIONS, pd.DatetimeIndex([date]), n)[0]

    assert result == pd.Timestamp(expected) if expected else pd.isna(result)


def test_nth_session_after_rejects_n_below_one() -> None:
    with pytest.raises(ValueError):
        nth_session_after(SESSIONS, SESSIONS, 0)
