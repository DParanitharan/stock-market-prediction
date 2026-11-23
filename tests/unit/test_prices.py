from pathlib import Path

import pandas as pd
import pytest

from stockpred.data.prices import _audit, large_moves, load_prices, missing_sessions, quarantine

HEADER = "Date,Open,High,Low,Close,Volume,OpenInt"
SESSIONS = pd.DatetimeIndex(["2016-02-24", "2016-02-25", "2016-02-26", "2016-02-29", "2016-03-01"])


def _write(folder: Path, name: str, rows: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Kaggle files use CRLF line endings.
    (folder / name).write_bytes("\r\n".join([HEADER, *rows]).encode() if rows else b"")


def test_load_keeps_every_ticker_with_its_folder_and_lists_empty_files(tmp_path: Path) -> None:
    _write(tmp_path / "Stocks", "agm-a.us.txt", ["2016-02-24,10,11,9,10,100,0"])
    _write(tmp_path / "Stocks", "agm_a.us.txt", ["2016-02-24,20,21,19,20,200,0"])
    _write(tmp_path / "Stocks", "dead.us.txt", [])
    _write(
        tmp_path / "ETFs", "spy.us.txt", ["2016-02-25,30,31,29,30,300,0", "2016-02-24,1,1,1,1,1,0"]
    )

    prices, empty = load_prices(tmp_path)

    assert empty == ["Stocks/dead.us.txt"]
    assert list(prices.columns) == [
        "ticker",
        "asset_type",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert prices["ticker"].tolist() == ["agm-a", "agm_a", "spy", "spy"]
    assert prices["asset_type"].tolist() == ["stock", "stock", "etf", "etf"]
    assert prices.loc[prices["ticker"] == "spy", "date"].is_monotonic_increasing


def test_load_refuses_to_drop_a_non_zero_openint(tmp_path: Path) -> None:
    _write(tmp_path / "Stocks", "a.us.txt", ["2016-02-24,10,11,9,10,100,5"])
    (tmp_path / "ETFs").mkdir()

    with pytest.raises(ValueError, match="OpenInt"):
        load_prices(tmp_path)


def _prices(rows: list[tuple[str, str, float, float, float, float, int]]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    return table.assign(date=pd.to_datetime(table["date"]))


GOOD = ("a", "2016-02-24", 10.0, 11.0, 9.0, 10.5, 100)


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (("a", "1985-01-02", 10.0, 11.0, 9.0, 10.5, 100), "outside_calendar"),
        (("a", "2016-02-27", 10.0, 11.0, 9.0, 10.5, 100), "not_nyse_session"),  # a Saturday
        (("a", "2016-02-25", 0.0, 11.0, 0.0, 10.5, 100), "non_positive_price"),
        (("a", "2016-02-25", 10.0, 11.0, 9.0, 10.5, -1), "negative_volume"),
        (("a", "2016-02-25", 71.3, 7.13, 70.2, 70.5, 100), "high_below_open_or_close"),
        (("a", "2016-02-25", 10.0, 11.0, 10.6, 10.5, 100), "low_above_open_or_close"),
    ],
)
def test_each_check_quarantines_a_bad_row(
    row: tuple[str, str, float, float, float, float, int], reason: str
) -> None:
    clean, quarantined = quarantine(_prices([GOOD, row]), SESSIONS)

    assert clean["date"].tolist() == [pd.Timestamp("2016-02-24")]
    assert reason in quarantined["reason"].iloc[0].split(",")


def test_duplicates_are_all_quarantined_and_reasons_list_every_failed_check() -> None:
    bad = ("a", "2016-02-24", 0.0, 11.0, 0.0, 10.5, 100)
    clean, quarantined = quarantine(_prices([GOOD, bad]), SESSIONS)

    assert clean.empty
    assert quarantined["reason"].tolist() == [
        "duplicate_ticker_date",
        "non_positive_price,duplicate_ticker_date",
    ]


def test_gaps_and_large_moves_are_counted_on_the_calendar() -> None:
    prices = _prices(
        [
            ("a", "2016-02-24", 10.0, 10.0, 10.0, 10.0, 1),
            ("a", "2016-02-25", 16.0, 16.0, 16.0, 16.0, 1),  # +60% on the next session
            ("a", "2016-03-01", 30.0, 30.0, 30.0, 30.0, 1),  # +87%, but across two missing days
        ]
    )

    assert missing_sessions(prices, SESSIONS).to_dict() == {"a": 2}
    assert large_moves(prices, SESSIONS)["date"].tolist() == [pd.Timestamp("2016-02-25")]


def test_audit_never_reports_returns_from_the_vault() -> None:
    clean = _prices(
        [
            ("spy", "2016-02-24", 10.0, 10.0, 10.0, 10.0, 1),
            ("spy", "2016-02-25", 16.0, 16.0, 16.0, 16.0, 1),  # +60% before the vault
            ("spy", "2016-02-26", 30.0, 30.0, 30.0, 30.0, 1),  # +87% on the vault's first day
        ]
    )
    no_rows = pd.DataFrame({"reason": pd.Series([], dtype="str")})

    moves = _audit(3, clean, no_rows, [], SESSIONS, pd.Timestamp("2016-02-26"))["large_moves"]

    assert moves["count"] == 1
    assert [m["date"] for m in moves["largest"]] == ["2016-02-25"]
