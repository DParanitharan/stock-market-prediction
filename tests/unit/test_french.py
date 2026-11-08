import ast
from pathlib import Path

import pandas as pd
import pytest

from stockpred.evaluation.french import FILES, load_factors

SRC = Path(__file__).resolve().parents[2] / "src" / "stockpred"

FIVE = """This file was created by using the 202609 CRSP database.\r
The Tbill return is the simple daily rate.\r
\r
,Mkt-RF,SMB,HML,RMW,CMA,RF\r
20130102,   2.50,  -0.10,   0.30,  -99.99,   0.00,   0.01\r
20130103,  -0.20,   0.10,  -0.30,   0.20,   0.10,   0.01\r
\r
Copyright 2026 Eugene F. Fama and Kenneth R. French\r
"""
MOMENTUM = """This file was created by using the 202609 CRSP database.  It\r
contains a momentum factor.\r
\r
Missing data are indicated by -99.99 or -999.\r
\r
,Mom\r
20130101,   -999\r
20130102,   1.00\r
\r
Copyright 2026 Eugene F. Fama and Kenneth R. French\r
"""


def _write(folder: Path, five: str = FIVE, momentum: str = MOMENTUM) -> Path:
    for file, text in zip(FILES, [five, momentum], strict=True):
        (folder / file).write_text(text)
    return folder


def test_factors_are_decimals_with_sentinels_as_na(tmp_path: Path) -> None:
    factors, release = load_factors(_write(tmp_path))

    assert release == "202609"
    assert list(factors.columns) == ["date", "mkt_rf", "smb", "hml", "rmw", "cma", "rf", "mom"]
    assert factors["date"].tolist() == list(
        pd.to_datetime(["2013-01-01", "2013-01-02", "2013-01-03"])
    )
    assert factors["mkt_rf"].iloc[1] == pytest.approx(0.025)
    assert factors[["rmw", "mom"]].iloc[:2].isna().to_numpy().tolist() == [
        [True, True],
        [True, False],
    ]


@pytest.mark.parametrize(
    "five",
    [
        FIVE.replace("202609 CRSP", "CRSP"),  # no release named
        FIVE.replace("20130103", "20130102"),  # duplicate date
        FIVE.replace("20130103", "2013-01-03"),  # not YYYYMMDD
        FIVE.replace("202609", "202608"),  # files from different releases
    ],
)
def test_bad_files_are_rejected(tmp_path: Path, five: str) -> None:
    with pytest.raises(ValueError):
        load_factors(_write(tmp_path, five=five))


def _imports_french(path: Path) -> bool:
    nodes = [
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.Import | ast.ImportFrom)
    ]
    names = [a.name for n in nodes for a in n.names]
    modules = [n.module or "" for n in nodes if isinstance(n, ast.ImportFrom)]
    return any("french" in name for name in names + modules)


def test_no_feature_label_or_model_code_imports_french(tmp_path: Path) -> None:
    leaking = tmp_path / "leak.py"
    leaking.write_text("from stockpred.evaluation import french\n")
    assert _imports_french(leaking)  # the check itself can fail

    stages = [SRC / "features", SRC / "labels", SRC / "models"]
    assert not [p for stage in stages for p in stage.rglob("*.py") if _imports_french(p)]
