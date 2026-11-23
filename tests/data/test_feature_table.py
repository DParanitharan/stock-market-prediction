import numpy as np
import pandas as pd
import pytest

from stockpred.features.checks import leakage_check
from stockpred.features.table import validate

VAULT = pd.Timestamp("2016-01-04")
CONFIG = {"excluded_signal_dates": ["2011-02-17"]}


def good() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-12-22", "2015-12-22", "2015-12-23"]),
            "ticker": ["a", "b", "a"],
            "ret_1_1_rank": [-1.0, 1.0, 0.0],
            "label": [0.0, 1.0, 1.0],
        }
    )


def test_a_valid_table_passes() -> None:
    validate(good(), VAULT, CONFIG)


@pytest.mark.parametrize(
    ("column", "row", "value", "problem"),
    [
        ("ticker", 1, "a", "duplicate"),
        ("ret_1_1_rank", 0, np.nan, "missing"),
        ("ret_1_1_rank", 0, 1.5, "rank outside"),
        ("label", 0, 0.5, "label other"),
        ("date", 2, VAULT, "vault"),
        ("date", 2, pd.Timestamp("2011-02-17"), "excluded"),
    ],
)
def test_each_broken_contract_is_rejected(
    column: str, row: int, value: str | float | pd.Timestamp, problem: str
) -> None:
    table = good()
    table.loc[row, column] = value
    with pytest.raises(ValueError, match=problem):
        validate(table, VAULT, CONFIG)


def test_an_input_that_predicts_the_label_too_well_stops_the_build() -> None:
    rng = np.random.default_rng(0)
    training = pd.DataFrame({"label": rng.integers(0, 2, 500).astype(float)})
    training["noise"] = rng.normal(size=500)
    assert leakage_check(training, ["noise"], [0.4, 0.6]).between(0.4, 0.6).all()
    training["leak"] = training["label"] + rng.normal(0, 0.1, 500)
    with pytest.raises(ValueError, match="leak"):
        leakage_check(training, ["noise", "leak"], [0.4, 0.6])
