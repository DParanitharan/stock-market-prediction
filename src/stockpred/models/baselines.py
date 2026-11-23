"""The five fixed-rule baselines. None is tuned: each scores from the training base rate or from
one input column."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from stockpred.models import Model


def majority(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    """The majority class of the training labels (0 or 1) for every scored row."""
    base_rate = float(train["label"].mean())
    majority_class = float(base_rate >= 0.5)
    return np.full(len(scored), majority_class, dtype=np.float64)


def intercept_only(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    """The training base rate (mean label) for every scored row."""
    base_rate = float(train["label"].mean())
    return np.full(len(scored), base_rate, dtype=np.float64)


def momentum(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    """The excess return over the past year, skipping the last month (days 21-250)."""
    return scored["excess_21_250"].to_numpy(dtype=np.float64)


def reversal(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    """Minus the excess return over the past week (days 1-5), so recent losers score highest."""
    return -scored["excess_1_5"].to_numpy(dtype=np.float64)


def moving_average(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    """The log gap between the price relative to SPY and its moving average."""
    return scored["relative_ma_gap"].to_numpy(dtype=np.float64)


BASELINES = [
    Model("majority", majority, False),
    Model("intercept_only", intercept_only, True),
    Model("momentum", momentum, False),
    Model("reversal", reversal, False),
    Model("moving_average", moving_average, False),
]
