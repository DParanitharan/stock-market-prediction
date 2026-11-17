from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class Model(NamedTuple):
    name: str
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], NDArray[np.float64]]
    probabilistic: bool


def majority(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    # Return the majority class (0 or 1) for all scored rows,
    # based on the training label distribution.
    base_rate = float(train["label"].mean())
    majority_class = float(base_rate >= 0.5)
    return np.full(len(scored), majority_class, dtype=np.float64)


def intercept_only(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    # Return the base rate (mean of training labels) for all scored rows.
    base_rate = float(train["label"].mean())
    return np.full(len(scored), base_rate, dtype=np.float64)


def momentum(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    # Return the excess return over 21-250 days for all scored rows.
    return scored["excess_21_250"].to_numpy(dtype=np.float64)


def reversal(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    # Return minus the excess return over 1-5 days, so recent losers score highest.
    return -scored["excess_1_5"].to_numpy(dtype=np.float64)


def moving_average(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
    # Return the relative moving average gap for all scored rows.
    return scored["relative_ma_gap"].to_numpy(dtype=np.float64)


BASELINES = [
    Model("majority", majority, False),
    Model("intercept_only", intercept_only, True),
    Model("momentum", momentum, False),
    Model("reversal", reversal, False),
    Model("moving_average", moving_average, False),
]
