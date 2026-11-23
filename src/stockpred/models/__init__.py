"""Models: the rule baselines, the four tuned models and their two ensembles, each a `Model`."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class Model(NamedTuple):
    name: str
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], NDArray[np.float64]]
    probabilistic: bool
