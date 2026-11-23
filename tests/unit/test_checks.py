import numpy as np
import pandas as pd

from stockpred.features.checks import auc, collinearity


def test_auc_of_a_perfect_ranking_is_one() -> None:
    assert auc(pd.Series([1.0, 2, 3, 4]), pd.Series([0, 0, 1, 1])) == 1.0


def test_collinearity_flags_a_near_copy() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    table = pd.DataFrame({"x": x, "copy": x + rng.normal(0, 0.01, 500), "z": rng.normal(size=500)})
    vif, kappa, _ = collinearity(table)
    assert vif["copy"] > 100 and vif["z"] < 1.1 and kappa > 1000
