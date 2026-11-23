"""Checks of the model inputs on training rows: the leak check and collinearity."""

import numpy as np
import pandas as pd


def auc(score: pd.Series, label: pd.Series) -> float:
    """Probability that a random 1 scores above a random 0 (ties count half)."""
    pair = pd.DataFrame({"s": score, "y": label}).dropna()
    ranks = pair["s"].rank()
    ones = pair["y"] == 1
    n1, n0 = ones.sum(), (~ones).sum()
    return float((ranks[ones].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def leakage_check(training: pd.DataFrame, columns: list[str], bounds: list[float]) -> pd.Series:
    """Single-input AUC on training rows; raise if any falls outside `bounds`."""
    scores = pd.Series({c: auc(training[c], training["label"]) for c in columns})
    outside = scores[(scores < bounds[0]) | (scores > bounds[1])]
    if len(outside):
        raise ValueError(f"Possible leak, AUC outside {bounds}: {outside.round(3).to_dict()}")
    return scores


def collinearity(table: pd.DataFrame) -> tuple[pd.Series, float, pd.Series]:
    """VIFs, condition number and condition indices of the complete rows' correlation matrix."""
    corr = table.dropna().corr().to_numpy()
    vif = pd.Series(np.diag(np.linalg.inv(corr)), index=table.columns, name="vif")
    eigen = np.linalg.eigvalsh(corr)
    indices = pd.Series(eigen.max() / eigen, name="condition_index")
    return vif, float(eigen.max() / eigen.min()), indices
