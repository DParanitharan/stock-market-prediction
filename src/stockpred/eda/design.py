"""Part 6: checks of the decided feature design on training rows."""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def collinearity(table: pd.DataFrame) -> tuple[pd.Series, float, pd.Series]:
    """VIFs, condition number and condition indices of the complete rows' correlation matrix."""
    corr = table.dropna().corr().to_numpy()
    vif = pd.Series(np.diag(np.linalg.inv(corr)), index=table.columns, name="vif")
    eigen = np.linalg.eigvalsh(corr)
    indices = pd.Series(eigen.max() / eigen, name="condition_index")
    return vif, float(eigen.max() / eigen.min()), indices


def explained_variance(table: pd.DataFrame) -> pd.Series:
    eigen = np.linalg.eigvalsh(table.dropna().corr().to_numpy())[::-1]
    return pd.Series(eigen / eigen.sum(), index=range(1, len(eigen) + 1), name="share")


def rank_sanity(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Bounds, missing share, and share of values tied with another stock on the same date."""
    tied = {c: features.duplicated(["date", c], keep=False) & features[c].notna() for c in columns}
    return pd.DataFrame(
        {
            "min": features[columns].min(),
            "max": features[columns].max(),
            "missing": features[columns].isna().mean(),
            "tied": pd.Series({c: t.mean() for c, t in tied.items()}),
        }
    )


def vix_ratios(vix: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "vix": vix["vix"],
            "vix9d_vix": vix["vix9d"] / vix["vix"],
            "vix_vix3m": vix["vix"] / vix["vix3m"],
            "vix3m_vix6m": vix["vix3m"] / vix["vix6m"],
        }
    ).set_index(vix["date"])


def auc(score: pd.Series, label: pd.Series) -> float:
    """Probability that a random 1 scores above a random 0 (ties count half)."""
    pair = pd.DataFrame({"s": score, "y": label}).dropna()
    ranks = pair["s"].rank()
    ones = pair["y"] == 1
    n1, n0 = ones.sum(), (~ones).sum()
    return float((ranks[ones].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population stability index of `current` against deciles of `reference`."""
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference.dropna(), edges)[0] / reference.notna().sum()
    actual = np.histogram(current.dropna(), edges)[0] / current.notna().sum()
    expected, actual = np.clip(expected, 1e-6, None), np.clip(actual, 1e-6, None)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def logit_by_year(table: pd.DataFrame, columns: list[str], label: str = "label") -> pd.DataFrame:
    """Unregularised logistic-regression coefficients fitted separately for each year."""
    out = {}
    for year, rows in table.dropna(subset=[*columns, label]).groupby(table["date"].dt.year):
        fit = sm.Logit(rows[label], sm.add_constant(rows[columns])).fit(disp=0)
        out[year] = fit.params[columns]
    return pd.DataFrame(out).T
