"""Part 3: base rates, the excess-return distribution, and how labels overlap."""

import numpy as np
import pandas as pd

from stockpred.eda.returns import ROBUST


def base_rate(label: pd.DataFrame, mask: pd.DataFrame) -> float:
    kept = label.where(mask)
    return float(kept.sum().sum() / kept.count().sum())


def base_rate_by_year(label: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    kept = label.where(mask)
    year = pd.DatetimeIndex(kept.index).year
    return kept.sum(axis=1).groupby(year).sum() / kept.count(axis=1).groupby(year).sum()


def null_log_loss(rate: float) -> float:
    """Log loss of always predicting the base rate, which is the binary entropy in nats."""
    return float(-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate)))


def excess_summary(excess: pd.Series, bin_width: float = 0.10) -> pd.Series:
    """Spread of 5-day excess log returns, and the share inside the two central bins of
    `bin_width` (the old fixed-bin idea)."""
    x = excess.dropna()
    return pd.Series(
        {
            "n": len(x),
            "sd": x.std(),
            "robust_sd": ROBUST * (x - x.median()).abs().median(),
            "median": x.median(),
            "share_within_bins": (x.abs() < bin_width).mean(),
            "p01": x.quantile(0.01),
            "p99": x.quantile(0.99),
        }
    )


def label_autocorrelation(label: pd.DataFrame, mask: pd.DataFrame, lags: range) -> pd.Series:
    """Correlation between a stock's label at t and at t-k, pooled over masked rows."""
    now = label.where(mask)
    out = {}
    for k in lags:
        pair = pd.DataFrame({"now": now.stack(), "before": label.shift(k).where(mask).stack()})
        out[k] = pair.dropna().corr().iloc[0, 1]
    return pd.Series(out, name="label_autocorrelation")


def same_date_correlation(label: pd.DataFrame, mask: pd.DataFrame) -> float:
    """Average correlation between two stocks' labels on the same date, from how much the daily
    share of 1s varies beyond binomial noise."""
    kept = label.where(mask)
    n = kept.count(axis=1)
    share = kept.sum(axis=1)[n > 0] / n[n > 0]
    rate = share.mean()
    noise = (rate * (1 - rate) / n[n > 0]).mean()
    return float((share.var() - noise) / (rate * (1 - rate)))
