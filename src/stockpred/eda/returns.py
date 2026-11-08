"""Part 2: daily returns, tails, autocorrelation, volatility clustering, dispersion."""

import numpy as np
import pandas as pd
from scipy import stats

ROBUST = 1.4826  # MAD to SD under normality


def moments(values: pd.Series) -> pd.Series:
    x = values.dropna()
    median = x.median()
    robust_sd = ROBUST * (x - median).abs().median()
    return pd.Series(
        {
            "n": len(x),
            "mean": x.mean(),
            "sd": x.std(),
            "median": median,
            "robust_sd": robust_sd,
            "skew": stats.skew(x),
            "excess_kurtosis": stats.kurtosis(x),
            "beyond_5_robust_sd": ((x - median).abs() > 5 * robust_sd).mean(),
        }
    )


def moments_by_year(values: pd.Series, dates: pd.Series) -> pd.DataFrame:
    return values.groupby(dates.dt.year.rename("year").to_numpy()).apply(moments).unstack()


def qq_points(values: pd.Series, n: int = 400) -> pd.DataFrame:
    """Quantiles of robust z-scores against standard normal quantiles."""
    x = values.dropna()
    z = (x - x.median()) / (ROBUST * (x - x.median()).abs().median())
    p = (np.arange(n) + 0.5) / n
    return pd.DataFrame({"normal": stats.norm.ppf(p), "sample": np.quantile(z, p)})


def autocorrelation(panel: pd.DataFrame, lags: range, min_obs: int = 250) -> pd.DataFrame:
    """Per ticker, the autocorrelation at each lag over the panel's non-missing pairs; tickers
    with fewer than `min_obs` values are dropped."""
    panel = panel.loc[:, panel.count() >= min_obs]
    x = panel - panel.mean()
    variance = (x**2).sum()
    return pd.DataFrame({k: (x * x.shift(k)).sum() / variance for k in lags}).T


def cross_sectional_correlation(panel: pd.DataFrame, mask: pd.DataFrame, lags: range) -> pd.Series:
    """Mean over sessions of the rank correlation across masked tickers between a value and the
    same ticker's value k sessions earlier."""
    now = panel.where(mask)
    return pd.Series(
        {
            k: now.corrwith(panel.shift(k).where(mask), axis=1, method="spearman").mean()
            for k in lags
        },
        name="rank_correlation",
    )


def liquidity_slices(
    dollar_volume: pd.DataFrame, members: pd.DataFrame, top: int = 500
) -> dict[str, pd.DataFrame]:
    rank = dollar_volume.where(members).rank(axis=1, ascending=False, method="first")
    return {f"top {top}": rank <= top, f"ranks {top + 1}+": rank > top}


def dispersion(panel: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional SD and robust SD of the masked values per session."""
    kept = panel.where(mask)
    deviation = kept.sub(kept.median(axis=1), axis=0).abs()
    frame = pd.DataFrame({"sd": kept.std(axis=1), "robust_sd": ROBUST * deviation.median(axis=1)})
    return frame[mask.any(axis=1)]
